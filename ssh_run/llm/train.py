"""Single-GPU driver using TRL 0.19.1's unchanged Dr. GRPO loss.

Only the full-rollout advantages and zero-signal optimizer guard are customized.
Trainer.train/_prepare_inputs are intentionally bypassed: no implicit normalization,
RepeatSampler tail dropping, automatic accumulation scaling, or resampling.
"""
import math
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from .advantages import shape_advantages
from .common import (ARMS, GROUP_MEAN_BASELINE, read_json, read_jsonl, write_json, write_jsonl, run_context,
                     digest, metadata, verify_data, hardware_info, code_hashes)
from .model import load_model, generate, loss_batch, adapter_digest, seed_all, prompt_text, save_prompt


class PromptSampler:
    """Without-replacement epochs. Each take stops at an epoch boundary, including tails."""
    def __init__(self, size, seed):
        if size < 1:
            raise ValueError('Empty training partition')
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.order = []
        self.position = 0
        self.epoch = -1
        self.examples_seen = 0

    def take(self, count):
        if count < 1:
            raise ValueError('count must be positive')
        if self.position == len(self.order):
            self.order = self.rng.permutation(self.size).tolist()
            self.position = 0
            self.epoch += 1
        width = min(count, self.size - self.position)
        ids = self.order[self.position:self.position + width]
        self.position += width
        self.examples_seen += width
        return ids

    def state_dict(self):
        return {'size': self.size, 'rng': self.rng.bit_generator.state,
                'order': self.order, 'position': self.position, 'epoch': self.epoch,
                'examples_seen': self.examples_seen}

    def load_state_dict(self, state):
        if state['size'] != self.size:
            raise ValueError('Sampler data size changed')
        self.rng.bit_generator.state = state['rng']
        self.order, self.position, self.epoch = state['order'], state['position'], state['epoch']
        self.examples_seen = state['examples_seen']


def rollout_budget(size, c):
    # Fractional final epoch visits ceil(fraction * size) examples. Never cross an epoch in a batch.
    examples = math.ceil(size * c['num_train_epochs'])
    full, tail = divmod(examples, size)
    batches = full * math.ceil(size / c['prompts_per_rollout'])
    batches += math.ceil(tail / c['prompts_per_rollout'])
    if c['max_rollout_batches'] is not None:
        batches = min(batches, c['max_rollout_batches'])
    return examples, batches


class TRLLoss:
    """Version-locked public loss contract; shaping happens upstream on the complete bank.

    TRL computes sum(token losses)/(slice responses * max_completion_length).
    Multiplying each slice loss by slice_size/actual_rollout_size restores the
    common denominator, including partial microbatches and the final epoch tail.
    We call Tensor.backward directly; Accelerator must NOT divide by accumulation again.
    """
    def __init__(self, c, model, tokenizer, questions, out, budget):
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        from src.eval_metrics import verify_answer
        n = c['prompts_per_rollout'] * c['group_size']
        args = GRPOConfig(
            output_dir=str(Path(out) / 'trl'), per_device_train_batch_size=c['loss_microbatch'],
            gradient_accumulation_steps=n // c['loss_microbatch'], generation_batch_size=n,
            num_generations=c['group_size'], max_steps=max(1, budget),
            num_train_epochs=c['num_train_epochs'], mask_truncated_completions=False,
            max_prompt_length=c['max_prompt_tokens'], max_completion_length=c['max_completion_tokens'],
            scale_rewards=False, loss_type='dr_grpo', beta=0.0, num_iterations=1,
            epsilon=0.2, disable_dropout=True, temperature=c['train_temperature'],
            top_p=1.0, top_k=0, use_vllm=False, bf16=True,
            report_to=[], save_strategy='no', logging_strategy='no', seed=c['seed'],
            # load_model already enables checkpointing with use_reentrant=False when requested.
            gradient_checkpointing=False, learning_rate=c['learning_rate'],
            lr_scheduler_type='constant', warmup_ratio=0, weight_decay=0,
            max_grad_norm=c['max_grad_norm'], dataloader_drop_last=False)
        write_json(Path(out) / 'trl_config.json', args.to_dict())
        def reward(completions, gold, **kwargs):
            return [float(verify_answer(text, target, c['verifier_version'])['reward'])
                    for text, target in zip(completions, gold)]
        dataset = Dataset.from_list([{'prompt': prompt_text(c, tokenizer, q['question']), 'gold': q['gold']}
                                     for q in questions])
        self.trainer = GRPOTrainer(model=model, args=args, reward_funcs=reward,
                                   train_dataset=dataset, processing_class=tokenizer)
        if self.trainer.accelerator.num_processes != 1:
            raise RuntimeError('Use one process / one visible GPU')

    def backward(self, model, tensors, shaped, tokenizer, microbatch):
        model.train()
        model.config.use_cache = False
        total_loss = 0.0
        n = len(tensors)
        for begin in range(0, n, microbatch):
            end = min(n, begin + microbatch)
            inputs = loss_batch(tensors[begin:end], shaped[begin:end], tokenizer)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = self.trainer.compute_loss(model, inputs) * ((end - begin) / n)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss; optimizer update not committed')
            loss.backward()
            total_loss += float(loss.detach())
            del loss, inputs
        self.trainer.log({'rollout_loss': total_loss})
        return total_loss


def apply_update(c, model, tokenizer, engine, optimizer, scheduler, tensors, shaped, has_signal):
    """Shared by training and check: no optimizer/scheduler call for a zero bank."""
    optimizer.zero_grad(set_to_none=True)
    if not has_signal:
        return {'loss': None, 'lora_grad_norm_before_clip': None, 'updated': False}
    loss = engine.backward(model, tensors, shaped, tokenizer, c['loss_microbatch'])
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                         c['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return {'loss': loss, 'lora_grad_norm_before_clip': float(norm), 'updated': True}


def committed_checkpoints(out):
    return sorted(p for p in (Path(out) / 'checkpoints').glob('batch-*')
                  if p.is_dir() and (p / 'COMMITTED').exists())


def latest_checkpoint(out):
    checkpoints = committed_checkpoints(out)
    return checkpoints[-1] if checkpoints else None


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def save_checkpoint(out, model, tokenizer, optimizer, scheduler, sampler, progress, identity):
    parent = Path(out) / 'checkpoints'
    parent.mkdir(exist_ok=True)
    final = parent / f"batch-{progress['rollout_batches']:06d}"
    if final.exists():
        raise FileExistsError(f'Refusing to overwrite committed checkpoint {final}')
    temp = parent / f'.writing-{uuid.uuid4().hex}'
    temp.mkdir()
    model.save_pretrained(temp / 'adapter', safe_serialization=True)
    tokenizer.save_pretrained(temp / 'adapter')
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'rng': capture_rng(), 'sampler': sampler.state_dict(), 'progress': dict(progress),
                'identity': identity}, temp / 'training_state.pt')
    write_json(temp / 'progress.json', progress)
    write_json(temp / 'identity.json', identity)
    (temp / 'COMMITTED').write_text('adapter + optimizer + scheduler + RNG + data position\n')
    os.rename(temp, final)
    write_json(Path(out) / 'latest.json', {'checkpoint': str(final.resolve()), **progress})
    return final


def reconcile_rollouts(out, committed):
    """Checkpoint is authority. Preserve work after it as orphaned records before replay."""
    out = Path(out)
    orphan = out / f'orphaned-{uuid.uuid4().hex}'
    for p in sorted((out / 'rollouts').glob('batch-*.json')):
        if int(p.stem.split('-')[1]) > committed:
            orphan.mkdir(exist_ok=True)
            p.rename(orphan / p.name)
    for p in sorted((out / 'validation').glob('batch-*')):
        if int(p.name.split('-')[1]) > committed:
            orphan.mkdir(exist_ok=True)
            p.rename(orphan / f'validation-{p.name}')
    metrics = [read_json(p)['metrics'] for p in sorted((out / 'rollouts').glob('batch-*.json'))]
    # A derived JSONL is rebuilt atomically; checkpoint and per-rollout JSON remain authoritative.
    temp = out / 'train.jsonl.tmp'
    import json
    temp.write_text(''.join(json.dumps(m, ensure_ascii=False, allow_nan=False) + '\n' for m in metrics))
    os.replace(temp, out / 'train.jsonl')


def train(c, assets_dir, data_dir, out, method, resume=False):
    manifest = verify_data(data_dir)
    assets = read_json(Path(assets_dir) / 'assets.json')
    if manifest['dataset_sha'] != assets['dataset_sha']:
        raise ValueError('Prepared model assets and data refer to different dataset revisions')
    if manifest['split_seed'] != c['split_seed']:
        raise ValueError('Requested split seed differs from prepared data; prepare a separate --data directory')
    questions = read_jsonl(Path(data_dir) / 'train.jsonl')
    if c['limit_train_questions'] is not None:
        questions = questions[:c['limit_train_questions']]
    examples, budget = rollout_budget(len(questions), c)
    positive_weight, negative_weight = ARMS[method]
    weights = {'positive_weight': positive_weight, 'negative_weight': negative_weight}
    baseline = c.get('advantage_baseline', GROUP_MEAN_BASELINE)
    identity = {'config': c, 'method': method, **weights, 'rollout_budget': budget, 'example_budget': examples,
                'train_questions': len(questions), 'data_hash': digest(manifest),
                'code_hashes': code_hashes(), 'versions': metadata()['versions'],
                'assets_hash': digest(assets)}
    with run_context(out, identity, resume=resume):
        out = Path(out)
        previous = latest_checkpoint(out) if resume else None
        if previous and (out / 'training_summary.json').exists():
            summary = read_json(out / 'training_summary.json')
            if (summary['formal_complete'] and summary['rollout_batches'] == budget
                and summary['checkpoint'] == str(previous.resolve()) and (out / 'final').resolve() == previous.resolve()
                and read_json(previous / 'identity.json') == identity):
                print('REUSE_COMPLETE_TRAINING', flush=True)
                return
        model, tokenizer = load_model(c, assets_dir, adapter=previous / 'adapter' if previous else None, train=True)
        write_json(out / 'hardware.json', hardware_info())
        write_json(out / 'effective_config.json', c)
        save_prompt(out, c, tokenizer)
        engine = TRLLoss(c, model, tokenizer, questions, out, budget)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=c['learning_rate'], weight_decay=c['weight_decay'])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        sampler = PromptSampler(len(questions), c['seed'])
        progress = {'rollout_batches': 0, 'optimizer_steps': 0, 'skipped_steps': 0,
                    'generated_responses': 0, 'generated_tokens': 0, 'prompt_tokens': 0,
                    'all_correct_groups': 0, 'all_wrong_groups': 0, 'mixed_groups': 0,
                    'parse_failures': 0, 'truncated_responses': 0, 'duplicate_responses': 0,
                    'parse_failure_reasons': {}, 'answer_marker_counts': {},
                    'gradient_norm_sum': 0., 'gradient_norm_max': None,
                    'groups': 0, 'training_seconds': 0., 'generation_seconds': 0.,
                    'checkpoint_seconds': 0., 'validation_seconds': 0., 'consecutive_zero_batches': 0,
                    'peak_allocated_gib': 0., 'peak_reserved_gib': 0.,
                    'initial_adapter_hash': adapter_digest(model)}
        if previous:
            state = torch.load(previous / 'training_state.pt', map_location='cpu', weights_only=False)
            if state['identity'] != identity:
                raise ValueError('Checkpoint identity differs from requested configuration/source/dependencies')
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            sampler.load_state_dict(state['sampler'])
            progress = state['progress']
            restore_rng(state['rng'])
        else:
            seed_all(c['seed'])
        reconcile_rollouts(out, progress['rollout_batches'])
        io_files = [p / 'checkpoint_io.json' for p in committed_checkpoints(out)]
        progress['checkpoint_seconds'] = sum(read_json(p)['seconds'] for p in io_files if p.exists())
        torch.cuda.reset_peak_memory_stats()
        import json
        for batch_index in range(progress['rollout_batches'] + 1, budget + 1):
            print(f'ROLLOUT_BEGIN {batch_index}/{budget}', flush=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            selected = sampler.take(min(c['prompts_per_rollout'], examples - sampler.examples_seen))
            records, tensors, generation_seconds = generate(
                c, model, tokenizer, [questions[j] for j in selected], n=c['group_size'])
            a, shaped, stats = shape_advantages([r['reward'] for r in records], c['group_size'], method, baseline)
            for i, row in enumerate(records):
                row.update(rollout_batch=batch_index, method=method, advantage=float(a[i]),
                           weighted_advantage_before_scale=float(shaped[i]),  # rescale fixed at 1
                           weighted_advantage=float(shaped[i]))
            before = adapter_digest(model)
            update = apply_update(c, model, tokenizer, engine, optimizer, scheduler,
                                  tensors, shaped, stats['has_signal'])
            after = adapter_digest(model)
            if not stats['has_signal'] and before != after:
                raise RuntimeError('Zero-signal batch changed adapter parameters')
            progress['optimizer_steps' if update['updated'] else 'skipped_steps'] += 1
            if update['updated']:
                norm = update['lora_grad_norm_before_clip']
                progress['gradient_norm_sum'] += norm
                progress['gradient_norm_max'] = max(progress['gradient_norm_max'] or 0., norm)
            progress['consecutive_zero_batches'] = 0 if update['updated'] else progress['consecutive_zero_batches'] + 1
            if progress['consecutive_zero_batches'] >= 3:
                print('ZERO_SIGNAL: consecutive batches with zero shaped advantages; inspect rewards, parsing and truncation. '
                      'Budget advances; no resampling or automatic objective/model change.', flush=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            progress['rollout_batches'] = batch_index
            progress['generated_responses'] += len(records)
            for key, field in [('generated_tokens', 'completion_tokens'), ('prompt_tokens', 'prompt_tokens')]:
                progress[key] += sum(r[field] for r in records)
            for key in ('all_correct_groups', 'all_wrong_groups', 'mixed_groups', 'groups'):
                progress[key] += stats[key]
            progress['training_seconds'] += elapsed
            progress['generation_seconds'] += generation_seconds
            progress['peak_allocated_gib'] = max(progress['peak_allocated_gib'], torch.cuda.max_memory_allocated() / 1024**3)
            progress['peak_reserved_gib'] = max(progress['peak_reserved_gib'], torch.cuda.max_memory_reserved() / 1024**3)
            from src.eval_metrics import normalize_text
            duplicate = np.mean([1 - len({normalize_text(r['text']) for r in records if r['prompt_id'] == questions[j]['prompt_id']}) / c['group_size']
                                 for j in selected])
            progress['parse_failures'] += sum(r['parse_failed'] for r in records)
            progress['truncated_responses'] += sum(r['termination'] == 'cap' for r in records)
            progress['duplicate_responses'] += round(float(duplicate) * len(records))
            metrics = {'rollout_batch': batch_index, 'method': method, **weights, **stats, **update,
                       'verifier_version': c['verifier_version'],
                       'optimizer_steps': progress['optimizer_steps'], 'skipped_steps': progress['skipped_steps'],
                       'actual_questions': len(selected), 'actual_responses': len(records),
                       'accumulation_slices': math.ceil(len(records) / c['loss_microbatch']),
                       'loss_denominator': len(records) * c['max_completion_tokens'],
                       'adapter_changed': before != after, 'reward_mean': float(np.mean([r['reward'] for r in records])),
                       'parse_failure_rate': float(np.mean([r['parse_failed'] for r in records])),
                       'truncation_rate': float(np.mean([r['termination'] == 'cap' for r in records])),
                       'exact_duplicate_response_rate': float(duplicate),
                       'generated_tokens': sum(r['completion_tokens'] for r in records),
                       'generated_responses': len(records), 'mean_tokens': float(np.mean([r['completion_tokens'] for r in records])),
                       'rollout_seconds': elapsed, 'generation_seconds': generation_seconds,
                       'lr': optimizer.param_groups[0]['lr'], 'peak_allocated_gib': progress['peak_allocated_gib'],
                       'peak_reserved_gib': progress['peak_reserved_gib']}
            from collections import Counter
            metrics['parse_failure_reasons'] = dict(Counter(
                r['parse_failure_reason'] for r in records if r['parse_failed']))
            metrics['answer_marker_counts'] = dict(Counter(r['answer_marker'] or 'missing' for r in records))
            progress['parse_failure_reasons'] = dict(Counter(progress['parse_failure_reasons'])
                                                    + Counter(metrics['parse_failure_reasons']))
            progress['answer_marker_counts'] = dict(Counter(progress['answer_marker_counts'])
                                                   + Counter(metrics['answer_marker_counts']))
            write_json(out / 'rollouts' / f'batch-{batch_index:06d}.json', {'metrics': metrics, 'records': records})
            with (out / 'train.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + '\n')
            if c['validation_every'] and batch_index % c['validation_every'] == 0:
                from .evaluate import evaluate_bank
                saved_rng = capture_rng()
                vstarted = time.perf_counter()
                try:
                    evaluate_bank(c, model, tokenizer, read_jsonl(Path(data_dir) / 'validation.jsonl'),
                                  out / 'validation' / f'batch-{batch_index:06d}',
                                  {**identity, 'split': 'validation', 'progress': dict(progress)})
                finally:
                    restore_rng(saved_rng)
                progress['validation_seconds'] += time.perf_counter() - vstarted
            if batch_index % c['save_every'] == 0 or batch_index == budget:
                cp_started = time.perf_counter()
                cp = save_checkpoint(out, model, tokenizer, optimizer, scheduler, sampler, progress, identity)
                io = time.perf_counter() - cp_started
                progress['checkpoint_seconds'] += io
                write_json(cp / 'checkpoint_io.json', {'seconds': io})
            write_json(out / 'progress.json', progress)
            print(f"ROLLOUT {batch_index}/{budget} optimizer={progress['optimizer_steps']} "
                  f"skipped={progress['skipped_steps']} groups={stats['groups']} "
                  f"all_correct={stats['all_correct_rate']:.3f} all_wrong={stats['all_wrong_rate']:.3f} "
                  f"mixed={stats['mixed_group_rate']:.3f} grad={update['lora_grad_norm_before_clip']} "
                  f"seconds={elapsed:.2f} generation_seconds={generation_seconds:.2f} "
                  f"parse_fail={metrics['parse_failure_rate']:.3f} truncation={metrics['truncation_rate']:.3f}", flush=True)
            del tensors, a, shaped
        cp = latest_checkpoint(out)
        if cp is None:
            raise RuntimeError('No final checkpoint')
        final = out / 'final'
        if not final.exists():
            final.symlink_to(cp.relative_to(out), target_is_directory=True)
        elif final.resolve() != cp.resolve():
            raise ValueError('Existing final points to another checkpoint')
        write_json(out / 'training_summary.json', {**progress, 'method': method, **weights, 'formal_complete': True,
                   'advantage_baseline': baseline,
                   'rollout_budget': budget, 'example_budget': examples, 'examples_seen': sampler.examples_seen,
                   'checkpoint': str(cp.resolve()), 'final_adapter_hash': adapter_digest(model),
                   'checkpoints_missing_io_measurement': sum(not (p / 'checkpoint_io.json').exists()
                                                           for p in committed_checkpoints(out)),
                   'mean_tokens': progress['generated_tokens'] / progress['generated_responses'],
                   'parse_failure_rate': progress['parse_failures'] / progress['generated_responses'],
                   'truncation_rate': progress['truncated_responses'] / progress['generated_responses'],
                   'exact_duplicate_response_rate': progress['duplicate_responses'] / progress['generated_responses'],
                   'lora_grad_norm_before_clip_mean': progress['gradient_norm_sum'] / progress['optimizer_steps']
                                                      if progress['optimizer_steps'] else None,
                   'timing_scope': 'committed rollouts; orphaned/replayed work and process setup excluded'})
