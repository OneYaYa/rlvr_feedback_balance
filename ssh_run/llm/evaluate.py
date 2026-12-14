"""Shared initial-Instruct/LoRA evaluation: complete six-response groups in cached blocks."""
from collections import Counter
from pathlib import Path
import time
import torch
from .common import (read_json, read_jsonl, write_json, write_jsonl, run_context,
                     verify_data, digest, hardware_info, code_hashes)
from .model import load_model, generate, seed_all, prompt_text, save_prompt
from src.eval_metrics import summarize_records, verify_answer


def evaluation_contract(c):
    keys = ('model_id', 'model_revision', 'prompt_style', 'system_prompt', 'prompt', 'verifier_version',
            'max_prompt_tokens', 'max_completion_tokens',
            'eval_n', 'eval_temperature', 'eval_top_p', 'top_k', 'seed', 'generation_microbatch')
    return {k: c[k] for k in keys}


def evaluate_bank(c, model, tokenizer, questions, out, identity):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'identity.json').exists() and read_json(out / 'identity.json') != identity:
        raise ValueError('Evaluation cache identity differs; use a new directory')
    write_json(out / 'identity.json', identity)
    save_prompt(out, c, tokenizer)
    parts = out / 'questions'
    parts.mkdir(exist_ok=True)
    blocks = out / 'blocks'
    blocks.mkdir(exist_ok=True)
    bank = []
    seconds = 0.
    peak = 0.
    wall = time.perf_counter()
    # Fill the generation microbatch across questions, preserving n complete draws per question.
    # At the new default this is 3 questions * 6 samples = 18 concurrent response rows.
    questions_per_block = max(1, c['generation_microbatch'] // c['eval_n'])
    contract_hash = digest(identity)
    for begin in range(0, len(questions), questions_per_block):
        selected = questions[begin:begin + questions_per_block]
        ids = [q['prompt_id'] for q in selected]
        block = blocks / f'bank-{begin:06d}.json'
        if block.exists():
            result = read_json(block)
            if result['identity_hash'] != contract_hash or result['prompt_ids'] != ids:
                raise ValueError(f'Corrupt evaluation block {block}')
        else:
            # Stable fixed block boundaries and streams: cache reuse cannot reorder random draws.
            seed_all(c['seed'] + 100000 + begin)
            torch.cuda.reset_peak_memory_stats()
            records, _, elapsed = generate(c, model, tokenizer, selected, n=c['eval_n'], evaluation=True)
            result = {'identity_hash': contract_hash, 'prompt_ids': ids, 'records': records, 'seconds': elapsed,
                      'seed': c['seed'] + 100000 + begin,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3}
            write_json(block, result)
        if len(result['records']) != len(selected) * c['eval_n']:
            raise ValueError(f'Incomplete evaluation block {block}')
        for j, q in enumerate(selected):
            records = result['records'][j*c['eval_n']:(j+1)*c['eval_n']]
            if [r['sample_index'] for r in records] != list(range(c['eval_n'])):
                raise ValueError(f'Duplicate/missing/reordered sample indices {block}')
            for r in records:
                verdict = verify_answer(r['text'], q['gold'], c['verifier_version'])
                if (r['prompt_id'] != q['prompt_id'] or r['question_hash'] != q['question_hash']
                    or r['input_text'] != prompt_text(c, tokenizer, q['question'])
                    or r['gold'] != q['gold'] or any(r.get(k) != v for k, v in verdict.items())):
                    raise ValueError(f'Changed response/verdict in {block}')
            part = parts / f'question-{begin + j:04d}.json'
            derived = {'prompt_id': q['prompt_id'], 'records': records, 'block': block.name,
                       'seconds_amortized': result['seconds'] / len(selected)}
            if part.exists() and read_json(part) != derived:
                raise ValueError(f'Changed derived question shard {part}')
            write_json(part, derived)
        bank.extend(result['records'])
        seconds += result['seconds']
        peak = max(peak, result['peak_allocated_gib'])
        print(f"EVAL_QUESTIONS {begin + len(selected)}/{len(questions)} "
              f"block_seconds={result['seconds']:.2f}", flush=True)
    rows, metrics = summarize_records(bank, ks=(1, 2, 4, 6))
    metrics.update(parse_failure_rate=metrics['unparsed_rate'], truncation_rate=metrics['capped_rate'],
                   verifier_version=c['verifier_version'],
                   parse_failure_reasons=dict(Counter(r['parse_failure_reason'] for r in bank if r['parse_failed'])),
                   answer_marker_counts=dict(Counter(r['answer_marker'] or 'missing' for r in bank)),
                   evaluation_questions_per_block=questions_per_block,
                   generation_seconds=seconds, peak_allocated_gib=peak,
                   aggregation_wall_seconds=time.perf_counter() - wall,
                   duplicate_definition='mean over questions: (6 - unique whitespace-normalized responses)/6')
    if (out / 'responses.jsonl').exists():
        if read_jsonl(out / 'responses.jsonl') != bank:
            raise ValueError('Existing response bank differs from shards')
    else:
        write_jsonl(out / 'responses.jsonl', bank)
    write_json(out / 'per_prompt.json', rows)
    write_json(out / 'metrics.json', {'identity': identity, 'metrics': metrics})
    return metrics


def evaluate(c, assets_dir, data_dir, out, split, checkpoint=None, resume=False):
    manifest = verify_data(data_dir)
    assets = read_json(Path(assets_dir) / 'assets.json')
    if manifest['dataset_sha'] != assets['dataset_sha']:
        raise ValueError('Prepared assets and data refer to different dataset revisions')
    if manifest['split_seed'] != c['split_seed']:
        raise ValueError('Split seed differs from prepared data')
    adapter = None
    progress = {'rollout_batches': 0, 'optimizer_steps': 0, 'skipped_steps': 0,
                'generated_responses': 0, 'generated_tokens': 0}
    model_name = 'base'
    checkpoint_identity = None
    if checkpoint:
        cp = Path(checkpoint).resolve()
        if not (cp / 'COMMITTED').exists():
            raise ValueError('Supply a committed checkpoint DIRECTORY, not just adapter weights')
        checkpoint_identity = read_json(cp / 'identity.json')
        train_c = checkpoint_identity['config']
        for k in ('model_id', 'model_revision', 'prompt_style', 'system_prompt', 'prompt',
                  'max_prompt_tokens', 'max_completion_tokens'):
            if c[k] != train_c[k]:
                raise ValueError(f'Evaluation and training must share {k}; use the training configuration/overrides')
        if checkpoint_identity['data_hash'] != digest(manifest):
            raise ValueError('Checkpoint trained on different data manifest')
        if checkpoint_identity['assets_hash'] != digest(read_json(Path(assets_dir) / 'assets.json')):
            raise ValueError('Checkpoint base model assets differ')
        progress = read_json(cp / 'progress.json')
        model_name = checkpoint_identity['method']
        if split == 'test':
            run = cp.parent.parent
            summary = read_json(run / 'training_summary.json') if (run / 'training_summary.json').exists() else {}
            if (not summary.get('formal_complete') or (run / 'final').resolve() != cp
                or progress['rollout_batches'] != checkpoint_identity['rollout_budget']):
                raise ValueError('Test requires the final checkpoint at the predetermined budget')
        adapter = cp / 'adapter'
    identity = {'config': c, 'evaluation_contract': evaluation_contract(c), 'model': model_name,
                'baseline_description': 'initial Instruct without this experiment LoRA' if adapter is None else None,
                'split': split, 'checkpoint': str(Path(checkpoint).resolve()) if checkpoint else 'base',
                'checkpoint_identity': checkpoint_identity, 'progress': progress,
                'assets_hash': digest(read_json(Path(assets_dir) / 'assets.json')),
                'data_hash': digest(manifest), 'code_hashes': code_hashes()}
    with run_context(out, identity, resume=resume):
        if resume and (Path(out) / 'metrics.json').exists():
            saved = read_json(Path(out) / 'metrics.json')
            if saved['identity'] != identity:
                raise ValueError('Cached evaluation identity changed')
            print('REUSE_COMPLETE_EVALUATION', flush=True)
            return
        model, tokenizer = load_model(c, assets_dir, adapter=adapter)
        write_json(Path(out) / 'hardware.json', hardware_info())
        metrics = evaluate_bank(c, model, tokenizer, read_jsonl(Path(data_dir) / f'{split}.jsonl'), out, identity)
        print('EVAL_COMPLETE', metrics, flush=True)
