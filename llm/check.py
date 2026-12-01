"""One remote comprehensive check. Never invoked by train, never run locally."""
from pathlib import Path
import copy
import tempfile
import time
from .common import (ARMS, run_context, write_json, write_jsonl, verify_data, read_jsonl,
                     require_versions, versions, hardware_info, digest, read_json)


def check(c, assets_dir, data_dir, out, count=3):
    report = {'status': 'unverified', 'checks': {}, 'note': 'Runtime results only; synthetic rewards never count as accuracy'}
    expected = ['dependencies', 'deterministic_runtime', 'gpu_bf16', 'cuda_build', 'cuda_kernel', 'directories_data',
                'verifier', 'advantage_math', 'microbatch_algebra', 'epoch_tail', 'real_sampling',
                'manual_output_review', 'evaluation_block_cache', 'zero_signal_guard', 'checkpoint_resume', 'real_short_training',
                'formal_start_isolation']
    expected += [prefix + method for method in ARMS for prefix in
                 ('real_gradient_', 'trl_microbatch_loss_', 'synthetic_gradient_', 'synthetic_update_')]
    report['checks'] = {name: {'status': 'unverified', 'reason': '尚未执行 / 前置检查未完成'} for name in expected}
    def record(name, status, reason, **extra):
        report['checks'][name] = {'status': status, 'reason': reason, **extra}
        write_json(Path(out) / 'check_report.json', report)
        print(f'CHECK {name}: {status} — {reason}', flush=True)
    def require(name, ok, reason, **extra):
        record(name, 'passed' if ok else 'failed', reason, **extra)
        if not ok:
            raise RuntimeError(f'{name}: {reason}')
    with run_context(out, {'config': c, 'check_questions': count, 'purpose': 'comprehensive check only'}):
        current = 'dependencies'
        try:
            import sys
            import shutil
            import torch
            import numpy as np
            from .advantages import shape_advantages
            from .model import (load_model, generate, adapter_digest, seed_all, prompt_text, configure_runtime, save_prompt)
            from .train import (TRLLoss, PromptSampler, apply_update, capture_rng, restore_rng,
                                save_checkpoint, rollout_budget)
            from src.eval_metrics import verify_answer, canonical_number, estimate_pass_at_k, VERIFIER_VERSION
            require_versions()
            require(current, sys.version_info[:2] == (3, 11), 'Pinned Python 3.11 and dependency versions', versions=versions())
            current = 'deterministic_runtime'
            runtime = configure_runtime()  # Set cuBLAS workspace BEFORE the first CUDA kernel.
            record(current, 'passed', 'Common deterministic runtime configured before CUDA work', runtime=runtime)
            current = 'gpu_bf16'
            require(current, torch.cuda.is_available() and torch.cuda.device_count() == 1
                    and torch.cuda.is_bf16_supported(), 'Exactly one visible CUDA GPU with BF16 support')
            require('cuda_build', torch.version.cuda == '12.8', 'Use the pinned torch 2.7.1 CUDA 12.8 wheel',
                    hardware=hardware_info())
            x = torch.ones((64, 64), device='cuda', dtype=torch.bfloat16)
            require('cuda_kernel', bool(torch.isfinite(x @ x).all()), 'Real BF16 matmul on selected GPU')
            del x
            current = 'directories_data'
            manifest = verify_data(data_dir)
            require(current, manifest['split_seed'] == c['split_seed']
                    and (Path(assets_dir) / 'assets.json').is_file()
                    and manifest['dataset_sha'] == read_json(Path(assets_dir) / 'assets.json')['dataset_sha']
                    and shutil.disk_usage(out).free >= 40 * 1024**3,
                    'Prepared assets, complete disjoint GSM8K partitions, writable output and >=40 GiB free disk')
            require('check_question_count', 1 <= count <= 8, 'check uses 1–8 fixed TRAIN questions only')
            current = 'verifier'
            cases = [(r'work \(\boxed{1,200.00}\).', '1200', 1),
                     (r'So, Weng earned \(\boxed{10}\) dollars.', '10', 1),
                     (r'Thus, Natalia sold a total of \(\boxed{72}\) clips in April and May.', '72', 1),
                     ('`boxed{5.0}`', '5', 1), ('#### 10 dollars.', '10', 1),
                     (r'\boxed{10} dollars plus 5', '10', 0),
                     (r'\boxed{10} dollars but incorrect.', '10', 0),
                     ('unboxed{10}', '10', 0),
                     (r'\boxed{-0.50}', '-0.5', 1), (r'\boxed{1201}', '1200', 0),
                     ('#### invalid earlier instruction\nFinal: \\boxed{1200}', '1200', 1),
                     ('\\boxed{1200}\nQuestion: unrelated problem 4 + 5', '1200', 0),
                     ('\\boxed{1200}\n#### corrupted', '1200', 0),
                     ('work\n#### 1,200.00', '1200', 1), ('#### -0.50', '-0.5', 1),
                     ('#### .25', '0.25', 1), ('#### 1201', '1200', 0),
                     ('answer is 1200', '1200', 0), ('#### nonsense', '1200', 0),
                     ('#### 1200\n#### corrupted', '1200', 0)]
            for text, gold, expected in cases:
                verdict = verify_answer(text, gold)
                require('verifier_' + str(cases.index((text, gold, expected))),
                        verdict['reward'] == expected, repr(text), verdict=verdict)
            require(current, canonical_number('-0.00') == '0' and c['verifier_version'] == VERIFIER_VERSION,
                    'Shared final-marker policy, actual unit-suffix regressions, continuation rejection, tampered answers and numeric equivalence')
            require('pass_at_k', estimate_pass_at_k(6, 1, 1) == 1/6
                    or abs(estimate_pass_at_k(6, 1, 1) - 1/6) < 1e-12, 'Combination estimator')
            require('pass_at_k_edges', estimate_pass_at_k(6, 0, 6) == 0
                    and estimate_pass_at_k(6, 1, 6) == 1, 'n-c<k boundary')
            current = 'advantage_math'
            rewards = [1, 0, 0, 0, 0, 0] + [1]*6 + [0]*6 + [1, 1, 1, 0, 0, 0]
            for method in ARMS:
                a, b, s = shape_advantages(rewards, 6, method)
                assert s['rescale'] == 1.0
                torch.testing.assert_close(b.abs().mean(), a.abs().mean() * 0.5)
                if method == 'mixed':
                    torch.testing.assert_close(a * 0.5, b)
                elif method == 'psr':
                    torch.testing.assert_close(b, a.clamp(min=0))
                    assert bool((b >= 0).all()) and bool((b[a <= 0] == 0).all())
                else:
                    torch.testing.assert_close(b, a.clamp(max=0))
                    assert bool((b <= 0).all()) and bool((b[a >= 0] == 0).all())
                assert not b.requires_grad and s['zero_signal_groups'] == 2
                for r in ([0]*12, [1]*12, [0]*6+[1]*6):
                    _, zero, zs = shape_advantages(r, 6, method)
                    assert not zs['has_signal'] and bool((zero == 0).all()) and bool(torch.isfinite(zero).all())
                    assert zs['rescale'] == 1.0
            require(current, True, 'Six-answer centering, rescale=1, direct polarity weights, mixed=0.5A, homogeneous zeros')
            # Gradient of the exact Dr. GRPO ratio loss with unequal token lengths, including tail slices.
            for method in ARMS:
                _, b, _ = shape_advantages(rewards, 6, method)
                logits = torch.zeros((len(b), 7), requires_grad=True)
                mask = torch.arange(7)[None, :] < (torch.arange(len(b)) % 7 + 1)[:, None]
                full = -(torch.exp(logits - logits.detach()) * b[:, None] * mask).sum() / (len(b)*7)
                ref = torch.autograd.grad(full, logits)[0]
                for width in (1, 5, 7):
                    loss = sum(-(torch.exp(logits[i:i+width] - logits[i:i+width].detach())
                                 * b[i:i+width, None] * mask[i:i+width]).sum() / (len(b)*7)
                               for i in range(0, len(b), width))
                    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], ref)
            record('microbatch_algebra', 'passed', 'Synthetic unscaled B coefficients and common loss/gradient denominator invariant to 1/5/7 slices')
            sampler = PromptSampler(9, c['seed'])
            first, tail = sampler.take(8), sampler.take(8)
            assert len(first) == 8 and len(tail) == 1 and len(set(first + tail)) == 9
            resumed_sampler = PromptSampler(9, 0)
            resumed_sampler.load_state_dict(copy.deepcopy(sampler.state_dict()))
            assert sampler.take(8) == resumed_sampler.take(8)
            record('epoch_tail', 'passed', 'No dropped questions, no cross-epoch filling; sampler state resumes')
            current = 'real_sampling'
            questions = read_jsonl(Path(data_dir) / 'train.jsonl')[:count]
            model, tokenizer = load_model(c, assets_dir, train=True)
            save_prompt(out, c, tokenizer)
            params = {n: p for n, p in model.named_parameters() if p.requires_grad}
            initial = {n: p.detach().cpu().clone() for n, p in params.items()}
            initial_hash = adapter_digest(model)
            def reset_adapter():
                with torch.no_grad():
                    for n, p in params.items():
                        p.copy_(initial[n].to(p.device))
                model.zero_grad(set_to_none=True)
            seed_all(c['seed'])
            records, tensors, elapsed = generate(c, model, tokenizer, questions, n=6)
            write_jsonl(Path(out) / 'real_responses.jsonl', records)
            for r in records:
                print(f"\nQUESTION {r['prompt_id']} SAMPLE {r['sample_index']}\nINPUT:\n{r['input_text']}"
                      f"\nCOMPLETE RESPONSE:\n{r['text']}\nPARSED={r['parsed_answer']} GOLD={r['gold']} REWARD={r['reward']}", flush=True)
            for q in questions:
                bank = [r for r in records if r['prompt_id'] == q['prompt_id']]
                assert len(bank) == 6 and {r['sample_index'] for r in bank} == set(range(6))
                expected = prompt_text(c, tokenizer, q['question'])
                assert all(r['input_text'] == expected for r in bank)
                altered = dict(q, gold='INTENTIONALLY_WRONG', gold_raw='SECRET_REFERENCE', reward=999)
                assert prompt_text(c, tokenizer, altered['question']) == expected
                encoded = tokenizer(expected, add_special_tokens=False)['input_ids']
                indices = [i for i, r in enumerate(records) if r['prompt_id'] == q['prompt_id']]
                assert all(tensors[i][0].tolist() == encoded for i in indices)
            record(current, 'passed', 'Actual six sampling draws per fixed training question; distinct sample indices, no answer-bearing input fields',
                   responses=len(records), seconds=elapsed,
                   unique_texts=len({r['text'] for r in records}),
                   caveat='Identical text can occur in independent draws; uniqueness is not a proof of independence')
            record('manual_output_review', 'unverified', 'Inspect complete outputs in real_responses.jsonl and console for semantic parsing / leakage issues')
            with tempfile.TemporaryDirectory(prefix='rlvr-check-', dir=out) as tmp:
                current = 'evaluation_block_cache'
                from unittest.mock import patch
                from .evaluate import evaluate_bank
                # Reuse the actual TRAIN-sampled bank only to exercise persistence and grouping.
                # These temporary metrics are NOT a T=.8 evaluation / test accuracy estimate.
                def reuse_actual_bank(config, actor, tok, selected, n, evaluation=False):
                    selected_ids = {q['prompt_id'] for q in selected}
                    chosen = [i for i, r in enumerate(records) if r['prompt_id'] in selected_ids]
                    return ([records[i] for i in chosen], [tensors[i] for i in chosen],
                            elapsed * len(chosen) / len(records))
                cache = Path(tmp) / 'cache-contract'
                cache_identity = {'purpose': 'check cache on actual TRAIN-sampled responses; not evaluation accuracy',
                                  'config': c, 'split': 'train'}
                with patch('llm.evaluate.generate', side_effect=reuse_actual_bank):
                    evaluate_bank(c, model, tokenizer, questions, cache, cache_identity)
                first_shard = sorted((cache / 'questions').glob('question-*.json'))[0]
                first_shard.unlink()  # An interrupted derived write must not force generation again.
                with patch('llm.evaluate.generate', side_effect=AssertionError('Cache unexpectedly regenerated')):
                    evaluate_bank(c, model, tokenizer, questions, cache, cache_identity)
                require(current, read_jsonl(cache / 'responses.jsonl') == records and first_shard.exists(),
                        'Complete response groups and committed blocks reuse actual training answers; derived shards rebuild without new generation')
                current = 'real_trl_paths'
                engine = TRLLoss(c, model, tokenizer, questions, tmp, 2)
                def new_optim():
                    opt = torch.optim.AdamW(list(params.values()), lr=c['learning_rate'], weight_decay=0)
                    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
                true_rewards = [r['reward'] for r in records]
                populated_optimizer = None
                for method in ARMS:
                    reset_adapter()
                    _, b, stats = shape_advantages(true_rewards, 6, method)
                    opt, sched = new_optim()
                    if stats['has_signal']:
                        update = apply_update(c, model, tokenizer, engine, opt, sched, tensors, b, True)
                        require('real_gradient_' + method, update['lora_grad_norm_before_clip'] > 0
                                and adapter_digest(model) != initial_hash,
                                'Real verifier rewards produced a finite gradient and an actual temporary update', **update)
                    else:
                        record('real_gradient_' + method, 'unverified', 'Real answers all homogeneous; no effective real-reward update observed')
                    reset_adapter()
                    synth = ([1, 0, 0, 0, 0, 0] * count)
                    _, sb, _ = shape_advantages(synth, 6, method)
                    opt, sched = new_optim()
                    # Same real token bank, explicitly synthetic reward; compare actual TRL loss gradients.
                    reference_loss = engine.backward(model, tensors, sb, tokenizer, 1)
                    reference = {n: p.grad.detach().cpu().clone() for n, p in params.items() if p.grad is not None}
                    model.zero_grad(set_to_none=True)
                    alternate_loss = engine.backward(model, tensors, sb, tokenizer, 2)
                    require('trl_microbatch_loss_' + method, abs(reference_loss - alternate_loss) < 1e-5,
                            'Actual TRL loss: microbatch 1 versus 2, synthetic reward only')
                    for n, p in params.items():
                        if n in reference:
                            torch.testing.assert_close(p.grad.detach().cpu(), reference[n], atol=3e-4, rtol=3e-2)
                    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), c['max_grad_norm'], error_if_nonfinite=True)
                    record('synthetic_gradient_' + method, 'passed' if float(norm) > 0 else 'unverified',
                           'Actual model / TRL gradients, synthetic rewards only' if float(norm) > 0 else
                           'Synthetic coefficients cancel on this actual response bank; no effective gradient observed')
                    if float(norm) > 0:
                        opt.step()
                        sched.step()
                        populated_optimizer = (opt, sched)
                    model.zero_grad(set_to_none=True)
                    if float(norm) > 0:
                        require('synthetic_update_' + method, adapter_digest(model) != initial_hash, 'Temporary adapter changed, synthetic reward only')
                    else:
                        record('synthetic_update_' + method, 'unverified', 'No synthetic effective update on the reused real token bank')
                current = 'zero_signal_guard'
                # Exercise the production guard after Adam has nonempty moment state.
                if populated_optimizer is not None:
                    opt, sched = populated_optimizer
                before = adapter_digest(model)
                opt_before = copy.deepcopy(opt.state_dict())
                sched_before = copy.deepcopy(sched.state_dict())
                for r in ([0]*len(records), [1]*len(records)):
                    _, zero, zs = shape_advantages(r, 6, 'mixed')
                    update = apply_update(c, model, tokenizer, engine, opt, sched, tensors, zero, zs['has_signal'])
                    assert not update['updated'] and before == adapter_digest(model)
                    assert sched.state_dict() == sched_before
                    assert opt.state_dict()['param_groups'] == opt_before['param_groups']
                    for pid, state in opt_before['state'].items():
                        for key, value in state.items():
                            actual = opt.state_dict()['state'][pid][key]
                            if torch.is_tensor(value):
                                torch.testing.assert_close(actual, value, atol=0, rtol=0)
                            else:
                                assert actual == value
                record(current, 'passed' if populated_optimizer is not None else 'unverified',
                       'All-wrong/all-correct skip leaves weights, Adam moments and scheduler unchanged'
                       if populated_optimizer is not None else 'Skip unchanged, but a populated Adam state was not available')
                current = 'checkpoint_resume'
                # A real training attempt: use the actual checker reward, even if it has zero signal.
                reset_adapter()
                opt, sched = new_optim()
                sampler = PromptSampler(len(questions), c['seed'])
                sampler.take(count)
                _, rb, rs = shape_advantages(true_rewards, 6, 'mixed')
                update = apply_update(c, model, tokenizer, engine, opt, sched, tensors, rb, rs['has_signal'])
                progress = {'rollout_batches': 1, 'optimizer_steps': int(update['updated']),
                            'skipped_steps': int(not update['updated'])}
                identity = {'purpose': 'check temporary only', 'config': c}
                cp = save_checkpoint(tmp, model, tokenizer, opt, sched, sampler, progress, identity)
                expected_hash = adapter_digest(model)
                # Reference continuation on the same fixed tokens, then reconstruct every saved state.
                next_b = shape_advantages([1, 0, 0, 0, 0, 0]*count, 6, 'mixed')[1]
                reference_draws = random_draws()
                apply_update(c, model, tokenizer, engine, opt, sched, tensors, next_b, True)
                continued_hash = adapter_digest(model)
                continued_opt = copy.deepcopy(opt.state_dict())
                continued_sched = copy.deepcopy(sched.state_dict())
                from peft import load_peft_weights, set_peft_model_state_dict
                set_peft_model_state_dict(model, load_peft_weights(str(cp / 'adapter'), device='cpu'))
                require('adapter_reload', adapter_digest(model) == expected_hash, 'Saved adapter restored into the same frozen Instruct model')
                state = torch.load(cp / 'training_state.pt', map_location='cpu', weights_only=False)
                opt, sched = new_optim()
                opt.load_state_dict(state['optimizer'])
                sched.load_state_dict(state['scheduler'])
                recovered = PromptSampler(len(questions), 0)
                recovered.load_state_dict(state['sampler'])
                assert recovered.state_dict() == sampler.state_dict()
                restore_rng(state['rng'])
                assert random_draws() == reference_draws
                apply_update(c, model, tokenizer, engine, opt, sched, tensors, next_b, True)
                require(current, adapter_digest(model) == continued_hash and state['progress'] == progress
                        and sched.state_dict() == continued_sched,
                        'Checkpoint reload and same-bank synthetic continuation match; RNG/sampler/counters restored')
                for pid, st in continued_opt['state'].items():
                    for key, value in st.items():
                        if torch.is_tensor(value):
                            torch.testing.assert_close(opt.state_dict()['state'][pid][key], value, atol=0, rtol=0)
                record('real_short_training', 'passed' if update['updated'] else 'unverified',
                       'Real-reward temporary training attempt saved/restored; '
                       + ('effective update observed' if update['updated'] else 'zero signal; effective continuation validated with synthetic rewards only'))
                reset_adapter()
                assert adapter_digest(model) == initial_hash
                record('formal_start_isolation', 'passed', 'All temporary adapters/states discarded; formal train builds a new adapter from the common seed')
            report['status'] = 'failed' if any(v['status'] == 'failed' for v in report['checks'].values()) else (
                'unverified' if any(v['status'] == 'unverified' for v in report['checks'].values()) else 'passed')
            report['initial_adapter_hash'] = initial_hash
        except BaseException as exc:
            if report['checks'].get(current, {}).get('status') != 'failed':
                record(current, 'failed', repr(exc))
            report['status'] = 'failed'
            raise
        finally:
            write_json(Path(out) / 'check_report.json', report)
            lines = ['# 综合检查', '', f"总体：{report['status']}", '']
            lines += [f"- {k}: {v['status']} — {v['reason']}" for k, v in report['checks'].items()]
            (Path(out) / 'check_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def random_draws():
    import random
    import numpy as np
    import torch
    return (random.random(), float(np.random.random()), float(torch.rand(())), float(torch.rand((), device='cuda')))
