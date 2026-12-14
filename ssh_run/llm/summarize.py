"""Summarize only real artifacts. Absent/failed runs never acquire default scores."""
from pathlib import Path
import csv
import json
from .common import ARMS, read_json, read_jsonl, write_json, run_context
from src.eval_metrics import paired_prompt_bootstrap


def status_at(path):
    path = Path(path)
    if not (path / 'status.json').exists():
        return {'status': 'pending', 'reason': '尚未运行'}
    s = read_json(path / 'status.json')
    if s['status'] == 'failed':
        return {'status': 'failed', 'reason': s.get('error', '运行失败')}
    if s['status'] != 'completed':
        return {'status': 'pending', 'reason': f"{s['status']}: 尚无完整结果"}
    return {'status': 'completed', 'reason': ''}


def summarize(runs_dir, eval_dir, out, replicates=2000, splits=('test',), resume=False):
    if replicates < 1:
        raise ValueError('bootstrap replicates must be positive')
    splits = list(dict.fromkeys(splits))
    if not splits or any(split not in ('validation', 'test') for split in splits):
        raise ValueError('Select test and/or validation explicitly')
    root, eval_root, out = Path(runs_dir), Path(eval_dir), Path(out)
    with run_context(out, {'runs_dir': str(root.resolve()), 'eval_dir': str(eval_root.resolve()),
                           'bootstrap_replicates': replicates, 'splits': splits}, resume=resume):
        rows, pairs, examples, training = [], [], [], []
        summaries, identities = {}, {}
        for name in ARMS:
            path = root / name
            if (path / 'training_summary.json').exists():
                summaries[name] = read_json(path / 'training_summary.json')
            if (path / 'config.json').exists():
                identities[name] = read_json(path / 'config.json')
            log = path / 'train.jsonl'
            if log.exists():
                training.extend(read_jsonl(log))
        starts = {n: v['initial_adapter_hash'] for n, v in summaries.items()}
        start_mismatch = len(set(starts.values())) > 1
        common = None
        incompatible = set()
        for name, identity in identities.items():
            contract = {k: identity[k] for k in ('config', 'rollout_budget', 'example_budget',
                                                'train_questions', 'data_hash', 'assets_hash', 'code_hashes', 'versions')}
            if common is None:
                common = contract
            elif common != contract:
                incompatible.add(name)
        for split in splits:
            base_bank = None
            base_identity = None
            base_path = eval_root / split / 'base'
            if status_at(base_path)['status'] == 'completed' and (base_path / 'metrics.json').exists():
                base_bank = read_json(base_path / 'per_prompt.json')
                base_identity = read_json(base_path / 'metrics.json')['identity']
            for name in ('base', *ARMS):
                path = eval_root / split / name
                state = status_at(path)
                train_state = status_at(root / name) if name != 'base' else {'status': 'not_applicable'}
                summary = summaries.get(name, {})
                ident = identities.get(name, {})
                positive_weight, negative_weight = ARMS.get(name, (None, None))
                row = {'model': name, 'split': split, 'status': state['status'], 'reason': state['reason'],
                       'positive_weight': positive_weight, 'negative_weight': negative_weight,
                       'model_id': ident.get('config', {}).get('model_id'),
                       'training_status': train_state['status'],
                       'checkpoint': 'base' if name == 'base' else summary.get('checkpoint'),
                       'planned_rollout_batches': 0 if name == 'base' else ident.get('rollout_budget'),
                       'rollout_batches': 0 if name == 'base' else summary.get('rollout_batches'),
                       'train_questions': ident.get('train_questions'),
                       'examples_seen': summary.get('examples_seen'),
                       'optimizer_steps': 0 if name == 'base' else summary.get('optimizer_steps'),
                       'skipped_steps': 0 if name == 'base' else summary.get('skipped_steps'),
                       'train_generated_responses': 0 if name == 'base' else summary.get('generated_responses'),
                       'train_generated_tokens': 0 if name == 'base' else summary.get('generated_tokens'),
                       'training_seconds': summary.get('training_seconds'),
                       'checkpoint_seconds': summary.get('checkpoint_seconds'),
                       'validation_seconds': summary.get('validation_seconds'),
                       'train_peak_allocated_gib': summary.get('peak_allocated_gib'),
                       'initial_adapter_hash': summary.get('initial_adapter_hash'),
                       'seed': ident.get('config', {}).get('seed')}
                for key in ('mean_tokens', 'parse_failure_rate', 'truncation_rate', 'exact_duplicate_response_rate',
                            'parse_failure_reasons', 'answer_marker_counts',
                            'lora_grad_norm_before_clip_mean', 'gradient_norm_max'):
                    row['train_' + key] = summary.get(key)
                for category in ('all_correct', 'all_wrong', 'mixed'):
                    row['train_' + category + '_group_rate'] = (
                        summary[category + '_groups'] / summary['groups'] if summary.get('groups') else None)
                for k in (1, 2, 4, 6):
                    row[f'pass{k}'] = None
                    row[f'delta_pass{k}_pp'] = None
                    row[f'delta_pass{k}_lower_pp'] = None
                    row[f'delta_pass{k}_upper_pp'] = None
                metrics_file = path / 'metrics.json'
                if state['status'] == 'completed' and not metrics_file.exists():
                    row.update(status='failed', reason='completed 状态缺少 metrics.json')
                elif state['status'] == 'completed':
                    artifact = read_json(metrics_file)
                    identity = artifact['identity']
                    try:
                        if identity['model'] != name or identity['split'] != split:
                            raise ValueError('Evaluation model/split mismatch')
                        if name != 'base':
                            if start_mismatch or name in incompatible:
                                raise ValueError('Common initialization/configuration/budget mismatch')
                            if train_state['status'] != 'completed' or not summary.get('formal_complete'):
                                raise ValueError('Formal training not completed')
                            if identity['checkpoint'] != summary['checkpoint']:
                                raise ValueError('Evaluation does not use the predetermined final checkpoint')
                        if base_identity:
                            for key in ('data_hash', 'assets_hash', 'evaluation_contract', 'code_hashes'):
                                if identity[key] != base_identity[key]:
                                    raise ValueError(f'Base comparison contract mismatch: {key}')
                        row['checkpoint'] = identity['checkpoint']
                        row['model_id'] = identity['config']['model_id']
                        row.update(artifact['metrics'])
                        bank = read_json(path / 'per_prompt.json')
                        if base_bank is not None and name != 'base':
                            for k in (1, 2, 4, 6):
                                ci = paired_prompt_bootstrap(base_bank, bank, metric=f'pass{k}', seed=42, replicates=replicates)
                                row[f'delta_pass{k}_pp'] = 100*ci['mean_b_minus_a']
                                row[f'delta_pass{k}_lower_pp'] = 100*ci['lower']
                                row[f'delta_pass{k}_upper_pp'] = 100*ci['upper']
                                pairs.append({'model': name, 'split': split, 'metric': f'pass{k}',
                                              'unit': 'percentage_points', **{v: ci[v]*100 for v in ('mean_b_minus_a', 'lower', 'upper')},
                                              'prompts': ci['prompts'], 'scope': ci['scope']})
                            delta = {r['prompt_id']: r['correct'] for r in base_bank}
                            candidates = sorted(bank, key=lambda r: (-abs(r['correct']-delta[r['prompt_id']]), r['prompt_id']))[:20]
                            ids = {r['prompt_id'] for r in candidates}
                            for model_label, source in [('base', base_path), (name, path)]:
                                for r in read_jsonl(source / 'responses.jsonl'):
                                    if r['prompt_id'] in ids:
                                        examples.append({'comparison': name, 'model': model_label, 'split': split, **r})
                    except (ValueError, KeyError) as exc:
                        row.update(status='failed', reason=str(exc))
                        for k in (1, 2, 4, 6):
                            for key in (f'pass{k}', f'delta_pass{k}_pp', f'delta_pass{k}_lower_pp', f'delta_pass{k}_upper_pp'):
                                row[key] = None
                if train_state['status'] == 'failed' and row['status'] == 'pending':
                    row.update(status='failed', reason=train_state['reason'])
                if name != 'base':
                    attempts = [read_json(p) for p in (root / name).glob('status-attempt-*.json')]
                    row['process_wall_seconds_all_finished_attempts'] = sum(s.get('elapsed_seconds', 0.) for s in attempts)
                    row['checkpoints_missing_io_measurement'] = summary.get('checkpoints_missing_io_measurement')
                rows.append(row)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        write_json(out / 'summary.json', {'rows': rows, 'initial_adapter_hashes': starts,
                   'comparison_contract_mismatch': sorted(incompatible), 'bootstrap_unit': 'percentage_points',
                   'status': 'failed' if any(r['status'] == 'failed' for r in rows) else
                             ('completed' if all(r['status'] == 'completed' for r in rows) else 'pending')})
        write_json(out / 'paired_bootstrap.json', pairs)
        with (out / 'representative_responses.jsonl').open('w', encoding='utf-8') as stream:
            for r in examples:
                stream.write(json.dumps(r, ensure_ascii=False) + '\n')
        lines = ['# GSM8K 结果摘要', '', 'base 标签表示本次 RL 训练前的 Instruct 模型。',
                 'pass@k 为随机采样的组合估计；差值及区间单位均为百分点。', '']
        for r in rows:
            line = f"- {r['split']} / {r['model']}: {r['status']}"
            if r['status'] == 'completed':
                line += '；' + '，'.join(f"pass@{k}={r[f'pass{k}']:.4f}" for k in (1, 2, 4, 6))
                if r['delta_pass1_pp'] is not None:
                    line += f"；相对初始模型 pass@1 {r['delta_pass1_pp']:+.2f} pp [{r['delta_pass1_lower_pp']:+.2f}, {r['delta_pass1_upper_pp']:+.2f}]"
                    if r['delta_pass1_pp'] <= 0:
                        line += '；该次成功运行未观察到 pass@1 收益'
            else:
                line += '；' + (r['reason'] or '尚未运行，不填分数')
            lines.append(line)
        lines += ['', '各分支比较相同数据遍历预算；生成 token、有效更新和耗时可以不同，不能称计算成本完全相等。',
                  'bootstrap 对题目配对重采样，条件于当前模型和六次回答；不代表跨训练种子的置信区间。',
                  '单训练种子不能支持跨种子稳定性结论；pass@1 不是 greedy accuracy；不报告 pass@8 或大 k 结论。',
                  '缺失为 pending，已确认失败为 failed，只有成功评估后才能判断是否观察到收益。',
                  'train.jsonl 可能包含最后检查点后尚未持久化训练状态的批次；恢复会归档并重放这些批次。']
        (out / 'summary_zh.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        case_lines = ['# 代表性对比回答', '', '按六次采样中正确数变化绝对值排序；不把有限采样差异解释为确定的能力获得/遗忘。', '']
        for r in examples:
            case_lines.extend([f"## {r['split']} / {r['comparison']} / {r['model']} / {r['prompt_id']} / sample {r['sample_index']}",
                               '', r['question'], '', r['text'], '',
                               f"解析：{r['parsed_answer']}；标准：{r['gold']}；reward：{r['reward']}", ''])
        (out / 'examples.md').write_text('\n'.join(case_lines), encoding='utf-8')
        make_plots(out, rows, training)
        print(f"SUMMARY_READY {out / 'summary.csv'}", flush=True)


def make_plots(out, rows, training):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    for split in dict.fromkeys(r['split'] for r in rows):
        valid = [r for r in rows if r['split'] == split and r['status'] == 'completed']
        fig, ax = plt.subplots(figsize=(9, 4))
        if valid:
            x = np.arange(len(valid))
            for j, k in enumerate((1, 2, 4, 6)):
                ax.bar(x + (j-1.5)*.19, [r[f'pass{k}'] for r in valid], width=.19, label=f'pass@{k}')
            ax.set(xticks=x, xticklabels=['Initial Instruct' if r['model'] == 'base' else r['model'] for r in valid],
                   ylim=(0, 1), ylabel='Estimated probability')
            ax.legend()
        else:
            ax.text(.5, .5, 'pending: no completed evaluation', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'Final {split} — one training seed')
        fig.tight_layout()
        fig.savefig(out / f'{split}_comparison.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    panels = [('reward_mean', 'Train reward'), ('all_correct_rate', 'All-correct groups'),
              ('all_wrong_rate', 'All-wrong groups'), ('mixed_group_rate', 'Mixed groups'),
              ('lora_grad_norm_before_clip', 'LoRA norm before clipping'), ('mean_tokens', 'Completion tokens')]
    for ax, (key, title) in zip(axes.flat, panels):
        for name in ARMS:
            group = [r for r in training if r['method'] == name and r.get(key) is not None]
            if group:
                ax.plot([r['rollout_batch'] for r in group], [r[key] for r in group], label=name)
        ax.set(title=title, xlabel='Rollout batches (including skipped)')
        if ax.lines:
            ax.legend()
        else:
            ax.text(.5, .5, 'pending', ha='center', transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)
