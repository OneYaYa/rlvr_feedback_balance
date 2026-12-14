"""Matched mixed-arm comparisons for the advantage baseline and training seed."""
import csv
import os
from pathlib import Path
import tempfile

from .common import FIXED_HALF_BASELINE, GROUP_MEAN_BASELINE, read_json
from src.eval_metrics import paired_prompt_bootstrap

CONTROL = 'mixed'


def ablation_cases(c):
    seed = 123 if c['seed'] != 123 else 124
    return {
        'fixed_baseline': {
            'train_args': ('--advantage-baseline', FIXED_HALF_BASELINE),
            'overrides': {'advantage_baseline': FIXED_HALF_BASELINE},
        },
        'alternate_seed': {
            'train_args': ('--seed', seed, '--split-seed', c['split_seed']),
            'overrides': {'seed': seed},
        },
    }


def summarize_ablations(root, c):
    root = Path(root)
    control = root / 'eval' / 'test' / CONTROL
    baseline = read_json(control / 'metrics.json')
    baseline_rows = read_json(control / 'per_prompt.json')
    control_identity = baseline['identity']
    train_identity = control_identity['checkpoint_identity']
    ablation_root = root / 'ablation'
    rows = []
    for name, case in ablation_cases(c).items():
        path = ablation_root / name / 'eval'
        artifact = read_json(path / 'metrics.json')
        identity = artifact['identity']
        expected_training = {**train_identity, 'config': {**c, **case['overrides']}}
        if identity['checkpoint_identity'] != expected_training:
            raise ValueError(f'Training contract differs beyond the intended override for {name}')
        for key in ('split', 'model', 'data_hash', 'assets_hash', 'evaluation_contract', 'code_hashes'):
            if identity[key] != control_identity[key]:
                raise ValueError(f'Evaluation contract mismatch for {name}: {key}')
        train_c = expected_training['config']
        variant_rows = read_json(path / 'per_prompt.json')
        for k in (1, 2, 4, 6):
            metric = f'pass{k}'
            ci = paired_prompt_bootstrap(baseline_rows, variant_rows, metric, seed=42,
                                         replicates=c['bootstrap_replicates'])
            rows.append({'experiment': name, 'control': CONTROL, 'metric': f'pass@{k}',
                         'positive_weight': expected_training['positive_weight'],
                         'train_seed': train_c['seed'], 'split_seed': train_c['split_seed'],
                         'advantage_baseline': train_c.get('advantage_baseline', GROUP_MEAN_BASELINE),
                         'training_verifier': train_c['verifier_version'], 'eval_verifier': c['verifier_version'],
                         'control_optimizer_steps': control_identity['progress']['optimizer_steps'],
                         'optimizer_steps': identity['progress']['optimizer_steps'],
                         'control_score': baseline['metrics'][metric], 'score': artifact['metrics'][metric],
                         'delta_pp': 100 * ci['mean_b_minus_a'], 'lower_pp': 100 * ci['lower'],
                         'upper_pp': 100 * ci['upper'], 'prompts': ci['prompts']})
    out = ablation_root / 'summary.csv'
    file = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=ablation_root, delete=False)
    draft = Path(file.name)
    try:
        with file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        os.replace(draft, out)
    finally:
        draft.unlink(missing_ok=True)
    print(f'ABLATION_SUMMARY {out}', flush=True)
