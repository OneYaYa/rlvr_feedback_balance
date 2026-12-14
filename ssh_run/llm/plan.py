"""Sequential experiment stages. Each GPU job runs in a fresh process."""
from pathlib import Path
import shlex
import subprocess
import sys

from .common import ARMS, GROUP_MEAN_BASELINE, ROOT, load_config, read_json


def freeze(*args, **kwargs):
    raise RuntimeError('pilot/profile/freeze and midterm/final stages are retired. See REMOTE_RUNBOOK.md; run_llm.py train is standalone.')


def run_stage(stage, config, assets, data, run_dir, resume=False):
    from src.eval_metrics import LENIENT_VERIFIER

    c = load_config(config)
    if c['model_id'] != 'Qwen/Qwen2.5-0.5B-Instruct' or c['verifier_version'] != LENIENT_VERIFIER:
        raise ValueError('The staged comparison requires Qwen/Qwen2.5-0.5B-Instruct and the lenient baseline config')
    if c.get('advantage_baseline', GROUP_MEAN_BASELINE) != GROUP_MEAN_BASELINE:
        raise ValueError('The main comparison uses the per-question mean advantage baseline')
    root = Path(run_dir)
    source = ('--config', config, '--assets', assets, '--data', data)

    def run(command, *args, out=None):
        argv = [sys.executable, str(ROOT / 'run_llm.py'), command]
        if command != 'summarize':
            argv.extend(source)
        argv.extend(map(str, args))
        if out is not None:
            argv.extend(('--output-dir', str(out)))
            if resume and out.exists():
                argv.append('--resume')
        print(shlex.join(argv), flush=True)
        subprocess.run(argv, check=True)

    eval_root = root / 'eval'
    if stage == 'train':
        if resume:
            run('prepare-data', '--resume')
        else:
            run('prepare-data')
        for method in ARMS:
            run('train', '--method', method, out=root / method)
    elif stage == 'evaluate':
        for method in ARMS:
            directory = root / method
            final = directory / 'final'
            if not (final / 'COMMITTED').is_file() or not (directory / 'training_summary.json').is_file():
                raise ValueError(f'Complete stage train first. Missing committed checkpoint {final}')
            identity = read_json(final / 'identity.json')
            if identity['config'] != c or identity['method'] != method:
                raise ValueError(f'Checkpoint does not match the main experiment configuration: {final}')
        run('evaluate', '--split', 'test', out=eval_root / 'test' / 'base')
        for method in ARMS:
            run('evaluate', '--split', 'test', '--checkpoint', root / method / 'final',
                out=eval_root / 'test' / method)
        run('summarize', '--runs-dir', root, '--eval-dir', eval_root,
            '--bootstrap-replicates', c['bootstrap_replicates'], out=root / 'summary')
        if read_json(root / 'summary' / 'summary.json')['status'] != 'completed':
            raise ValueError('Main comparison incomplete. See summary/summary.csv')
    elif stage == 'ablation':
        from .ablation import CONTROL, ablation_cases, summarize_ablations

        summary = root / 'summary' / 'summary.json'
        if not summary.is_file() or read_json(summary)['status'] != 'completed':
            raise ValueError('Complete stage evaluate before stage ablation')
        control = read_json(eval_root / 'test' / CONTROL / 'metrics.json')['identity']
        if control['config'] != c:
            raise ValueError('The main comparison used a different configuration')
        for name, case in ablation_cases(c).items():
            out = root / 'ablation' / name
            run('train', '--method', CONTROL, *case['train_args'], out=out)
            run('evaluate', '--split', 'test', '--checkpoint', out / 'final', out=out / 'eval')
        summarize_ablations(root, c)
    else:
        raise ValueError(f'Unknown stage: {stage}')
