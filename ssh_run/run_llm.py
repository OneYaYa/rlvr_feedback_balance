"""Run the GSM8K feedback balance experiments."""
import argparse
from llm.common import ADVANTAGE_BASELINES, ARMS


def paths(q):
    q.add_argument('--config', default='configs/llm.json')
    q.add_argument('--assets', default='artifacts/qwen25-05b-instruct')
    q.add_argument('--data', default='artifacts/data')


def source(q):
    paths(q)
    options = [('--model', 'model_id', str), ('--learning-rate', 'learning_rate', float),
               ('--num-train-epochs', 'num_train_epochs', float),
               ('--max-rollout-batches', 'max_rollout_batches', int),
               ('--rollout-batch-questions', 'prompts_per_rollout', int),
               ('--generation-microbatch', 'generation_microbatch', int),
               ('--train-microbatch', 'loss_microbatch', int),
               ('--max-prompt-length', 'max_prompt_tokens', int),
               ('--max-completion-length', 'max_completion_tokens', int),
               ('--seed', 'seed', int), ('--split-seed', 'split_seed', int),
               ('--limit-train-questions', 'limit_train_questions', int),
               ('--save-every', 'save_every', int), ('--validation-every', 'validation_every', int)]
    for flag, dest, kind in options:
        q.add_argument(flag, dest=dest, type=kind, default=None)
    q.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=None)
    q.add_argument('--num-generations', dest='group_size', type=int, default=None,
                   help='Formal comparison requires 6; another value is rejected')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare-data', aliases=['prepare'])
    source(q)
    q.add_argument('--resume', action='store_true', help='Resume an interrupted model or data preparation')
    q = sub.add_parser('check')
    source(q)
    q.add_argument('--output-dir', default='runs/check')
    q.add_argument('--check-questions', type=int, default=3)
    q = sub.add_parser('train')
    source(q)
    q.add_argument('--method', choices=ARMS, required=True)
    q.add_argument('--verifier', choices=['lenient', 'strict'], help='Override the training reward verifier')
    q.add_argument('--advantage-baseline', choices=ADVANTAGE_BASELINES,
                   help='Choose the reward baseline used to compute advantages')
    q.add_argument('--output-dir', required=True)
    q.add_argument('--resume', action='store_true', help='Resume latest committed full state in output directory')
    q = sub.add_parser('evaluate')
    source(q)
    q.add_argument('--checkpoint', help='Committed checkpoint directory. Omit for initial Instruct evaluation.')
    q.add_argument('--split', choices=['validation', 'test'], required=True)
    q.add_argument('--output-dir', required=True)
    q.add_argument('--resume', action='store_true', help='Reuse verified cached shards / completed evaluation')
    q = sub.add_parser('summarize')
    q.add_argument('--runs-dir', default='runs')
    q.add_argument('--eval-dir', default='runs/eval')
    q.add_argument('--output-dir', required=True)
    q.add_argument('--bootstrap-replicates', type=int, default=2000)
    q.add_argument('--splits', nargs='+', choices=['validation', 'test'], default=['test'],
                   help='Splits to summarize; default: test only')
    q.add_argument('--resume', action='store_true', help='Rebuild summary for the same inputs')
    q = sub.add_parser('stage', help='Run all jobs in a stage, sequentially')
    paths(q)
    q.add_argument('stage', choices=['train', 'evaluate', 'ablation'])
    q.add_argument('--run-dir', default='runs/qwen25-05b-lenient')
    q.add_argument('--resume', action='store_true', help='Resume existing jobs and start missing jobs')
    return p


def main():
    a = parser().parse_args()
    if a.command == 'stage':
        from llm.plan import run_stage
        run_stage(a.stage, a.config, a.assets, a.data, a.run_dir, a.resume)
        return
    if a.command == 'summarize':
        from llm.summarize import summarize
        summarize(a.runs_dir, a.eval_dir, a.output_dir, a.bootstrap_replicates, splits=a.splits, resume=a.resume)
        return
    from llm.common import load_config, read_json
    config_keys = set(read_json(a.config))
    overrides = {k: v for k, v in vars(a).items() if k in config_keys and v is not None}
    # --seed also controls the data split unless --split-seed is explicitly supplied.
    if a.seed is not None and a.split_seed is None:
        overrides['split_seed'] = a.seed
    verifier = getattr(a, 'verifier', None)
    if verifier:
        from src.eval_metrics import VERIFIER_MODES
        overrides['verifier_version'] = VERIFIER_MODES[verifier]
    baseline = getattr(a, 'advantage_baseline', None)
    if baseline is not None:
        overrides['advantage_baseline'] = baseline
    c = load_config(a.config, overrides)
    if a.command in ('prepare', 'prepare-data'):
        from llm.data import prepare
        prepare(c, a.assets, a.data, resume=a.resume)
    elif a.command == 'check':
        from llm.check import check
        check(c, a.assets, a.data, a.output_dir, a.check_questions)
    elif a.command == 'train':
        from llm.train import train
        train(c, a.assets, a.data, a.output_dir, a.method, resume=a.resume)
    elif a.command == 'evaluate':
        from llm.evaluate import evaluate
        evaluate(c, a.assets, a.data, a.output_dir, a.split, a.checkpoint, a.resume)


if __name__ == '__main__':
    main()
