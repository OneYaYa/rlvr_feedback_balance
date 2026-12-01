"""Single remote CLI for the three centered polarity experiments; no stage orchestration."""
import argparse


def source(q):
    q.add_argument('--config', default='configs/llm.json')
    q.add_argument('--assets', default='artifacts/instruct-assets')
    q.add_argument('--data', default='artifacts/data')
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
    source(sub.add_parser('prepare-data', aliases=['prepare']))
    q = sub.add_parser('check')
    source(q)
    q.add_argument('--output-dir', default='runs/check')
    q.add_argument('--check-questions', type=int, default=3)
    q = sub.add_parser('train')
    source(q)
    q.add_argument('--method', choices=['psr', 'nsr', 'mixed'], required=True)
    q.add_argument('--output-dir', required=True)
    q.add_argument('--resume', action='store_true', help='Resume latest committed full state in output directory')
    q = sub.add_parser('evaluate')
    source(q)
    q.add_argument('--checkpoint', help='Committed checkpoint directory, e.g. runs/instruct100/psr/final; omit for initial Instruct')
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
    return p


def main():
    a = parser().parse_args()
    if a.command == 'summarize':
        from llm.summarize import summarize
        summarize(a.runs_dir, a.eval_dir, a.output_dir, a.bootstrap_replicates, splits=a.splits)
        return
    from llm.common import load_config, read_json
    config_keys = set(read_json(a.config))
    overrides = {k: v for k, v in vars(a).items() if k in config_keys and v is not None}
    # --seed also controls the data split unless --split-seed is explicitly supplied.
    if a.seed is not None and a.split_seed is None:
        overrides['split_seed'] = a.seed
    c = load_config(a.config, overrides)
    if a.command in ('prepare', 'prepare-data'):
        from llm.data import prepare
        prepare(c, a.assets, a.data)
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
