# RLVR Feedback Balance

Train LoRA adapters directly with reinforcement learning on GSM8K from `Qwen/Qwen2.5-0.5B-Instruct`. Each run starts independently from the same published Instruct weights and a fresh adapter. The training pipeline has no SFT stage. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)

## Run on a GPU server

On Linux with Python 3.11, activate your environment and run these commands inside the uploaded `ssh_run/` directory. [Remote setup and recovery](REMOTE_RUNBOOK.md)

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-llm.txt
source scripts/remote_env.sh
```

```bash
bash scripts/run_stage.sh train --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh evaluate --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh ablation --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q
```

You can also run each line as a separate stage by removing its trailing `&&`. The stages run on one GPU and stop at the first failed job.

| Stage | Work | Output under `runs/qwen25-05b-1000q/` |
|---|---|---|
| `train` | Prepare the model and GSM8K splits, then train all five feedback weights | `{psr,mix75,mixed,mix25,nsr}/final` and training logs |
| `evaluate` | Evaluate the initial Instruct model and all five final adapters on the full GSM8K test split | `eval/test/`, `summary/summary.csv`, plots and paired bootstrap intervals |
| `ablation` | Train and evaluate two variants of the 0.5 arm and compare each with the main 0.5 result | `ablation/summary.csv` and per-variant training and evaluation artifacts |

## Feedback weights

Each question gets six sampled completions. Rewards are centered within its six-completion group. Given positive weight `λ`, the loss receives the shaped advantage `B`.

```text
A = reward − mean_group(reward)
B = λ · max(A, 0) + (1 − λ) · min(A, 0)
```

| Method | Positive weight λ | Negative weight 1 − λ |
|---|---:|---:|
| `psr` | 1.00 | 0.00 |
| `mix75` | 0.75 | 0.25 |
| `mixed` | 0.50 | 0.50 |
| `mix25` | 0.25 | 0.75 |
| `nsr` | 0.00 | 1.00 |

The implementation passes `B` directly to TRL's Dr. GRPO loss. For the main five arms, all-correct and all-wrong groups have zero advantage. A rollout with only zero advantages consumes its rollout budget and skips the optimizer step.

## Lenient numeric reward

The verifier extracts one final number from the generated completion and compares its normalized decimal value with the GSM8K reference. It gives priority to the last explicit answer cue, such as a box, `####`, or “The answer is”. It can also extract a number from a plain numeric conclusion or an equation ending in its result. Decimal signs, thousands separators and trailing zeros are normalized. Completion records include the extracted answer, extraction cue, reference, binary reward and any parse failure. The reference is used only after extraction and never enters the model prompt.

| Example output when the reference is 12 | Extracted | Lenient reward | Strict reward |
|---|---:|---:|---:|
| `\boxed{12}` | 12 | 1 | 1 |
| The answer is 12. | 12 | 1 | 0 |
| `\boxed{13}` | 13 | 0 | 0 |
| The answer is 13. | 13 | 0 | 0 |
| I'm not sure. | — | 0 | 0 |

The lenient verifier is a numeric parser for GSM8K. It accepts common presentation variants of a decimal and records unextractable outputs as parse failures. It does not evaluate arbitrary expressions.

## Controlled comparisons

- `fixed_baseline` replaces each question's mean reward with the constant 0.5 when computing the advantage. At positive weight 0.5, that gives a shaped advantage of +0.25 for a correct response and −0.25 for an incorrect response. This tests the effect of group centering, including whether learning from all-correct and all-wrong groups changes the outcome. The training reward, prompt and seed match `mixed`.
- `alternate_seed` keeps lenient training reward and changes the training seed from 42 to 123. The seed affects adapter initialization, training-question order and rollout sampling.

Both use the same 0.5B checkpoint, GSM8K split seed 42, rollout budget and LoRA settings. Both final adapters are evaluated with the main lenient verifier and evaluation seed 42. The report gives paired differences against `mixed` in percentage points for sampled pass@1/2/4/6 and records optimizer-step counts. Bootstrap intervals resample test questions and describe uncertainty conditional on these runs. The second seed checks sensitivity at the 0.5 setting.

The recorded run used 1,000 training questions per adapter in 167 batches, with six sampled answers per question. The first 166 batches each contain six questions and the final batch contains four. Evaluation uses six samples for each of the 1,319 GSM8K test questions. [Recorded configuration](configs/llm-1000.json)

Omitting `--config` selects the 250-batch preset with 1,500 training questions. [Default configuration](configs/llm.json)

The CLI is in `run_llm.py`, the training and evaluation code is in `llm/`, and the shared numeric verifier is in `src/eval_metrics.py`.
