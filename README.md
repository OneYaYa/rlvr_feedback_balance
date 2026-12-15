# RLVR Feedback Balance

How does the balance between positive and negative feedback affect math reasoning? We trained five LoRA adapters from Qwen2.5-0.5B-Instruct on GSM8K. Each run used the same 1,000 training questions and six sampled responses per question. The initial Instruct model serves as the baseline.

## GSM8K test results

Mixed (λ = 0.50) led on pass@1, gaining **5.17 percentage points** over Base. PSR (λ = 1) led on pass@2, pass@4 and pass@6. **Bold** marks the highest score in each column for this training seed.

| Model | Positive weight λ | pass@1 | pass@2 | pass@4 | pass@6 |
|---|---:|---:|---:|---:|---:|
| Base (Initial Instruct) | — | 39.66% | 54.18% | 66.66% | 72.71% |
| PSR | 1.00 | 44.20% | **57.70%** | **69.26%** | **74.60%** |
| Mix75 | 0.75 | 43.87% | 57.13% | 68.04% | 73.16% |
| Mixed | 0.50 | **44.83%** | 57.58% | 68.75% | 74.30% |
| Mix25 | 0.25 | 44.43% | 57.50% | 68.39% | 73.31% |
| NSR | 0.00 | 43.16% | 56.62% | 68.43% | 74.15% |

![GSM8K gains over Base in percentage points. Mixed leads pass@1 (+5.17). PSR leads pass@2 (+3.52), pass@4 (+2.60) and pass@6 (+1.90).](results/test_comparison.png)

Each bar shows the adapter’s score minus the Base score in percentage points (pp), calculated before rounding. All five adapters improved on Base across all four metrics.

Each model answered all 1,319 test questions six times. The evaluator estimates pass@k from the number of correct samples per question. It accepts a correct final number in boxed or plain-text form. The paired bootstrap intervals compare each adapter with Base by resampling test questions.

[Results table](results/summary.csv) · [Paired intervals](results/paired_bootstrap.json) · [Training curves](results/training_curves.png) · [Plot script](results/plot_gains.py)

## Controlled comparisons

Two additional runs used λ = 0.50. Replacing the per-question mean reward with a fixed baseline of 0.5 yielded **44.10%** pass@1. Changing the training seed from 42 to 123 yielded **45.29%**. Both runs used the same GSM8K split and evaluation settings. [Ablation results](results/ablation/summary.csv)

## Run the experiment

Use Linux, Python 3.11 and one BF16-capable NVIDIA GPU. The recorded run used an RTX 5090. The first stage downloads the model and prepares GSM8K. Run the commands from the repository root after installing the dependencies in the [setup guide](ssh_run/REMOTE_RUNBOOK.md).

```bash
cd ssh_run
source scripts/remote_env.sh &&
bash scripts/run_stage.sh train --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh evaluate --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh ablation --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q
```

## Repository guide

- [Experiment code](ssh_run/) includes the training loop, numeric verifier, evaluation pipeline and [recorded configuration](ssh_run/configs/llm-1000.json).
- [Training records](results/training/) contain rollout metrics, effective configurations and training summaries for all seven adapters.
- [Evaluation records](results/evaluation/) contain aggregate and per-question scores for all eight models. Checkpoint paths in the records refer to the original training server.
- [Tests](tests/) cover feedback weighting, answer extraction, sampling, checkpoint recovery and the TRL loss. Run `python -m pytest -q` from the repository root.
