# Remote experiment runbook

Use a compatible Linux NVIDIA GPU environment with Python 3.11. The original target was an RTX 5090 with 32 GB VRAM and a driver supporting CUDA 12.8. These commands describe the workflow; publishing the repository does not rerun training or validate a new environment.

## Setup and preparation

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-llm.txt
source scripts/remote_env.sh
python run_llm.py prepare-data --config configs/llm.json \
  --assets artifacts/instruct-assets --data artifacts/data --seed 42
python run_llm.py check --config configs/llm.json --output-dir runs/instruct-check
```

Preparation downloads the model snapshot and prepares pinned GSM8K splits. Existing data are checked before reuse. Read `check_report.json` and `check_report.md`, including any unverified items, before formal training. The check uses temporary training state; formal methods initialize independently.

## Train with repository defaults

Use fresh output directories. These runs use 100 rollout batches and six questions per rollout, rather than the recorded experiment's 125 batches and eight questions.

```bash
for method in psr nsr mixed; do
  python run_llm.py train --config configs/llm.json \
    --assets artifacts/instruct-assets --data artifacts/data \
    --method "$method" --output-dir "runs/instruct100-unscaled/$method" || break
done
```

Each question always receives six responses. A full default rollout has 36 responses, generated in microbatches of 18 and backpropagated in microbatches of six. The loss microbatch must divide the rollout response count. If memory requires smaller microbatches, explicitly apply consistent settings to all methods and evaluation in new output directories.

For the recorded settings, use `final_submission/reproducibility/code/configs/llm.actual.json` and consult the reproducibility notes in that bundle. The source snapshot has its own `configs/llm.actual.json`.

## Evaluate and summarize

```bash
python run_llm.py evaluate --config configs/llm.json \
  --split test --output-dir runs/instruct100-unscaled/eval/test/base
for method in psr nsr mixed; do
  python run_llm.py evaluate --config configs/llm.json \
    --checkpoint "runs/instruct100-unscaled/$method/final" \
    --split test --output-dir "runs/instruct100-unscaled/eval/test/$method" || break
done
python run_llm.py summarize --runs-dir runs/instruct100-unscaled \
  --eval-dir runs/instruct100-unscaled/eval \
  --output-dir runs/instruct100-unscaled/summary-001
```

Omitting `--checkpoint` evaluates the initial Instruct model, whose historical label is `base`. Evaluate final checkpoints at the predefined budget without using test results to select checkpoints or hyperparameters. The default evaluation samples six responses per question at temperature 0.8 and top-p 0.95. All 1,319 test questions are retained. Validation is optional and disabled by default.

Inspect `summary.csv`, `test_comparison.png`, `training_curves.png`, and per-response records. The existing summarizer also emits Chinese-language text views. Missing results are pending, confirmed failures are failed, and absent scores are not replaced with zero. Data budgets are shared, but token counts, optimizer updates, and elapsed time can differ.

## Resume

```bash
python run_llm.py train --config configs/llm.json --method psr \
  --output-dir runs/instruct100-unscaled/psr --resume
python run_llm.py evaluate --config configs/llm.json --split test \
  --output-dir runs/instruct100-unscaled/eval/test/base --resume
```

Keep all original CLI overrides when resuming. Full training recovery restores the adapter, optimizer, scheduler, Python/NumPy/Torch RNG states, data cursor and permutation, and progress counters. Adapter-only loading is not full recovery. Records after the last committed checkpoint are archived and replayed. Evaluation resumes verified complete cached blocks; incomplete blocks are regenerated.

Do not change model, prompt, verifier, sampling, microbatches, source, or dependencies while reusing a run directory. Shared seeds alone do not establish cross-machine bitwise reproducibility.
