# Remote experiment runbook

Run from inside the uploaded `ssh_run/` directory on Linux with Python 3.11 and one visible BF16-capable NVIDIA GPU. Select the GPU with `CUDA_VISIBLE_DEVICES` and use a driver compatible with the CUDA 12.8 PyTorch wheel.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-llm.txt
source scripts/remote_env.sh
```

The first stage downloads the Qwen snapshot to the Hugging Face cache and prepares GSM8K. The model manifest goes in `artifacts/qwen25-05b-instruct`. The verified dataset is shared at `artifacts/data` with 6,973 training rows, 500 validation rows and the full 1,319-row test split. An existing GSM8K manifest with the matching split seed can be reused. Only the preparation step needs access to Hugging Face.

To check the GPU, model, verifier and TRL before the full run, you can run the optional check below. It uses temporary adapters and saves complete example generations to `runs/qwen25-05b-check/real_responses.jsonl`.

```bash
python run_llm.py prepare-data &&
python run_llm.py check --output-dir runs/qwen25-05b-check
```

## Reproduce the 1,000-question experiment

```bash
bash scripts/run_stage.sh train --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh evaluate --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q &&
bash scripts/run_stage.sh ablation --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q
```

- `train` prepares assets, then runs `psr`, `mix75`, `mixed`, `mix25` and `nsr` in order from fresh adapters. The recorded configuration generates up to 36 responses per training rollout and 72 per evaluation block. Training computes loss in microbatches of six.
- `evaluate` scores the initial Instruct model and all five final adapters on the same test prompts using the lenient verifier. Inspect `summary/summary.csv`, `summary/test_comparison.png` and `summary/training_curves.png` under the run directory.
- `ablation` runs `fixed_baseline` and `alternate_seed` at positive weight 0.5. The first replaces the per-question mean reward with a constant 0.5 for advantage computation. The second changes the training seed while keeping the data split fixed. Both use lenient training reward and the main evaluation settings. See `ablation/summary.csv` for their differences from `mixed` and their optimizer-step counts.

Each stage is also a standalone command, for example `bash scripts/run_stage.sh evaluate`. The equivalent CLI is `python run_llm.py stage evaluate`. Both take `--run-dir`, `--config`, `--assets` and `--data`. Use the same paths in all three stages. The defaults are `runs/qwen25-05b-lenient`, `configs/llm.json`, `artifacts/qwen25-05b-instruct` and `artifacts/data`.

## Resume after interruption

Reactivate the environment, source `scripts/remote_env.sh` and rerun the interrupted stage with `--resume`. The following commands use the recorded configuration.

```bash
bash scripts/run_stage.sh train --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q --resume
bash scripts/run_stage.sh evaluate --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q --resume
bash scripts/run_stage.sh ablation --config configs/llm-1000.json --run-dir runs/qwen25-05b-1000q --resume
```

The resume flag reuses completed jobs with matching identities, resumes partial jobs and starts jobs that have yet to run. Training restores the last committed adapter, optimizer, scheduler, RNG and data cursor. Uncommitted rollouts are archived and replayed. A training job interrupted before its first checkpoint restarts from its initial seed. Evaluation reuses complete cached response blocks.

Use a new run directory when you change the model, verifier, prompt, sampling, budget, code or dependencies during a run. Keep all configuration and path options identical for a resume.
