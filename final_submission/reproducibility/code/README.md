# RLVR experiment source snapshot

This directory preserves the experiment source and tests used by the completed report. Source code remains unchanged; Chinese documentation has been removed or replaced with English documentation for publication.

See the [final submission](../../README.md) for report files and results, [reproducibility notes](../README.md) for recorded settings, and [remote runbook](REMOTE_RUNBOOK.md) for environment setup and command templates.

## Configuration

- `configs/llm.json`: repository defaults, with 100 batches and six questions per rollout.
- `configs/llm.actual.json`: recorded settings, with 125 batches and eight questions per rollout.
- Both use six responses per question and `Qwen/Qwen2.5-Math-1.5B-Instruct`.

For group-centered advantage `A = reward - mean_group(reward)`, PSR uses `max(A, 0)`, NSR uses `min(A, 0)`, and Mixed uses `0.5 * A`. Rescale is 1.0.

Use fresh output directories when repeating the experiment. Commands in the runbook use repository defaults; supply `--config configs/llm.actual.json` to use the recorded settings. Model assets, raw response banks, and checkpoints are not part of this compact snapshot. The original finite-policy laboratory uses `requirements.txt` and `run_finite.py`; LLM dependencies are in `requirements-llm.txt`.
