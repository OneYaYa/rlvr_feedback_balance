# Local results

This directory is reserved for synthetic finite-policy results (prefer results/finite/).
They are mathematical examples, not LLM training or GSM8K measurements.
Proposal LLM artifacts belong in runs/llm/ or another explicitly configured output root.

Use a new output directory for every run. Settings, tables, figures, and compressed
arrays are generated during execution. No precomputed run is needed. Large results,
response banks, and model checkpoints are excluded by the supplied local ignore rules.
