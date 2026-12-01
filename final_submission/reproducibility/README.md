# Reproducibility notes

## Recorded experiment

The code snapshot matches the SHA-256 source hashes saved by all three training runs and all four evaluations. The original repository defaults remain preserved in `code/configs/llm.json`; the effective recorded settings are in **`code/configs/llm.actual.json`** and `../results/actual_training_config.json`.

Model: `Qwen/Qwen2.5-Math-1.5B-Instruct`, SHA `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`.
Dataset: `openai/gsm8k`, SHA `740312add88f781978c0658806c59bc2815b9866`.
Runtime versions are preserved in each identity and invocation file.

The following are documentation of the recorded settings; they were not run locally for the report. They require the original compatible GPU environment and prepared assets/data. Use new output directories for any repeat experiment; the original outputs must be preserved.

```bash
# In a prepared remote copy of the original experiment repository:
# Use a fresh name and the actual saved configuration, not the default 100-batch config.
for method in psr nsr mixed; do
  python run_llm.py train --config configs/llm.actual.json \
    --assets artifacts/instruct-assets --data artifacts/data \
    --method "$method" --output-dir "runs/repeat/$method" || break
done

python run_llm.py evaluate --config configs/llm.actual.json \
  --assets artifacts/instruct-assets --data artifacts/data \
  --split test --output-dir runs/repeat/eval_test/base

for method in psr nsr mixed; do
  python run_llm.py evaluate --config configs/llm.actual.json \
    --assets artifacts/instruct-assets --data artifacts/data \
    --checkpoint "runs/repeat/$method/final" \
    --split test --output-dir "runs/repeat/eval_test/$method" || break
done
```

Do not infer cross-machine bitwise reproducibility from a common seed or matching source hashes. The report does not claim independent model reload/continuation or covariance validation.

## Rebuild the report assets from the original full experiment directory

```bash
python /path/to/final_submission/analysis/build_report_assets.py \
  --repo /path/to/rlvr-p5-feedback-balance
python /path/to/final_submission/analysis/build_main_figures.py \
  --repo /path/to/rlvr-p5-feedback-balance
python /path/to/final_submission/analysis/validate_submission.py
```

Only Python, NumPy and Matplotlib are needed for saved-data post-processing. The script does not import project modules or load model weights. It reads `runs/instruct/{psr,nsr,mixed}`, `runs/instruct/eval_test/{base,psr,nsr,mixed}`, and `artifacts/data` from `--repo`. A full rebuild needs the original raw response/rollout JSON/JSONL banks, which remain in the original repository rather than the compact report bundle. The first script writes audit/statistical outputs and supporting figures; the second builds the two report figures, computes the ordered six-answer token-budget diagnostic, and updates only the marked core-table region within `main.tex`. All writes stay inside the final submission folder; it does not change experimental records. The original large weights and checkpoints are excluded from this report bundle.

Bootstrap: 10,000 paired question resamples, NumPy default RNG seed 42; each full six-answer bank stays together; shared resample indices across comparisons. Percentile 95% intervals are pointwise and unadjusted. Conditional on this model/bank, not across training seeds.

For plot generation, analysis/library versions are recorded in the submission validation report; they are distinct from the remote experiment versions stored in the evidence.

## Compact report revision

The upload project now contains exactly `main.tex`, `figures/fig1_training.pdf`, and `figures/fig2_evaluation.pdf`. The original seven diagnostic plots are retained under `analysis/supporting_figures/`. Figure previews are outside the upload under `preview/`. The reference report informed structure and multi-panel presentation only; its finite-policy experiments, multiple seeds/models, validation curves, and numerical outcomes are not used.

The new token-budget diagnostic consumes saved answers in sample-index order, counts completion tokens (including EOS when present), and allows at most six attempts. An attempt that does not fit consumes the remainder and is unsuccessful; no prefix is re-verified. Monotonicity, an independent cumulative-token formula, and equality of budget 6144 to pass@6 are checked. No new model generations were produced.
