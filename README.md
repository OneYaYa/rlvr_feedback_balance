# RLVR Feedback Balance

Compare positive, negative, and mixed group-centered feedback for LoRA fine-tuning of `Qwen/Qwen2.5-Math-1.5B-Instruct` on GSM8K.

This repository includes experiment code, tests, a finite-policy laboratory, and a completed English report with saved results in [final_submission](final_submission/README.md). See [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md) for setup and commands, and the [reproducibility notes](final_submission/reproducibility/README.md) for the recorded experiment settings.

## Feedback methods

Each question receives six sampled responses. Reward is 1 when the final numeric answer parses successfully and equals the reference answer, and 0 otherwise. Generated code is never executed.

```text
A_i = r_i - mean_group(r)
PSR:   B_i = max(A_i, 0)
NSR:   B_i = min(A_i, 0)
Mixed: B_i = 0.5 * A_i
```

Training uses B directly, with `advantage_rescale=1.0`; there is no magnitude matching, standard-deviation normalization, or second centering step. All-correct and all-wrong groups have zero advantage. Entirely zero-signal batches consume their data budget and retain generation records, but skip optimizer and scheduler updates.

These method names describe weighting after group centering. They differ from raw-feedback PSR/NSR and from the magnitude-matched variant in the [original proposal](RLVR_Project_Proposal.pdf).

## Model and verifier

The frozen BF16 Instruct model uses its chat template, a fixed system instruction, and question-only user messages. Reference answers never enter the model input. LoRA updates q/k/v/o projections with rank 8, alpha 16, and dropout 0. Each method starts independently from the same initial model, seed, and adapter initialization.

`numeric_final_marker_v3` in `src/eval_metrics.py` selects the last explicit boxed or `####` final-answer marker, including standalone literal `boxed{number}`. Supported decimal numbers are normalized with Decimal and compared exactly. Restricted same-line unit suffixes are accepted; malformed final markers, unsupported expressions, and nonterminal continuations are rejected. The verifier does not infer answers from arbitrary prose or fall back to an earlier marker when the last marker is invalid. Parsing success is separate from numerical correctness.

The loss calls pinned TRL 0.19.1 GRPO code with `dr_grpo`, `scale_rewards=False`, beta 0, epsilon 0.2, and one iteration. Microbatch losses are weighted by their share of the actual rollout response count, with normalization by actual responses times maximum completion length.

## Default and recorded settings

| Setting | Repository default | Completed experiment |
|---|---:|---:|
| Maximum rollout batches per method | 100 | 125 |
| Questions per rollout | 6 | 8 |
| Responses per question | 6 | 6 |
| Responses per method | 3,600 | 6,000 |

Other defaults are in [configs/llm.json](configs/llm.json): train/validation/test sizes 6,973/500/1,319; seed 42; generation microbatch 18; loss microbatch 6; prompt/completion limits 1,024 tokens; learning rate 1e-5; checkpoint interval five batches. Validation is disabled by default. The effective recorded configuration is in [llm.actual.json](final_submission/reproducibility/code/configs/llm.actual.json).

All four recorded models were evaluated on 1,319 test questions with six responses per question. `base` denotes the initial Instruct baseline. Sampled pass@1/2/4/6 uses the combinatorial estimator; pass@1 is not greedy accuracy. Paired bootstrap intervals resample questions and do not establish stability across training seeds.

| Model | pass@1 | pass@2 | pass@4 | pass@6 |
|---|---:|---:|---:|---:|
| Initial Instruct | 74.97% | 84.08% | 89.85% | 91.81% |
| PSR | 75.87% | 84.28% | 89.49% | 91.66% |
| NSR | 76.12% | 84.48% | 89.64% | 91.81% |
| Mixed | 76.17% | 84.67% | 90.06% | 92.12% |

All methods improved sampled pass@1 in this run. Method-to-method intervals include zero; these results do not establish a best method across seeds. The recorded training and evaluation-generation workload totals 25.58 hours.

## Repository contents

- `llm/`, `run_llm.py`: data preparation, checks, training, evaluation, checkpoint recovery, and summaries.
- `src/`, `run_finite.py`, `notebooks/`: numerical verifier and the original synthetic finite-policy laboratory.
- `configs/`, `scripts/`, `tools/`, `tests/`: configuration, environment helpers, diagnostics, and tests.
- `final_submission/`: English report sources, upload-ready Overleaf ZIP, figures, result tables, evidence, analysis scripts, and a source snapshot.
- `RLVR_Project_Proposal.pdf`, `midterm_report_sample.pdf`: project proposal and reference report.

For the finite-policy laboratory, install `requirements.txt` and run `python run_finite.py --config configs/raw-finite.json --out results/finite/example`. Its synthetic outcomes are separate from LLM measurements.

Large local assets, raw run directories, checkpoints, and caches follow `.gitignore`. The compact report bundle contains saved results and evidence; rebuilding every figure requires the original full response banks described in the reproducibility notes.
