# RLVR Project 5 — Final Submission

English final report reorganized around the supplied report's concise experimental narrative, with five main sections, one core result table, and two multi-panel figures. Author: **Yue Pan**. Prepared **October 30, 2026** from the completed artifacts in `runs/instruct`.

## Upload to Overleaf

1. Create **New Project → Upload Project** and upload **`overleaf_upload.zip`**.
2. Set the main file to **`main.tex`** and the compiler to **pdfLaTeX**.
3. Recompile; download the report PDF. References are embedded directly in `main.tex`; no BibTeX file or bibliography build is required.

The ZIP contains only `main.tex` and `figures/`; do not upload the entire evidence bundle to Overleaf. The local machine has no TeX compiler: paths, braces/environments, labels, references and citations were statically checked, but the full report has not been locally compiled. No external fonts, shell escape, Python integration, or model files are needed on Overleaf.

## Files

- `overleaf/`: one self-contained `main.tex` with all text, the core result table, and references embedded, plus **two vector PDF figures**. No separate TeX sections, table files, or bibliography files.
- `preview/`: PNG previews of the two report figures.
- `analysis/supporting_figures/`: the seven detailed diagnostic plots retained outside the upload project.
- `overleaf_upload.zip`: ready-to-upload Overleaf project.
- `results/`: final evaluation and training CSVs; actual run configuration; all per-question scores; paired intervals; coverage transitions; selected full response banks.
- `evidence/`: copies of saved metric/identity/per-question/status files, training logs, data manifest, and model revision metadata. Original full generation banks and large model/checkpoint files remain in the project directory.
- `analysis/build_main_figures.py`: creates the two report figures, replays token budgets from the saved banks, and refreshes the single embedded result table.
- `analysis/compact_figure_audit.json`: token-budget monotonicity, independent replay/prefix-sum checks, and agreement with pass@6.
- `analysis/build_report_assets.py`: standalone saved-data auditing, statistics and supporting-plot script. It does not import or execute the training/evaluation project, load models, or rerun the verifier.
- `analysis/artifact_audit.json`: audit outcomes, source SHA-256 digests, interval definition, and measured timing scope.
- `analysis/validate_submission.py`: static report and numeric-output validation; no LaTeX compilation or model execution.
- `analysis/submission_validation.json`: static validation results.
- `reproducibility/code/`: snapshot of experiment source and tests, with original defaults and `configs/llm.actual.json` matching the recorded run.
- `reproducibility/README.md`: actual execution settings and how to rebuild the report assets from the original saved data.
- `SHA256SUMS.txt`: checksums for the files in this folder, excluding itself.

## Main result

| Model | pass@1 | pass@2 | pass@4 | pass@6 |
|---|---:|---:|---:|---:|
| Initial Instruct | 74.97% | 84.08% | 89.85% | 91.81% |
| PSR | 75.87% | 84.28% | 89.49% | 91.66% |
| NSR | 76.12% | 84.48% | 89.64% | 91.81% |
| Mixed | 76.17% | 84.67% | 90.06% | 92.12% |

All three methods improve sampled pass@1 in this fixed run. Mixed has the highest point estimates, but the method-to-method paired intervals include zero. There is no established best method across training seeds. Exact pointwise intervals and additional diagnostics are in the report and CSVs.

## Report figures

1. `figures/fig1_training.pdf`: three panels for training reward, parsing failures, and LoRA gradient norm.
2. `figures/fig2_evaluation.pdf`: three panels for test pass@k, paired pass@1 improvement intervals, and generated-token-budget success.

Token-budget success is post-hoc analysis of the existing six answers per question. At most six attempts are available; responses must fit fully, and prompts are excluded. It is not a new model run or an unlimited-attempt result. The full definition and data are in the report and `results/token_budget_success.csv`.

## Actual configuration and scope

The completed runs used **125 batches × 8 questions × 6 responses = 6,000 responses per arm**, covering **1,000** distinct training IDs. The saved configuration overrides the current repository defaults of 100 batches and six questions. The held-out 500-question validation split was unused. Test uses all **1,319 questions × 6 responses × 4 models = 31,656 responses**.

`A_i = r_i - mean_group(r)`. PSR uses `max(A_i, 0)`, NSR uses `min(A_i, 0)`, and Mixed uses `0.5 * A_i`. **Rescale is exactly 1.0**. This is weighting after group centering; it differs from the sample report's raw-feedback family.

Only recorded results are analyzed. No new training, inference, evaluation, local project tests, model/data download, or remote job was run for this report. Post-processing and figure generation use the saved JSON/JSONL data. The combined recorded training and evaluation-generation workload is **25.58 h**, not a sub-24-hour result.
