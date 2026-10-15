# Learning from correct and incorrect responses

This project studies how the weighting of correct and incorrect responses affects
policy-gradient estimates and learning. The finite experiments separate expected
gradients, sampling variance, and learning trajectories under explicitly specified
response probabilities.

For raw feedback, we use `r - (1 - weight)` and average over all generated responses.
Weights 1, 0, and 0.5 give positive-only, negative-only, and equal-mixture updates.
With on-policy sampling and full-response scores, these estimates have the same mean.
Their covariance can differ. The finite examples use synthetic categorical policies.

## Setup

Use Python 3.11 or newer. Run commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Run the finite experiment

```bash
python run_finite.py --config configs/raw-finite.json --out results/raw-001
```

Edit the configuration to change probabilities, labels, mixture weights, group
sizes, learning rate, or seeds. Keep probabilities positive and summing to one.
Use small group sizes for exhaustive enumeration; the default maximum is eight.
The plotted success-probability sweep assumes labels `[1,0,0]` and three responses.

For an interactive notebook:

```bash
python -m pip install -r requirements-notebooks.txt
jupyter lab notebooks/01_raw_feedback.ipynb
```

For command-line execution without Jupyter:

```bash
python tools/run_notebook.py notebooks/01_raw_feedback.ipynb --output results/01_raw_feedback_executed.ipynb
```

The notebook's `run_name` selects its experiment output directory. Use a fresh name
for each run. The lightweight runner supports the supplied plain-Python cells and
captures text outputs; it does not implement IPython magics or rich-display capture.
Figures are saved separately as PNG files.

## Results

- `settings.json`: complete settings for the run.
- `moments.csv`: means, covariance traces, enumeration errors, and gradient checks.
- `summary.json`: numerical checks, optimal mixture weights, and environment versions.
- `arrays.npz`: exact means/covariances and every toy learning trajectory.
- `variance_and_learning.png`: variance and sampled-learning comparisons.

Outputs are created during execution. No reference output is required. Load arrays with
`numpy.load(path, allow_pickle=False)`. Learning bands are 10th–90th percentiles over
independent toy seeds within each arm; the same seed list is used across arms.

Core calculations are in `src/feedback_lab.py`; experiment orchestration and saving
are in `src/run_raw.py`. Tests include exhaustive group enumeration, finite differences,
baseline geometry, and examples of changed sampling or loss conventions.

Generated results, caches, and local model data are excluded by the supplied local
ignore rules. After cloning without that local file, recreate the rules in
`.git/info/exclude` before generating large outputs.
