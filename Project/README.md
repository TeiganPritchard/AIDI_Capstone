# Aura project

## Launch the website and local LLM

From this `Project/` folder on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File ..\start_demo.ps1
```

This starts **both** Aura's web server and the local Ollama LLM. First launch
downloads the runtime, dependencies, and `qwen2.5:1.5b`; allow several minutes
with internet access. Later launches work offline.

1. Wait for `Demo ready: http://127.0.0.1:8765/demo` in the terminal.
2. Open [Aura](http://127.0.0.1:8765/demo) if the browser does not open automatically.
3. Load either example or enter your scores and select **Check my session**.
   The assistant's explanation and next steps appear automatically afterward.
4. Keep the terminal open while using the website. Ctrl+C stops the web server.

If `uv` is already installed, the equivalent command from `Project/` is:

```powershell
uv run --locked python demo.py
```

See the [root README](../README.md#launch-the-website-and-local-llm-windows) for
first-time setup, separate LLM/website startup commands, troubleshooting, and
instructions for another computer.

## Open the notebooks

From `Project/`:

```powershell
uv run jupyter lab
```

## Experiment tracking

From `Project`, run:

```powershell
uv run python experiment_view.py                      # Open http://127.0.0.1:8765
uv run python experiments.py                          # Run unrecorded five-fold CV experiments
uv run python experiments.py --only xgboost --notes "Baseline"
uv run python experiments.py --final catboost         # Evaluate one model on the test split
uv run python experiments.py --show                   # Latest run per experiment and split
uv run python experiments.py --history                # All saved runs
uv run python experiments.py --best                   # Best historical run per split by combined score
uv run python experiments.py --run 1                  # Full metrics and settings for run 1
```

The local dashboard reads the SQLite tracker directly. Search or sort the run history,
open a run by ID, and choose a baseline to compare recorded feature and settings changes.
Use **Refresh runs** after finishing another experiment.
The **Feature analysis** section recalculates the feature-set leaderboard and
selects an importance ranking from the saved runs for each target.

Open **Predict** in the dashboard to fit a local model from a saved study run.
Choose a binary or three-class run, load it, and enter one session's feature values.
The page shows calibrated probabilities and the class selected by the fitted
decision thresholds. Blank fields use training medians. The predictor uses the
recorded feature list and settings with the current raw data and keeps fitted
models in memory while the server runs.
New runs include each model's built-in feature importance, averaged across folds for CV.
To add importance for a saved study test configuration, use
`uv run python feature_study.py --retest RUN_ID` (add `--binary` for binary runs).
This records a new run.

Each completed model notebook evaluation also saves a test run. Runs are stored locally in
`experiments/results.sqlite3`, with the model settings, calibration and thresholds, per-class
metrics, confusion matrix, and Git commit. Repeated runs get new IDs. Use `--rerun` after changing
the prepared data or evaluation code. To add a named model variant, add an entry to
`EXPERIMENTS` in `experiments.py`.

The CV runner reads the prepared training CSVs. The current data preparation computes
imputation medians before splitting the raw data, so those medians include test rows.

### Multiclass feature and split study

Run `uv run python feature_study.py` to compare seven feature sets across all three
models. The study uses raw data and fits its median imputer inside each model fit.
It screens candidates with three-fold CV, compares finalists and calibration sizes
(10%, 20%, 30%, and 40% of the development split) with five-fold CV, and evaluates
the selected candidate on the existing 30% holdout.
`experiments.py --best` shows the leading run for each study stage, and
`experiments.py --run ID` shows the exact feature names and settings.
Pass `--binary` to study two classes. The binary target merges Healthy and Low Risk
into Low Risk and maps Injured to High Risk. Binary runs have separate leaderboard rows.
Pass `--athlete-check RUN_ID` to re-evaluate a five-fold finalist on validation folds
that hold out entire athletes. Add `--binary` when the run ID is from a binary study.

Run `uv run python feature_study.py --sweep` for 50 three-class XGBoost variations or
add `--binary` for 50 binary variations. Each sweep compares 10 feature sets and
five settings on the same three CV folds within its target. It resumes by skipping
saved configurations and leaves the holdout out of the sweep.

### Compact feature search

Run `uv run python feature_study.py --compact` and repeat with `--binary` for
separate three-class and binary searches. Each target screens 84 configurations:
14 fixed feature sets (1–24 inputs), three model families, and two parameter
variants per family. Feature subsets follow importance from earlier training CV;
they are not an exhaustive search over every possible subset.

Three-fold CV screens candidates. Five-fold CV confirms the best candidate at
each feature count and the best of each model family, then checks 20% and 30%
calibration splits for the leading configuration (screening uses 10%). Select
the highest combined score and the fewest features within 0.005 of that score;
ties prefer the higher score. Both selected configurations receive five-fold
athlete-disjoint checks and evaluation on the existing session holdout. Selection
uses session CV only; the athlete check and holdout are diagnostic. The existing
holdout has already been evaluated in prior experiments, so it is not a fresh
external test set.

Runs use separate `study_compact_v1_*` / `binary_compact_v1_*` stages and resume
automatically. Exact parameters, feature names, calibration, per-fold metrics,
and aggregated metrics are recorded in SQLite. Selected run IDs are also written
to `experiments/{study,binary}_compact_v1_summary.json`. Use a new version name
if changing this search's configurations or selection rules.
