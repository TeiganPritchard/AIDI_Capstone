# Compact injury-model experiment results

Each target screened 84 configurations: 14 fixed feature sets × 3 models × 2 parameter settings.
Feature sets contain 1, 2, 3, 4, 5, 6, 10, or 24 inputs. All six core inputs were tested individually;
larger subsets follow earlier training-CV importance. This is a bounded search, not proof of a global minimum.

Selection: maximum combined score on five-fold session CV; compact choice uses the fewest features
within 0.005 of that maximum, breaking ties by score. Macro F1 is reported alongside the combined score.
The combined score equally weights macro ROC AUC and normalized calibrated Brier score.

Raw data uses the existing stratified 70/30 session split (seed 42). Imputation and calibration are fitted
inside training folds. The binary target merges Healthy and Low Risk. Targets and evaluation stages
are compared separately. Three-fold CV screens; five-fold CV confirms size and model-family finalists
and compares calibration fractions. Athlete-disjoint CV and the session holdout audit the selected models.
The holdout has been used in previous experiments and is not a fresh external test.

## Saved run counts

| Target | Stage | Runs |
|---|---|---:|
| binary | binary_compact_v1_athlete_cv5 | 2 |
| binary | binary_compact_v1_cv3 | 84 |
| binary | binary_compact_v1_cv5 | 12 |
| binary | binary_compact_v1_test | 2 |
| three-class | study_compact_v1_athlete_cv5 | 2 |
| three-class | study_compact_v1_cv3 | 84 |
| three-class | study_compact_v1_cv5 | 12 |
| three-class | study_compact_v1_test | 2 |

## three-class target

Best confirmed model at each feature count:

| Features | Run | Model | Combined | Macro F1 | Brier | Gap to best |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 381 | XGBClassifier | 0.71940 | 0.45740 | 0.48048 | 0.01817 |
| 2 | 379 | CatBoostClassifier | 0.73177 | 0.47572 | 0.46783 | 0.00581 |
| 3 | 378 | CatBoostClassifier | 0.73404 | 0.47535 | 0.46532 | 0.00354 |
| 4 | 377 | XGBClassifier | 0.73345 | 0.47678 | 0.46403 | 0.00412 |
| 5 | 376 | XGBClassifier | 0.73465 | 0.47845 | 0.46271 | 0.00293 |
| 6 | 375 | XGBClassifier | 0.73607 | 0.48834 | 0.46059 | 0.00150 |
| 10 | 367 | XGBClassifier | 0.73757 | 0.49048 | 0.45910 | 0.00000 |
| 24 | 374 | XGBClassifier | 0.73587 | 0.48136 | 0.46048 | 0.00171 |

### best score

`study/xgboost/physiology_workload/compact_v1_depth2/cal10%`

Inputs: recovery_score, sleep_quality, fatigue_index, training_load, stress_level, hydration_level, heart_rate, body_temperature, training_intensity, training_duration.

| Stage | Run | Combined | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| study_compact_v1_cv3 | 340 | 0.73800 | 0.48871 | 0.45883 |
| study_compact_v1_cv5 | 367 | 0.73757 | 0.49048 | 0.45910 |
| study_compact_v1_athlete_cv5 | 384 | 0.73835 | 0.48084 | 0.45941 |
| study_compact_v1_test | 385 | 0.73763 | 0.48263 | 0.45869 |

Parameter overrides (full estimator parameters are saved in SQLite and CSV):

```json
{
  "max_depth": 2,
  "n_estimators": 300,
  "learning_rate": 0.05
}
```

### fewest within tolerance

`study/catboost/compact_top3/compact_v1_depth3/cal10%`

Inputs: recovery_score, stress_level, fatigue_index.

| Stage | Run | Combined | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| study_compact_v1_cv3 | 281 | 0.73425 | 0.47586 | 0.46524 |
| study_compact_v1_cv5 | 378 | 0.73404 | 0.47535 | 0.46532 |
| study_compact_v1_athlete_cv5 | 386 | 0.73379 | 0.47515 | 0.46571 |
| study_compact_v1_test | 387 | 0.73364 | 0.47795 | 0.46567 |

Parameter overrides (full estimator parameters are saved in SQLite and CSV):

```json
{
  "iterations": 300,
  "depth": 3,
  "learning_rate": 0.05,
  "auto_class_weights": null
}
```

## binary target

Best confirmed model at each feature count:

| Features | Run | Model | Combined | Macro F1 | Brier | Gap to best |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 364 | XGBClassifier | 0.86988 | 0.68564 | 0.10125 | 0.03683 |
| 2 | 363 | XGBClassifier | 0.88983 | 0.71204 | 0.09321 | 0.01688 |
| 3 | 362 | XGBClassifier | 0.89375 | 0.71629 | 0.09187 | 0.01296 |
| 4 | 360 | XGBClassifier | 0.89733 | 0.71932 | 0.09023 | 0.00938 |
| 5 | 357 | XGBClassifier | 0.90020 | 0.72045 | 0.08905 | 0.00651 |
| 6 | 355 | XGBClassifier | 0.90331 | 0.72438 | 0.08770 | 0.00341 |
| 10 | 352 | XGBClassifier | 0.90671 | 0.72764 | 0.08645 | 0.00000 |
| 24 | 354 | XGBClassifier | 0.90630 | 0.73044 | 0.08667 | 0.00041 |

### best score

`study/xgboost/physiology_workload/compact_v1_depth2/cal10%`

Inputs: recovery_score, sleep_quality, fatigue_index, training_load, stress_level, hydration_level, heart_rate, body_temperature, training_intensity, training_duration.

| Stage | Run | Combined | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| binary_compact_v1_cv3 | 329 | 0.90556 | 0.73463 | 0.08711 |
| binary_compact_v1_cv5 | 352 | 0.90671 | 0.72764 | 0.08645 |
| binary_compact_v1_athlete_cv5 | 369 | 0.90669 | 0.73589 | 0.08642 |
| binary_compact_v1_test | 370 | 0.90879 | 0.74263 | 0.08543 |

Parameter overrides (full estimator parameters are saved in SQLite and CSV):

```json
{
  "max_depth": 2,
  "n_estimators": 300,
  "learning_rate": 0.05
}
```

### fewest within tolerance

`study/xgboost/core6/compact_v1_depth2/cal10%`

Inputs: recovery_score, sleep_quality, fatigue_index, training_load, stress_level, hydration_level.

| Stage | Run | Combined | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| binary_compact_v1_cv3 | 317 | 0.90307 | 0.73263 | 0.08796 |
| binary_compact_v1_cv5 | 355 | 0.90331 | 0.72438 | 0.08770 |
| binary_compact_v1_athlete_cv5 | 372 | 0.90435 | 0.73611 | 0.08717 |
| binary_compact_v1_test | 373 | 0.90614 | 0.72852 | 0.08676 |

Parameter overrides (full estimator parameters are saved in SQLite and CSV):

```json
{
  "max_depth": 2,
  "n_estimators": 300,
  "learning_rate": 0.05
}
```

## Interpretation limits

The 0.005 tolerance is a practical selection rule, not a statistical equivalence test.
Choosing among many candidates introduces selection optimism. Fold variability is recorded in
the CSV as descriptive standard deviation; it is not a confidence interval. A new cohort or
nested validation is needed for an unbiased final estimate. The outer athlete folds contain
disjoint athletes, while calibration uses a session split within each outer training fold.

Reproduce/resume from Project with `uv run python feature_study.py --compact` and
`uv run python feature_study.py --compact --binary`. Regenerate this report with
`uv run python compact_report.py`. Exact run details: `uv run python experiments.py --run RUN_ID`.
