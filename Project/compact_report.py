"""Export the completed compact searches from the local experiment tracker."""

import json
from contextlib import closing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments import PROJECT, connect


def main():
    output = PROJECT / "experiments"
    with closing(connect()) as connection:
        rows = connection.execute(
            "SELECT * FROM runs WHERE evaluated_on LIKE '%compact_v1%' ORDER BY id"
        ).fetchall()
    records = []
    for row in rows:
        metrics = json.loads(row["metrics"])
        data = metrics["data"]
        records.append({
            "id": row["id"], "target": "binary" if len(data["target_classes"]) == 2 else "three-class",
            "stage": row["evaluated_on"], "model": row["model"], "name": row["name"],
            "feature_count": data["feature_count"], "features": ", ".join(data["features"]),
            "combined": metrics["combined_score"],
            "macro_f1": metrics["threshold_metrics"]["Macro average"]["F1"],
            "roc_auc": metrics["probability_metrics"]["Macro average"]["ROC AUC"],
            "brier": metrics["calibrated_brier"], "accuracy": metrics["accuracy"],
            "fold_combined_sd": pd.Series([m["combined_score"] for m in metrics["fold_metrics"]]).std(),
            "params": row["params"], "calibration_fraction": data["calibration_fraction"],
        })
    frame = pd.DataFrame(records)
    frame.to_csv(output / "compact_results.csv", index=False)
    lines = [
        "# Compact injury-model experiment results", "",
        "Each target screened 84 configurations: 14 fixed feature sets × 3 models × 2 parameter settings.",
        "Feature sets contain 1, 2, 3, 4, 5, 6, 10, or 24 inputs. All six core inputs were tested individually;",
        "larger subsets follow earlier training-CV importance. This is a bounded search, not proof of a global minimum.", "",
        "Selection: maximum combined score on five-fold session CV; compact choice uses the fewest features",
        "within 0.005 of that maximum, breaking ties by score. Macro F1 is reported alongside the combined score.",
        "The combined score equally weights macro ROC AUC and normalized calibrated Brier score.", "",
        "Raw data uses the existing stratified 70/30 session split (seed 42). Imputation and calibration are fitted",
        "inside training folds. The binary target merges Healthy and Low Risk. Targets and evaluation stages",
        "are compared separately. Three-fold CV screens; five-fold CV confirms size and model-family finalists",
        "and compares calibration fractions. Athlete-disjoint CV and the session holdout audit the selected models.",
        "The holdout has been used in previous experiments and is not a fresh external test.", "",
        "## Saved run counts", "", "| Target | Stage | Runs |", "|---|---|---:|",
    ]
    for (target, stage), group in frame.groupby(["target", "stage"]):
        lines.append(f"| {target} | {stage} | {len(group)} |")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, prefix, target in zip(axes, ["study", "binary"], ["three-class", "binary"], strict=True):
        summary = json.loads((output / f"{prefix}_compact_v1_summary.json").read_text())
        confirmed = frame[frame.stage == f"{prefix}_compact_v1_cv5"].sort_values("combined", ascending=False)
        frontier = confirmed.drop_duplicates("feature_count").sort_values("feature_count")
        lines += ["", f"## {target} target", "", "Best confirmed model at each feature count:", "",
                  "| Features | Run | Model | Combined | Macro F1 | Brier | Gap to best |",
                  "|---:|---:|---|---:|---:|---:|---:|"]
        for row in frontier.itertuples():
            lines.append(f"| {row.feature_count} | {row.id} | {row.model} | {row.combined:.5f} | "
                         f"{row.macro_f1:.5f} | {row.brier:.5f} | {confirmed.combined.max()-row.combined:.5f} |")
        for label, selection in summary["selections"].items():
            lines += ["", f"### {label.replace('_', ' ')}", "", f"`{selection['name']}`", "",
                      f"Inputs: {', '.join(selection['features'])}.", "",
                      "| Stage | Run | Combined | Macro F1 | Brier |", "|---|---:|---:|---:|---:|"]
            for stage, metrics in selection["runs"].items():
                lines.append(f"| {stage} | {metrics['id']} | {metrics['combined_score']:.5f} | "
                             f"{metrics['macro_f1']:.5f} | {metrics['brier']:.5f} |")
            lines += ["", "Parameter overrides (full estimator parameters are saved in SQLite and CSV):", "",
                      "```json", json.dumps(selection["params"], indent=2), "```"]
        for model, group in confirmed.groupby("model"):
            ax.scatter(group.feature_count, group.combined, label=model, alpha=0.8, s=45)
        ax.plot(frontier.feature_count, frontier.combined, color="gray", alpha=0.5)
        ax.axhline(confirmed.combined.max()-summary["tolerance"], color="gray", ls="--", label="Compact tolerance")
        ax.set(title=f"{target}: five-fold session CV", xlabel="Number of inputs", ylabel="Combined score")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 10, 24])
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "compact_tradeoff.png", dpi=170)
    lines += ["", "## Interpretation limits", "",
              "The 0.005 tolerance is a practical selection rule, not a statistical equivalence test.",
              "Choosing among many candidates introduces selection optimism. Fold variability is recorded in",
              "the CSV as descriptive standard deviation; it is not a confidence interval. A new cohort or",
              "nested validation is needed for an unbiased final estimate. The outer athlete folds contain",
              "disjoint athletes, while calibration uses a session split within each outer training fold.", "",
              "Reproduce/resume from Project with `uv run python feature_study.py --compact` and",
              "`uv run python feature_study.py --compact --binary`. Regenerate this report with",
              "`uv run python compact_report.py`. Exact run details: `uv run python experiments.py --run RUN_ID`.", ""]
    (output / "compact_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(frame.groupby(["target", "stage"]).size().to_string())
    print(f"Exported {len(frame)} runs to {output}")


if __name__ == "__main__":
    main()
