#!/usr/bin/env python3
"""Aggregate completed runs and create per-model and comparison plots."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_ENCODERS = {
    "deeplabv3plus_fusion": "efficientnet-b3",
    "unetplusplus_fusion": "resnet50",
    "deeplabv3plus_sequential": "efficientnet-b3",
    "unetplusplus_sequential": "resnet50",
}
CLASSIFICATION_METRICS = ("AUROC", "F1", "Sensitivity", "Accuracy")
SEGMENTATION_METRICS = (
    "Dice", "IoU", "Absolute Relative Area Error", "HD95"
)


def flatten_summary(summary, path):
    row = {
        "Model": summary["model"],
        "Encoder": summary.get("encoder", "not_recorded"),
        "Pipeline": summary.get("pipeline", "joint_feature_fusion"),
        "Fold": summary["fold_id"],
        "Target Scanner": summary["target_scanner"],
        "Mask Level": summary["mask_level"],
        "Seed": summary["seed"],
        "Best Epoch": summary["best_epoch"],
        "Elapsed Minutes": summary["elapsed_minutes"],
    }
    row.update({
        f"Classification {name}": value
        for name, value in summary.get("test_classification", {}).items()
    })
    row.update({
        f"Segmentation {name}": value
        for name, value in summary.get("test_segmentation", {}).items()
    })
    if "Classification Sensitivity" not in row:
        predictions_path = path.parent / "test_patient_predictions.csv"
        if predictions_path.exists():
            predictions = pd.read_csv(predictions_path)
            malignant = predictions[predictions["label"] == 1]
            if not malignant.empty:
                row["Classification Sensitivity"] = float(
                    malignant["prediction"].mean()
                )
    return row


def load_results(results_dir, models):
    rows = []
    for path in sorted(Path(results_dir).rglob("summary.json")):
        summary = json.loads(path.read_text())
        model = summary.get("model")
        if model in models and summary.get("encoder") == MODEL_ENCODERS[model]:
            rows.append(flatten_summary(summary, path))
    if not rows:
        raise FileNotFoundError(f"No requested summary.json files under {results_dir}")
    return pd.DataFrame(rows).sort_values(
        ["Model", "Seed", "Fold", "Mask Level"]
    )


def completion_table(results):
    completion = (
        results.groupby(["Model", "Seed"]).size()
        .reset_index(name="Completed Runs")
    )
    completion["Expected Runs"] = 24
    completion["Complete"] = completion["Completed Runs"] == 24
    return completion


def metric_summary(results):
    metric_columns = [
        column for column in results.select_dtypes(include="number").columns
        if column not in {"Mask Level", "Seed"}
    ]
    grouped = results.groupby(["Model", "Mask Level"])[metric_columns]
    means = grouped.mean().add_suffix(" Mean")
    standard_deviations = grouped.std().add_suffix(" SD")
    counts = grouped.size().rename("Runs")
    return pd.concat((means, standard_deviations, counts), axis=1).reset_index()


def plot_metric_grid(results, metric_group, save_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.flatten()
    for axis, name in zip(axes, metric_group):
        column = f"{title.split()[0]} {name}"
        if column not in results or results[column].dropna().empty:
            axis.set_title(f"{name} (no completed data)")
            axis.set_axis_off()
            continue
        available = results.dropna(subset=[column])
        sns.lineplot(
            data=available, x="Mask Level", y=column, hue="Model",
            estimator="mean", errorbar="sd", marker="o", ax=axis,
        )
        axis.set_title(name)
        axis.set_xlabel("Patients with lesion masks (%)")
        axis.set_ylabel(column)
        if axis.get_legend() is not None:
            axis.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="lower center", ncol=2, title="Model")
    figure.suptitle(title, fontsize=18)
    figure.tight_layout(rect=[0, 0.08, 1, 0.96])
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_seed_grid(results, save_path):
    """Show AUROC trajectories for every model and seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, sharey=True)
    for axis, (model, group) in zip(axes.flatten(), results.groupby("Model")):
        sns.lineplot(
            data=group, x="Mask Level", y="Classification AUROC",
            hue="Seed", estimator="mean", errorbar=None, marker="o", ax=axis,
            palette="tab10",
        )
        axis.set_title(model)
        axis.set_xlabel("Patients with lesion masks (%)")
        axis.set_ylabel("Patient AUROC")
    figure.suptitle("Classification AUROC by model and seed", fontsize=18)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "summary")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_ENCODERS))
    return parser.parse_args()


def main():
    args = parse_args()
    models = args.models or list(MODEL_ENCODERS)
    results = load_results(args.results_dir, models)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "all_models_results.csv", index=False)
    completion_table(results).to_csv(
        args.output_dir / "completion.csv", index=False
    )
    metric_summary(results).to_csv(
        args.output_dir / "model_comparison.csv", index=False
    )

    for model, model_results in results.groupby("Model"):
        model_dir = args.output_dir / model
        model_dir.mkdir(parents=True, exist_ok=True)
        model_results.to_csv(model_dir / "all_results.csv", index=False)
        metric_summary(model_results).to_csv(
            model_dir / "macro_summary.csv", index=False
        )

    plot_metric_grid(
        results, CLASSIFICATION_METRICS,
        args.output_dir / "classification_by_model.png",
        "Classification metrics by model",
    )
    plot_metric_grid(
        results, SEGMENTATION_METRICS,
        args.output_dir / "segmentation_by_model.png",
        "Segmentation metrics by model",
    )
    plot_seed_grid(results, args.output_dir / "classification_auroc_by_seed.png")
    print(completion_table(results).to_string(index=False))
    print(f"Tables and plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
