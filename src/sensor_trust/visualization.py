"""Publication-friendly figures for the study."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_class_distribution(target: pd.Series, output: str | Path) -> None:
    counts = target.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set(title="Occupancy-class distribution", xlabel="Occupancy count", ylabel="Observations")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_sensor_traces(frame: pd.DataFrame, timestamps: pd.Series, output: str | Path) -> None:
    selected = [column for column in ("S1_Temp", "S5_CO2", "S1_Light") if column in frame.columns]
    fig, axes = plt.subplots(len(selected), 1, figsize=(10, 2.6 * len(selected)), sharex=True)
    if len(selected) == 1:
        axes = [axes]
    timestamp_deltas = pd.Series(timestamps).diff().dt.total_seconds()
    for ax, column in zip(axes, selected, strict=True):
        values = frame[column].copy()
        # Insert a visual break after long gaps rather than implying continuous recording.
        values.loc[timestamp_deltas > 120.0] = float("nan")
        ax.plot(timestamps, values, linewidth=0.8)
        ax.set_ylabel(column)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Timestamp")
    fig.suptitle("Selected sensor measurements over time")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_degradation(results: pd.DataFrame, output: str | Path, scenario: str) -> None:
    subset = results.loc[results["scenario"] == scenario].copy()
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (model_name, intervention), model_rows in subset.groupby(["model", "intervention"]):
        summary = model_rows.groupby("severity")["macro_f1"].mean().sort_index()
        label = model_name.replace("_", " ")
        if scenario == "ramp_drift":
            label = f"{label} · {intervention}"
        ax.plot(summary.index, summary.values, marker="o", label=label)
    if scenario in {"ramp_drift", "validation_lighting_ramp_drift"}:
        x_label = "Ramp strength (training-set SD; downward for light channels)"
    else:
        x_label = "Missing-cell rate"
    ax.set(
        title=f"Macro-F1 under {scenario.replace('_', ' ')}",
        xlabel=x_label,
        ylabel="Macro-F1",
    )
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_confusion_matrices(
    y_true: pd.Series,
    predictions: dict[str, object],
    output: str | Path,
) -> None:
    """Plot comparable confusion matrices for clean final-test predictions."""
    model_items = list(predictions.items())
    if not model_items:
        return
    n_models = len(model_items)
    n_columns = 2
    n_rows = (n_models + n_columns - 1) // n_columns
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(11, 4.6 * n_rows))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for ax, (model_name, y_pred) in zip(axes, model_items, strict=False):
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["0", "1", "2", "3"],
        )
        display.plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(model_name.replace("_", " ").title())
        ax.set_xlabel("Predicted occupancy")
        ax.set_ylabel("Observed occupancy")
    for ax in axes[n_models:]:
        ax.remove()
    fig.suptitle("Confusion matrices on the later chronological holdout (exploratory)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_burst_dropout_comparison(results: pd.DataFrame, output: str | Path) -> None:
    """Compare clean-test macro-F1 with channel/node outage stress tests."""
    subset = results.loc[results["scenario"].isin(["clean_test", "burst_dropout"])].copy()
    if subset.empty:
        return
    summary = (
        subset.groupby(["model", "scenario", "intervention"], as_index=False)["macro_f1"]
        .mean()
    )
    model_names = summary["model"].unique().tolist()
    outage_names = summary.loc[summary["scenario"] == "burst_dropout", "intervention"].unique().tolist()
    categories = ["clean test", *outage_names]
    x = list(range(len(categories)))
    width = 0.8 / max(1, len(model_names))
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_index, model_name in enumerate(model_names):
        values = []
        for category in categories:
            if category == "clean test":
                rows = summary.loc[(summary["model"] == model_name) & (summary["scenario"] == "clean_test")]
            else:
                rows = summary.loc[
                    (summary["model"] == model_name)
                    & (summary["scenario"] == "burst_dropout")
                    & (summary["intervention"] == category)
                ]
            values.append(float(rows["macro_f1"].iloc[0]) if not rows.empty else float("nan"))
        offsets = [value + (model_index - (len(model_names) - 1) / 2) * width for value in x]
        ax.bar(offsets, values, width=width, label=model_name.replace("_", " "))
    ax.set_xticks(x, categories)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Occupancy-model performance under contiguous sensor outages")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
