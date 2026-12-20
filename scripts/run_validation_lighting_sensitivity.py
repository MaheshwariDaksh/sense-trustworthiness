"""Run the class-3-targeted lighting-drift sensitivity experiment only.

Example:
    python scripts/run_validation_lighting_sensitivity.py \
        --data data/raw/Occupancy_Estimation.csv \
        --output-dir results-lighting-sensitivity

The perturbation window is anchored to class-3 labels in validation. This is an
outcome-conditioned sensitivity diagnostic, not a prospective fault-rate estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensor_trust.data import load_dataset
from sensor_trust.experiment import (
    DEFAULT_SEEDS,
    _make_validation_lighting_drift_scenarios,
)
from sensor_trust.faults import inject_cell_missingness
from sensor_trust.metrics import evaluate_classifier
from sensor_trust.modeling import make_missingness_aware_logistic, make_models
from sensor_trust.splitting import chronological_split_by_recording_blocks
from sensor_trust.visualization import plot_degradation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_models(train_X: pd.DataFrame, train_y: pd.Series) -> dict[str, Any]:
    """Fit the same three study models, avoiding parallel RF oversubscription."""
    models = make_models(random_state=42)
    models.pop("majority")
    models["random_forest"].named_steps["classifier"].set_params(n_jobs=1)
    for model in models.values():
        model.fit(train_X, train_y)

    augmented_train = inject_cell_missingness(train_X, rate=0.10, seed=10_042)
    robust_model = make_missingness_aware_logistic(random_state=42)
    augmented_X = pd.concat([train_X, augmented_train], ignore_index=True)
    augmented_y = pd.concat(
        [train_y.reset_index(drop=True), train_y.reset_index(drop=True)],
        ignore_index=True,
    )
    robust_model.fit(augmented_X, augmented_y)
    models["logistic_missingness_augmented"] = robust_model
    return models


def _prediction_from_probabilities(model: Any, probabilities: np.ndarray) -> np.ndarray:
    classes = np.asarray(model.classes_, dtype=int)
    return classes[np.argmax(probabilities, axis=1)]


def _plot_class3_recall_by_intervention(
    summary: pd.DataFrame,
    clean_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    interventions = [
        "S1_Light", "S2_Light", "S3_Light", "all_three_light_channels"
    ]
    clean_recall = clean_metrics.set_index("model")["per_class_recall"].map(
        lambda value: json.loads(value).get("3", np.nan)
        if isinstance(value, str) else np.nan
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, intervention in zip(axes.flat, interventions, strict=True):
        subset = summary.loc[summary["intervention"] == intervention]
        for model_name in clean_metrics["model"].tolist():
            model_rows = subset.loc[subset["model"] == model_name].sort_values("severity")
            x_values = [0.0, *model_rows["severity"].astype(float).tolist()]
            y_values = [float(clean_recall[model_name]), *model_rows["class_3_recall_mean"].astype(float).tolist()]
            ax.plot(x_values, y_values, marker="o", label=model_name.replace("_", " "))
        ax.set_title(intervention.replace("_", " "))
        ax.set_xticks([0.0, 0.5, 1.0, 2.0], ["Clean", "0.5 SD", "1 SD", "2 SD"])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    axes[1, 0].set_xlabel("Downward light-ramp severity")
    axes[1, 1].set_xlabel("Downward light-ramp severity")
    axes[0, 0].set_ylabel("Class-3 recall")
    axes[1, 0].set_ylabel("Class-3 recall")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Class-3 recall under downward lighting shifts on validation")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run(data_path: Path, output_dir: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(data_path)
    split = chronological_split_by_recording_blocks(
        bundle.features,
        bundle.target,
        bundle.timestamps,
        train_session_ids=(1, 2, 3, 4, 5),
        validation_session_ids=(6,),
        diagnostic_session_ids=(7,),
        test_session_ids=(8,),
        gap_threshold_seconds=120.0,
    )
    models = _fit_models(split.train_X, split.train_y)

    clean_probability: dict[str, np.ndarray] = {}
    clean_prediction: dict[str, np.ndarray] = {}
    clean_rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        probability = np.asarray(model.predict_proba(split.validation_X), dtype=float)
        prediction = _prediction_from_probabilities(model, probability)
        # Verify the probability-derived labels match sklearn's predict semantics.
        if not np.array_equal(prediction, np.asarray(model.predict(split.validation_X), dtype=int)):
            raise RuntimeError(f"Probability argmax disagrees with predict() for {model_name}")
        clean_probability[model_name] = probability
        clean_prediction[model_name] = prediction
        metrics = evaluate_classifier(model, split.validation_X, split.validation_y, predictions=prediction)
        clean_rows.append({
            "model": model_name,
            **{
                key: value for key, value in metrics.items()
                if key not in {"per_class_recall", "per_class_support", "evaluated_classes", "unevaluated_classes"}
            },
            "class_3_recall": metrics["per_class_recall"].get("3", np.nan),
            "class_3_support": metrics["per_class_support"].get("3", 0),
            "per_class_recall": json.dumps(metrics["per_class_recall"], sort_keys=True),
            "per_class_support": json.dumps(metrics["per_class_support"], sort_keys=True),
            "evaluated_classes": json.dumps(metrics["evaluated_classes"]),
            "unevaluated_classes": json.dumps(metrics["unevaluated_classes"]),
        })
    pd.DataFrame(clean_rows).to_csv(output_dir / "clean_validation_metrics.csv", index=False)

    scenarios = _make_validation_lighting_drift_scenarios(
        split.validation_X, split.validation_y, split.train_X, seeds
    )
    class3_mask = np.asarray(split.validation_y, dtype=int) == 3
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for model_name, model in models.items():
            probability = np.asarray(model.predict_proba(scenario.features), dtype=float)
            prediction = _prediction_from_probabilities(model, probability)
            metrics = evaluate_classifier(
                model,
                scenario.features,
                split.validation_y,
                predictions=prediction,
            )
            per_row_tv = 0.5 * np.abs(
                probability - clean_probability[model_name]
            ).sum(axis=1)
            class3_flips = prediction[class3_mask] != clean_prediction[model_name][class3_mask]
            class3_prob_tv = float(np.mean(per_row_tv[class3_mask]))
            row = {
                "model": model_name,
                "scenario": scenario.scenario,
                "severity": scenario.severity,
                "seed": scenario.seed,
                "intervention": scenario.intervention,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "count_mae": metrics["count_mae"],
                "class_3_support": metrics["per_class_support"].get("3", 0),
                "class_3_recall": metrics["per_class_recall"].get("3", np.nan),
                "prediction_flip_count": int(np.count_nonzero(prediction != clean_prediction[model_name])),
                "prediction_flip_rate": float(np.mean(prediction != clean_prediction[model_name])),
                "mean_probability_total_variation": float(np.mean(per_row_tv)),
                "class_3_prediction_flip_count": int(class3_flips.sum()),
                "class_3_prediction_flip_rate": float(np.mean(class3_flips)),
                "class_3_mean_probability_total_variation": class3_prob_tv,
                **scenario.metadata,
            }
            rows.append(row)

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(output_dir / "validation_lighting_drift_metrics.csv", index=False)
    summary = (
        metrics_frame.groupby(["model", "severity", "intervention"], as_index=False)
        .agg(
            replicate_count=("macro_f1", "size"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", lambda values: float(values.std(ddof=0))),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            class_3_recall_mean=("class_3_recall", "mean"),
            class_3_recall_std=("class_3_recall", lambda values: float(values.std(ddof=0))),
            class_3_prediction_flip_rate_mean=("class_3_prediction_flip_rate", "mean"),
            class_3_mean_probability_total_variation_mean=("class_3_mean_probability_total_variation", "mean"),
            prediction_flip_rate_mean=("prediction_flip_rate", "mean"),
            mean_probability_total_variation_mean=("mean_probability_total_variation", "mean"),
            max_abs_feature_shift_training_sd_max=("max_abs_feature_shift_training_sd", "max"),
            perturbed_class3_rows_mean=("perturbed_class3_rows", "mean"),
            perturbed_rows_mean=("perturbed_rows", "mean"),
        )
    )
    summary.to_csv(output_dir / "validation_lighting_drift_summary.csv", index=False)

    plot_degradation(
        metrics_frame,
        figures / "validation_lighting_drift_macro_f1.png",
        "validation_lighting_ramp_drift",
    )

    clean_metrics_frame = pd.DataFrame(clean_rows)
    _plot_class3_recall_by_intervention(
        summary,
        clean_metrics_frame,
        figures / "class3_recall_by_lighting_intervention.png",
    )
    class3_plot = summary.pivot_table(
        index=["severity", "intervention"],
        columns="model",
        values="class_3_recall_mean",
    )
    class3_plot.to_csv(output_dir / "class3_recall_plot_data.csv")
    # A compact, transparent source table is more useful than a crowded plot;
    # the plot is added by the report build from this data.

    manifest = {
        "study": "Class-3-targeted downward lighting-drift sensitivity diagnostic",
        "dataset": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(data_path),
        "split": {
            "method": "gap-defined recording blocks at 120 seconds",
            "training_blocks": [1, 2, 3, 4, 5],
            "validation_block": 6,
            "validation_rows": int(len(split.validation_X)),
            "validation_class_counts": {
                str(int(k)): int(v)
                for k, v in split.validation_y.value_counts().sort_index().items()
            },
            "first_class3_row_position": int(np.flatnonzero(class3_mask)[0]),
            "last_class3_row_position": int(np.flatnonzero(class3_mask)[-1]),
        },
        "models": list(models),
        "model_fitting": {
            "random_state": 42,
            "random_forest_estimators": 300,
            "random_forest_n_jobs": 1,
            "missingness_augmentation_rate": 0.10,
            "missingness_augmentation_seed": 10_042,
            "probability_argmax_verified_against_predict": True,
        },
        "interventions": {
            "channels": ["S1_Light", "S2_Light", "S3_Light"],
            "variants": ["S1_Light", "S2_Light", "S3_Light", "all_three_light_channels"],
            "direction": "downward; clipped at zero",
            "strengths_training_sd": [0.5, 1.0, 2.0],
            "seeds": list(seeds),
            "onset": "randomized within 3% of validation rows before first class-3 row",
            "ramp_end": "last class-3 validation row; full offset held constant afterward",
            "outcome_conditioned": True,
        },
        "interpretation_limit": (
            "This label-conditioned validation sensitivity diagnostic asks how the fitted models respond "
            "when downward light shifts overlap the class-3 interval. It is not a prospective, label-blind "
            "drift alarm evaluation, not a real sensor-fault reproduction, and not an estimate of natural "
            "fault rates. Three seeds vary onset positions; they do not retrain the models."
        ),
        "outputs": [
            "clean_validation_metrics.csv",
            "validation_lighting_drift_metrics.csv",
            "validation_lighting_drift_summary.csv",
            "class3_recall_plot_data.csv",
            "figures/class3_recall_by_lighting_intervention.png",
        ],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "scenario_count": len(scenarios),
        "metric_rows": len(metrics_frame),
        "summary_rows": len(summary),
        "outputs": [path.name for path in sorted(output_dir.iterdir()) if path.is_file()],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to the UCI occupancy CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results-lighting-sensitivity"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()
    result = run(args.data, args.output_dir, tuple(args.seeds))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
