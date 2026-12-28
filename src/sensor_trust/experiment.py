"""Run baseline and simulated sensor-fault robustness experiments."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sensor_trust.data import DatasetBundle, audit_dataset, load_dataset
from sensor_trust.diagnostics import (
    compare_class_conditional_features,
    summarize_class_predictions,
    summarize_feature_distributions,
)
from sensor_trust.faults import inject_burst_dropout, inject_cell_missingness, inject_ramp_drift
from sensor_trust.metrics import evaluate_classifier
from sensor_trust.modeling import make_missingness_aware_logistic, make_models
from sensor_trust.splitting import chronological_split_by_recording_blocks
from sensor_trust.visualization import (
    plot_burst_dropout_comparison,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_degradation,
    plot_sensor_traces,
)

DEFAULT_SEEDS = (17, 31, 47)
DROPOUT_RATES = (0.05, 0.10, 0.20)
DRIFT_STRENGTHS = (0.5, 1.0, 2.0)
LIGHTING_DRIFT_CHANNELS = ("S1_Light", "S2_Light", "S3_Light")


@dataclass(frozen=True)
class StressScenario:
    """One deterministic sensor-fault intervention and its measured realization."""

    scenario: str
    severity: float
    seed: int
    intervention: str
    features: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


def _summarize_perturbation(
    original: pd.DataFrame,
    corrupted: pd.DataFrame,
    train_X: pd.DataFrame,
    *,
    drift_start_position: int | None = None,
) -> dict[str, Any]:
    """Measure which values changed, rather than trusting requested settings."""
    original_numeric = original.astype(float)
    corrupted_numeric = corrupted.astype(float)
    added_missing = original_numeric.notna() & corrupted_numeric.isna()
    paired_values = original_numeric.notna() & corrupted_numeric.notna()
    absolute_delta = (corrupted_numeric - original_numeric).abs().where(paired_values)
    changed_values = absolute_delta.gt(1e-12)
    changed_mask = added_missing | changed_values
    affected_columns = [
        str(column) for column in original.columns if bool(changed_mask[column].any())
    ]
    # Use NumPy boolean indexing instead of DataFrame.stack(). In pandas 3,
    # the new stack implementation retains NA entries, so np.mean/np.max on
    # the stacked values can become NaN even when real perturbations exist.
    delta_values = absolute_delta.to_numpy(dtype=float, copy=False)
    changed_values_array = changed_values.to_numpy(dtype=bool, copy=False)
    changed_deltas = delta_values[changed_values_array]

    train_scales = train_X.std(ddof=0).replace(0, np.nan)
    normalized_maxima: list[float] = []
    for column_position, column in enumerate(original.columns):
        scale = train_scales.get(column, np.nan)
        column_changed = changed_values_array[:, column_position]
        if pd.notna(scale) and scale > 0 and column_changed.any():
            normalized_maxima.append(
                float(delta_values[column_changed, column_position].max() / scale)
            )

    return {
        "perturbed_features": ",".join(affected_columns),
        "perturbed_rows": int(changed_mask.any(axis=1).sum()),
        "perturbed_cells": int(changed_mask.to_numpy().sum()),
        "new_missing_cells": int(added_missing.to_numpy().sum()),
        "mean_abs_feature_shift_native": (
            float(np.mean(changed_deltas)) if changed_deltas.size else np.nan
        ),
        "max_abs_feature_shift_native": (
            float(np.max(changed_deltas)) if changed_deltas.size else np.nan
        ),
        "max_abs_feature_shift_training_sd": (
            float(max(normalized_maxima)) if normalized_maxima else np.nan
        ),
        "drift_start_position": drift_start_position,
    }


def _metric_row(
    model_name: str,
    scenario: str,
    severity: float,
    seed: int | None,
    intervention: str,
    metrics: dict[str, Any],
    *,
    prediction_flip_count: int | None = None,
    prediction_flip_rate: float | None = None,
    mean_probability_total_variation: float | None = None,
    perturbation_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = perturbation_metadata or {}
    return {
        "model": model_name,
        "scenario": scenario,
        "severity": float(severity),
        "seed": seed,
        "intervention": intervention,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "count_mae": metrics["count_mae"],
        "per_class_recall": json.dumps(metrics["per_class_recall"], sort_keys=True),
        "per_class_support": json.dumps(metrics["per_class_support"], sort_keys=True),
        "evaluated_classes": json.dumps(metrics["evaluated_classes"]),
        "unevaluated_classes": json.dumps(metrics["unevaluated_classes"]),
        "unsupported_prediction_rate": metrics["unsupported_prediction_rate"],
        "class_3_support": metrics["per_class_support"].get("3", 0),
        "class_3_recall": metrics["per_class_recall"].get("3", np.nan),
        "prediction_flip_count": prediction_flip_count,
        "prediction_flip_rate": prediction_flip_rate,
        "mean_probability_total_variation": mean_probability_total_variation,
        "class_3_prediction_flip_count": metadata.get("class_3_prediction_flip_count"),
        "class_3_prediction_flip_rate": metadata.get("class_3_prediction_flip_rate"),
        "class_3_mean_probability_total_variation": metadata.get("class_3_mean_probability_total_variation"),
        "perturbed_features": metadata.get("perturbed_features", ""),
        "perturbed_rows": metadata.get("perturbed_rows", 0),
        "perturbed_cells": metadata.get("perturbed_cells", 0),
        "new_missing_cells": metadata.get("new_missing_cells", 0),
        "mean_abs_feature_shift_native": metadata.get("mean_abs_feature_shift_native"),
        "max_abs_feature_shift_native": metadata.get("max_abs_feature_shift_native"),
        "max_abs_feature_shift_training_sd": metadata.get("max_abs_feature_shift_training_sd"),
        "drift_start_position": metadata.get("drift_start_position"),
        "drift_ramp_end_position": metadata.get("drift_ramp_end_position"),
        "drift_direction": metadata.get("drift_direction", ""),
        "perturbation_partition": metadata.get("perturbation_partition", ""),
        "requested_strength_training_sd": metadata.get("requested_strength_training_sd"),
        "affected_channel_count": metadata.get("affected_channel_count"),
        "outcome_conditioned_on_class3": metadata.get("outcome_conditioned_on_class3"),
        "class3_rows": metadata.get("class3_rows"),
        "perturbed_class3_rows": metadata.get("perturbed_class3_rows"),
        "perturbed_class3_cells": metadata.get("perturbed_class3_cells"),
    }


def _fit_models(train_X: pd.DataFrame, train_y: pd.Series, seed: int) -> dict[str, Any]:
    fitted: dict[str, Any] = {}
    for name, model in make_models(random_state=seed).items():
        model.fit(train_X, train_y)
        fitted[name] = model

    # Train-time missingness augmentation lets the model learn missingness flags.
    augmented_train = inject_cell_missingness(train_X, rate=0.10, seed=seed + 10_000)
    robust_model = make_missingness_aware_logistic(random_state=seed)
    robust_X = pd.concat([train_X, augmented_train], ignore_index=True)
    robust_y = pd.concat([train_y.reset_index(drop=True), train_y.reset_index(drop=True)], ignore_index=True)
    robust_model.fit(robust_X, robust_y)
    fitted["logistic_missingness_augmented"] = robust_model
    return fitted


def _evaluate_all(
    fitted_models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    scenario: str,
    severity: float,
    seed: int | None,
    intervention: str,
    *,
    reference_predictions: dict[str, np.ndarray] | None = None,
    reference_probabilities: dict[str, np.ndarray] | None = None,
    perturbation_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for model_name, model in fitted_models.items():
        predictions = np.asarray(model.predict(X)).astype(int)
        metrics = evaluate_classifier(model, X, y, predictions=predictions)
        flip_count: int | None = None
        flip_rate: float | None = None
        probability_tv: float | None = None
        class3_flip_count: int | None = None
        class3_flip_rate: float | None = None
        class3_probability_tv: float | None = None
        class3_mask = np.asarray(y, dtype=int) == 3
        if reference_predictions is not None and model_name in reference_predictions:
            reference = np.asarray(reference_predictions[model_name]).astype(int)
            if reference.shape != predictions.shape:
                raise ValueError("Reference predictions must match the evaluated partition length")
            flip_count = int(np.count_nonzero(predictions != reference))
            flip_rate = float(flip_count / len(predictions)) if len(predictions) else 0.0
            class3_support = int(class3_mask.sum())
            if class3_support:
                class3_flip_count = int(np.count_nonzero((predictions != reference) & class3_mask))
                class3_flip_rate = float(class3_flip_count / class3_support)
        if reference_probabilities is not None and model_name in reference_probabilities:
            current_probabilities = np.asarray(model.predict_proba(X), dtype=float)
            reference_probability = np.asarray(reference_probabilities[model_name], dtype=float)
            if current_probabilities.shape != reference_probability.shape:
                raise ValueError("Reference probabilities must match the evaluated model output shape")
            # Total variation is one half of the L1 distance between probability vectors.
            per_row_tv = 0.5 * np.abs(
                current_probabilities - reference_probability
            ).sum(axis=1)
            probability_tv = float(np.mean(per_row_tv))
            if class3_mask.any():
                class3_probability_tv = float(np.mean(per_row_tv[class3_mask]))
        rows.append(_metric_row(
            model_name,
            scenario,
            severity,
            seed,
            intervention,
            metrics,
            prediction_flip_count=flip_count,
            prediction_flip_rate=flip_rate,
            mean_probability_total_variation=probability_tv,
            perturbation_metadata={
                **(perturbation_metadata or {}),
                "class_3_prediction_flip_count": class3_flip_count,
                "class_3_prediction_flip_rate": class3_flip_rate,
                "class_3_mean_probability_total_variation": class3_probability_tv,
            },
        ))
    return rows


def _make_stress_scenarios(
    test_X: pd.DataFrame,
    train_X: pd.DataFrame,
    seeds: tuple[int, ...],
) -> list[StressScenario]:
    scenarios: list[StressScenario] = []

    for rate in DROPOUT_RATES:
        for seed in seeds:
            corrupted = inject_cell_missingness(test_X, rate=rate, seed=seed)
            scenarios.append(StressScenario(
                "cell_missingness", rate, seed, "all_sensor_channels", corrupted,
                _summarize_perturbation(test_X, corrupted, train_X),
            ))

    burst_length = max(1, int(round(len(test_X) * 0.10)))
    node_channels = {
        "node_S1": ["S1_Temp", "S1_Light", "S1_Sound"],
        "node_S5": ["S5_CO2"],
    }
    max_burst_start = max(0, len(test_X) - burst_length)
    for node_index, (node_name, columns) in enumerate(node_channels.items()):
        for seed in seeds:
            rng = np.random.default_rng(seed + 1_000 * (node_index + 1))
            burst_start = int(rng.integers(0, max_burst_start + 1))
            corrupted = test_X.copy(deep=True)
            for column in columns:
                corrupted = inject_burst_dropout(
                    corrupted,
                    column=column,
                    start=burst_start,
                    length=burst_length,
                )
            scenarios.append(StressScenario(
                "burst_dropout", burst_length / len(test_X), seed, node_name, corrupted,
                _summarize_perturbation(test_X, corrupted, train_X),
            ))

    for column in ("S1_Temp", "S5_CO2"):
        train_scale = float(train_X[column].std(ddof=0))
        if not np.isfinite(train_scale) or train_scale <= 0:
            continue
        for strength in DRIFT_STRENGTHS:
            for seed in seeds:
                rng = np.random.default_rng(seed + (10_000 if column == "S5_CO2" else 0))
                low = max(0, int(len(test_X) * 0.20))
                high = max(low + 1, int(len(test_X) * 0.50))
                drift_start = int(rng.integers(low, min(high, len(test_X))))
                corrupted = inject_ramp_drift(
                    test_X,
                    column=column,
                    start=drift_start,
                    max_shift=train_scale * strength,
                )
                scenarios.append(StressScenario(
                    "ramp_drift", strength, seed, column, corrupted,
                    _summarize_perturbation(
                        test_X, corrupted, train_X, drift_start_position=drift_start
                    ),
                ))

    return scenarios


def _make_validation_lighting_drift_scenarios(
    validation_X: pd.DataFrame,
    validation_y: pd.Series,
    train_X: pd.DataFrame,
    seeds: tuple[int, ...],
) -> list[StressScenario]:
    """Create class-3-targeted downward light ramps on validation only.

    This is an outcome-conditioned sensitivity diagnostic: the onset window is
    anchored just before the first class-3 validation observation, and the ramp
    reaches its target by the last class-3 observation. The offset then persists.
    It is not a prospective estimate of naturally occurring sensor drift.
    """
    missing = [column for column in LIGHTING_DRIFT_CHANNELS if column not in validation_X]
    missing += [column for column in LIGHTING_DRIFT_CHANNELS if column not in train_X]
    if missing:
        raise KeyError(f"Lighting drift requires these channels in both partitions: {sorted(set(missing))}")
    if len(validation_X) != len(validation_y):
        raise ValueError("validation_X and validation_y must have equal lengths")

    class3_positions = np.flatnonzero(np.asarray(validation_y, dtype=int) == 3)
    if class3_positions.size < 2:
        raise ValueError("At least two class-3 validation observations are required for a ramp diagnostic")
    first_class3 = int(class3_positions.min())
    last_class3 = int(class3_positions.max())

    interventions = [
        (column, (column,)) for column in LIGHTING_DRIFT_CHANNELS
    ]
    interventions.append(("all_three_light_channels", LIGHTING_DRIFT_CHANNELS))

    scenarios: list[StressScenario] = []
    lookback = max(1, int(round(len(validation_X) * 0.03)))
    onset_low = max(0, first_class3 - lookback)
    for intervention_index, (intervention, columns) in enumerate(interventions):
        scales = {
            column: float(train_X[column].std(ddof=0))
            for column in columns
        }
        if any(not np.isfinite(scale) or scale <= 0 for scale in scales.values()):
            raise ValueError(f"Lighting channels must have positive finite training SD: {scales}")

        for strength in DRIFT_STRENGTHS:
            for seed in seeds:
                rng = np.random.default_rng(seed + 100_000 * intervention_index)
                drift_start = int(rng.integers(onset_low, first_class3))
                corrupted = validation_X.copy(deep=True)
                for column in columns:
                    corrupted = inject_ramp_drift(
                        corrupted,
                        column=column,
                        start=drift_start,
                        max_shift=-scales[column] * strength,
                        lower_bound=0.0,
                        ramp_end=last_class3,
                    )

                metadata = _summarize_perturbation(
                    validation_X,
                    corrupted,
                    train_X,
                    drift_start_position=drift_start,
                )
                class3_mask = np.asarray(validation_y, dtype=int) == 3
                class3_delta = (
                    corrupted.loc[class3_mask, list(columns)].to_numpy(dtype=float)
                    - validation_X.loc[class3_mask, list(columns)].to_numpy(dtype=float)
                )
                metadata.update({
                    "drift_ramp_end_position": last_class3,
                    "drift_direction": "downward_clipped_at_zero",
                    "requested_strength_training_sd": float(strength),
                    "affected_channel_count": len(columns),
                    "perturbation_partition": "validation",
                    "outcome_conditioned_on_class3": True,
                    "class3_rows": int(class3_mask.sum()),
                    "perturbed_class3_rows": int(np.any(np.abs(class3_delta) > 1e-12, axis=1).sum()),
                    "perturbed_class3_cells": int(np.count_nonzero(np.abs(class3_delta) > 1e-12)),
                })
                scenarios.append(StressScenario(
                    "validation_lighting_ramp_drift",
                    strength,
                    seed,
                    intervention,
                    corrupted,
                    metadata,
                ))
    return scenarios


def run_study(
    dataset_path: str | Path,
    output_dir: str | Path = "results",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Run the robustness study and write reproducible result files and figures."""
    output = Path(output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    bundle: DatasetBundle = load_dataset(dataset_path)
    audit = audit_dataset(bundle)
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    plot_class_distribution(bundle.target, figures / "class_distribution.png")
    plot_sensor_traces(bundle.features, bundle.timestamps, figures / "sensor_traces.png")

    # Split using the observed 120-second gap-defined blocks in the official CSV.
    # The block IDs are analytical segments, not ground-truth session labels.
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

    partition_series = (
        ("train", split.train_y),
        ("validation", split.validation_y),
        ("diagnostic", split.diagnostic_y),
        ("test", split.test_y),
    )
    partition_class_counts = {
        partition_name: {
            str(int(label)): int(count)
            for label, count in series.value_counts().sort_index().items()
        }
        for partition_name, series in partition_series
    }

    def summarize_partition_times(time_values: pd.Series) -> dict[str, Any]:
        return {
            "dates": sorted(time_values.dt.strftime("%Y-%m-%d").unique().tolist()),
            "start": time_values.min().isoformat(),
            "end": time_values.max().isoformat(),
            "rows": len(time_values),
        }

    split_summary = {
        "train_rows": len(split.train_X),
        "validation_rows": len(split.validation_X),
        "diagnostic_rows": len(split.diagnostic_X),
        "test_rows": len(split.test_X),
        "unused_rows": len(bundle.features)
        - len(split.train_X)
        - len(split.validation_X)
        - len(split.diagnostic_X)
        - len(split.test_X),
        "split_method": "gap_defined_recording_blocks",
        "gap_threshold_seconds": 120.0,
        "train_session_ids": list(split.train_session_ids),
        "validation_session_ids": list(split.validation_session_ids),
        "diagnostic_session_ids": list(split.diagnostic_session_ids),
        "test_session_ids": list(split.test_session_ids),
        "train_dates": summarize_partition_times(split.train_time)["dates"],
        "validation_dates": summarize_partition_times(split.validation_time)["dates"],
        "diagnostic_dates": summarize_partition_times(split.diagnostic_time)["dates"],
        "test_dates": summarize_partition_times(split.test_time)["dates"],
        "train_start": split.train_time.min().isoformat(),
        "train_end": split.train_time.max().isoformat(),
        "validation_start": split.validation_time.min().isoformat(),
        "validation_end": split.validation_time.max().isoformat(),
        "diagnostic_start": split.diagnostic_time.min().isoformat(),
        "diagnostic_end": split.diagnostic_time.max().isoformat(),
        "test_start": split.test_time.min().isoformat(),
        "test_end": split.test_time.max().isoformat(),
        "class_counts": partition_class_counts,
        "evaluation_note": (
            "Train blocks contain classes 0-3. Validation and primary test blocks contain "
            "classes 0, 2 and 3 only; class 1 is not represented and cannot be evaluated "
            "for future-block generalisation. The separate diagnostic block contains "
            "class 0 only and is used only to inspect false occupancy alarms."
        ),
    }

    fitted_models = _fit_models(split.train_X, split.train_y, seed=42)

    model_partitions = {
        "validation": (split.validation_X, split.validation_y),
        "diagnostic": (split.diagnostic_X, split.diagnostic_y),
        "test": (split.test_X, split.test_y),
    }
    feature_partitions = {
        "train": (split.train_X, split.train_y),
        "validation": (split.validation_X, split.validation_y),
        "diagnostic": (split.diagnostic_X, split.diagnostic_y),
        "test": (split.test_X, split.test_y),
    }
    block_ids = (
        bundle.timestamps.diff().dt.total_seconds().gt(120.0).fillna(False).cumsum() + 1
    ).astype(int)
    for block_id in sorted(block_ids.unique()):
        positions = np.flatnonzero(block_ids.to_numpy() == block_id)
        feature_partitions[f"block_{int(block_id)}"] = (
            bundle.features.iloc[positions].copy(),
            bundle.target.iloc[positions].copy(),
        )

    feature_distribution = summarize_feature_distributions(feature_partitions)
    feature_distribution.to_csv(output / "feature_distribution_by_partition.csv", index=False)
    feature_shift = compare_class_conditional_features({
        "train": feature_partitions["train"],
        "validation": feature_partitions["validation"],
        "test": feature_partitions["test"],
    })
    feature_shift.to_csv(output / "class_conditional_feature_shift.csv", index=False)
    prediction_diagnostics = summarize_class_predictions(
        {name: {partition: model for partition in model_partitions}
         for name, model in fitted_models.items()},
        model_partitions,
    )
    prediction_diagnostics.to_csv(output / "prediction_diagnostics.csv", index=False)

    all_rows: list[dict[str, Any]] = []

    # Validation metrics support model comparison; test-block analyses are exploratory after this run.
    validation_rows = _evaluate_all(
        fitted_models,
        split.validation_X,
        split.validation_y,
        scenario="clean_validation",
        severity=0.0,
        seed=None,
        intervention="none",
    )
    for row in validation_rows:
        row["realized_missing_cell_rate"] = 0.0
    all_rows.extend(validation_rows)

    clean_validation_predictions = {
        model_name: model.predict(split.validation_X)
        for model_name, model in fitted_models.items()
    }
    clean_validation_probabilities = {
        model_name: model.predict_proba(split.validation_X)
        for model_name, model in fitted_models.items()
    }
    validation_lighting_scenarios = _make_validation_lighting_drift_scenarios(
        split.validation_X, split.validation_y, split.train_X, seeds
    )
    for stress in validation_lighting_scenarios:
        scenario_rows = _evaluate_all(
            fitted_models,
            stress.features,
            split.validation_y,
            scenario=stress.scenario,
            severity=stress.severity,
            seed=stress.seed,
            intervention=stress.intervention,
            reference_predictions=clean_validation_predictions,
            reference_probabilities=clean_validation_probabilities,
            perturbation_metadata=stress.metadata,
        )
        for row in scenario_rows:
            row["realized_missing_cell_rate"] = 0.0
        all_rows.extend(scenario_rows)

    # Session/block 7 is a separate all-zero diagnostic, not part of the
    # multi-class final-test metric or the simulated-fault experiment.
    diagnostic_rows = _evaluate_all(
        fitted_models,
        split.diagnostic_X,
        split.diagnostic_y,
        scenario="empty_room_diagnostic",
        severity=0.0,
        seed=None,
        intervention="none",
    )
    for row in diagnostic_rows:
        row["realized_missing_cell_rate"] = 0.0
    all_rows.extend(diagnostic_rows)

    clean_test_predictions = {
        model_name: model.predict(split.test_X)
        for model_name, model in fitted_models.items()
    }
    clean_test_probabilities = {
        model_name: model.predict_proba(split.test_X)
        for model_name, model in fitted_models.items()
    }
    clean_test_rows = _evaluate_all(
        fitted_models,
        split.test_X,
        split.test_y,
        scenario="clean_test",
        severity=0.0,
        seed=None,
        intervention="none",
        reference_predictions=clean_test_predictions,
        reference_probabilities=clean_test_probabilities,
    )
    all_rows.extend(clean_test_rows)
    for row in clean_test_rows:
        row["realized_missing_cell_rate"] = 0.0

    plot_confusion_matrices(
        split.test_y,
        clean_test_predictions,
        figures / "clean_test_confusion_matrices.png",
    )

    stress_scenarios = _make_stress_scenarios(split.test_X, split.train_X, seeds)
    for stress in stress_scenarios:
        scenario_rows = _evaluate_all(
            fitted_models,
            stress.features,
            split.test_y,
            scenario=stress.scenario,
            severity=stress.severity,
            seed=stress.seed,
            intervention=stress.intervention,
            reference_predictions=clean_test_predictions,
            reference_probabilities=clean_test_probabilities,
            perturbation_metadata=stress.metadata,
        )
        realized_missing_rate = float(stress.features.isna().to_numpy().mean())
        for row in scenario_rows:
            row["realized_missing_cell_rate"] = realized_missing_rate
        all_rows.extend(scenario_rows)

    results = pd.DataFrame(all_rows)
    results.to_csv(output / "metrics.csv", index=False)

    grouped_results = results.loc[results["scenario"] != "clean_validation"].groupby(
        ["model", "scenario", "severity", "intervention"], as_index=False
    )
    aggregate = grouped_results.agg(
        replicate_count=("macro_f1", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", lambda values: float(values.std(ddof=0))),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", lambda values: float(values.std(ddof=0))),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", lambda values: float(values.std(ddof=0))),
        count_mae_mean=("count_mae", "mean"),
        count_mae_std=("count_mae", lambda values: float(values.std(ddof=0))),
        realized_missing_cell_rate_mean=("realized_missing_cell_rate", "mean"),
        prediction_flip_rate_mean=("prediction_flip_rate", "mean"),
        prediction_flip_rate_std=("prediction_flip_rate", lambda values: float(values.std(ddof=0))),
        mean_probability_total_variation_mean=("mean_probability_total_variation", "mean"),
        perturbed_rows_mean=("perturbed_rows", "mean"),
        perturbed_cells_mean=("perturbed_cells", "mean"),
        new_missing_cells_mean=("new_missing_cells", "mean"),
        mean_abs_feature_shift_native_mean=("mean_abs_feature_shift_native", "mean"),
        class_3_recall_mean=("class_3_recall", "mean"),
        class_3_recall_std=("class_3_recall", lambda values: float(values.std(ddof=0))),
        class_3_support_mean=("class_3_support", "mean"),
        class_3_prediction_flip_rate_mean=("class_3_prediction_flip_rate", "mean"),
        class_3_mean_probability_total_variation_mean=("class_3_mean_probability_total_variation", "mean"),
        max_abs_feature_shift_native_max=("max_abs_feature_shift_native", "max"),
        max_abs_feature_shift_training_sd_max=("max_abs_feature_shift_training_sd", "max"),
    )
    aggregate.to_csv(output / "scenario_summary.csv", index=False)

    lighting_results = results.loc[
        results["scenario"] == "validation_lighting_ramp_drift"
    ].copy()
    lighting_summary = (
        lighting_results.groupby(
            ["model", "severity", "intervention"], as_index=False
        ).agg(
            replicate_count=("macro_f1", "size"),
            macro_f1_mean=("macro_f1", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            class_3_recall_mean=("class_3_recall", "mean"),
            class_3_recall_std=("class_3_recall", lambda values: float(values.std(ddof=0))),
            class_3_prediction_flip_rate_mean=("class_3_prediction_flip_rate", "mean"),
            class_3_mean_probability_total_variation_mean=("class_3_mean_probability_total_variation", "mean"),
            perturbed_class3_rows_mean=("perturbed_class3_rows", "mean"),
            perturbed_class3_cells_mean=("perturbed_class3_cells", "mean"),
            prediction_flip_rate_mean=("prediction_flip_rate", "mean"),
            mean_probability_total_variation_mean=("mean_probability_total_variation", "mean"),
            max_abs_feature_shift_training_sd_max=("max_abs_feature_shift_training_sd", "max"),
            perturbed_rows_mean=("perturbed_rows", "mean"),
        )
    )
    lighting_summary.to_csv(output / "validation_lighting_drift_summary.csv", index=False)

    plot_degradation(results, figures / "macro_f1_cell_missingness.png", "cell_missingness")
    plot_degradation(results, figures / "macro_f1_ramp_drift.png", "ramp_drift")
    plot_degradation(
        results,
        figures / "validation_lighting_drift_macro_f1.png",
        "validation_lighting_ramp_drift",
    )
    plot_burst_dropout_comparison(
        results, figures / "burst_dropout_comparison.png"
    )

    environment = {"python": platform.python_version()}
    for package_name in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib"):
        try:
            environment[package_name] = version(package_name)
        except PackageNotFoundError:
            environment[package_name] = "not-installed"

    manifest = {
        "study_title": "Robustness of Room Occupancy Estimation to Simulated Sensor Perturbations",
        "dataset_source": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_path": str(Path(dataset_path)),
        "feature_policy": "15 measured sensor channels; Date/Time only for ordering; S5_CO2_Slope excluded",
        "split_method": (
            "Gap-defined recording blocks at a 120-second threshold: blocks 1-5 train, "
            "block 6 validation, block 7 separate all-zero diagnostic, block 8 exploratory chronological holdout."
        ),
        "target": "Room_Occupancy_Count (four-class ordinal label 0–3)",
        "random_seeds": list(seeds),
        "split": split_summary,
        "models": list(fitted_models),
        "model_configuration": {
            "random_forest": {
                "n_estimators": 300,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
                "random_state": 42,
                "n_jobs": 1,
            },
        },
        "environment": environment,
        "evaluation_metrics": [
            "accuracy", "balanced_accuracy", "macro_f1_over_observed_truth_classes", "count_mae",
            "per_class_recall", "per_class_support", "unsupported_prediction_rate",
            "realized_missing_cell_rate", "prediction_flip_rate",
            "mean_probability_total_variation", "realized_perturbation_magnitude",
        ],
        "class_coverage_note": (
            "Class 1 is present in training but absent from validation and the exploratory block-8 holdout. "
            "It is reported as unevaluated, not assigned an artificial zero recall/F1. "
            "Predictions into classes absent from a block are surfaced through "
            "unsupported_prediction_rate and remain penalized by accuracy and count MAE."
        ),
        "scenarios": {
            "cell_missingness_rates": list(DROPOUT_RATES),
            "burst_dropout": "10% contiguous outage for S1 node and S5 CO2 sensor; seeded random start",
            "ramp_drift_strengths_in_training_sd": list(DRIFT_STRENGTHS),
            "ramp_drift_channels": ["S1_Temp", "S5_CO2"],
            "ramp_drift_onset": "Seeded random start between 20% and 50% of the exploratory block-8 sequence",
            "validation_lighting_ramp_drift": {
                "partition": "validation only",
                "channels": list(LIGHTING_DRIFT_CHANNELS),
                "interventions": [*LIGHTING_DRIFT_CHANNELS, "all_three_light_channels"],
                "direction": "downward; values clipped at zero to preserve the non-negative light domain",
                "strengths_in_training_sd": list(DRIFT_STRENGTHS),
                "onset": (
                    "At first class-3 validation row; ramp reaches requested offset at last class-3 row, "
                    "then holds constant"
                ),
                "outcome_conditioned_diagnostic": True,
                "interpretation": (
                    "A targeted validation sensitivity diagnostic, not a prospective estimate of naturally "
                    "occurring drift or an untouched evaluation"
                ),
                "replicates_per_intervention_strength": len(seeds),
                "purpose": "Sensitivity analysis; does not estimate natural sensor-fault rates",
            },
        },
        "diagnostic_outputs": {
            "feature_distribution_by_partition": "feature_distribution_by_partition.csv",
            "class_conditional_feature_shift": "class_conditional_feature_shift.csv",
            "prediction_diagnostics": "prediction_diagnostics.csv",
            "feature_shift_distance": (
                "Wasserstein distance in native units and normalized by the training "
                "class-feature standard deviation; descriptive only, no p-values."
            ),
        },
        "interpretation_limit": (
            "Missingness and drift are simulated stress tests on a short, controlled, single-room dataset; "
            "they are not evidence of naturally occurring fault rates or cross-building generalisation. "
            "The 120-second blocks are heuristic recording segments, not verified deployment sessions. "
            "The final chronological block does not contain class 1, so four-class future-block "
            "generalisation cannot be claimed from this dataset. The later chronological "
            "holdout has already been inspected in this exploratory analysis and must not "
            "be described as an untouched test set for subsequent model selection."
        ),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "audit": audit,
        "split": split_summary,
        "metrics_path": str(output / "metrics.csv"),
        "summary_path": str(output / "scenario_summary.csv"),
        "diagnostic_outputs": {
            "feature_distribution_by_partition": str(output / "feature_distribution_by_partition.csv"),
            "class_conditional_feature_shift": str(output / "class_conditional_feature_shift.csv"),
            "prediction_diagnostics": str(output / "prediction_diagnostics.csv"),
            "validation_lighting_drift_summary": str(output / "validation_lighting_drift_summary.csv"),
        },
        "figure_paths": [str(path) for path in sorted(figures.glob("*.png"))],
        "n_metric_rows": len(results),
        "n_stress_scenarios": len(stress_scenarios),
        "n_validation_lighting_drift_scenarios": len(validation_lighting_scenarios),
        "n_diagnostic_metric_rows": len(diagnostic_rows),
    }
