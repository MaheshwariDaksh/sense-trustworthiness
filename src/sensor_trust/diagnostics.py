"""Diagnostics for class-conditional sensor shifts and model predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

PartitionData = Mapping[str, tuple[pd.DataFrame, pd.Series]]


def _validate_partitions(partitions: PartitionData) -> list[str]:
    if not partitions:
        raise ValueError("At least one partition is required")
    names = list(partitions)
    reference_columns: list[str] | None = None
    for name, (features, target) in partitions.items():
        if len(features) != len(target):
            raise ValueError(f"Partition {name!r} features and target must have equal lengths")
        if features.empty:
            raise ValueError(f"Partition {name!r} must not be empty")
        if reference_columns is None:
            reference_columns = list(features.columns)
        elif list(features.columns) != reference_columns:
            raise ValueError("All partitions must have identical feature columns in identical order")
        if not all(pd.api.types.is_numeric_dtype(features[column]) for column in features.columns):
            raise TypeError(f"Partition {name!r} contains a non-numeric feature")
    return names


def summarize_feature_distributions(partitions: PartitionData) -> pd.DataFrame:
    """Summarize numeric features separately for every true class and partition."""
    partition_names = _validate_partitions(partitions)
    rows: list[dict[str, Any]] = []
    for partition_name in partition_names:
        features, target = partitions[partition_name]
        target_values = np.asarray(target, dtype=int)
        for occupancy_class in sorted(np.unique(target_values)):
            class_mask = target_values == occupancy_class
            for feature in features.columns:
                values = pd.to_numeric(features.loc[class_mask, feature], errors="coerce")
                values = values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
                if values.size == 0:
                    continue
                rows.append({
                    "partition": partition_name,
                    "occupancy_class": int(occupancy_class),
                    "feature": str(feature),
                    "n": int(values.size),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=0)),
                    "median": float(np.median(values)),
                    "p05": float(np.quantile(values, 0.05)),
                    "p95": float(np.quantile(values, 0.95)),
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                })
    return pd.DataFrame(rows)


def compare_class_conditional_features(
    partitions: PartitionData,
    reference_partition: str = "train",
) -> pd.DataFrame:
    """Compare each shared class-feature distribution to a reference partition.

    Wasserstein distance is reported both in native units and divided by the
    reference class-feature standard deviation. No inferential p-values are
    calculated because these sensor streams are temporally autocorrelated.
    """
    partition_names = _validate_partitions(partitions)
    if reference_partition not in partitions:
        raise KeyError(f"Unknown reference partition: {reference_partition}")

    reference_X, reference_y = partitions[reference_partition]
    reference_labels = set(np.asarray(reference_y, dtype=int).tolist())
    rows: list[dict[str, Any]] = []

    for comparison_name in partition_names:
        if comparison_name == reference_partition:
            continue
        comparison_X, comparison_y = partitions[comparison_name]
        comparison_labels = set(np.asarray(comparison_y, dtype=int).tolist())
        common_labels = sorted(reference_labels.intersection(comparison_labels))
        for occupancy_class in common_labels:
            reference_mask = np.asarray(reference_y, dtype=int) == occupancy_class
            comparison_mask = np.asarray(comparison_y, dtype=int) == occupancy_class
            for feature in reference_X.columns:
                reference_values = pd.to_numeric(
                    reference_X.loc[reference_mask, feature], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
                comparison_values = pd.to_numeric(
                    comparison_X.loc[comparison_mask, feature], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
                if reference_values.size == 0 or comparison_values.size == 0:
                    continue
                reference_std = float(np.std(reference_values, ddof=0))
                mean_shift = float(np.mean(comparison_values) - np.mean(reference_values))
                distance = float(wasserstein_distance(reference_values, comparison_values))
                scaled_mean_shift = mean_shift / reference_std if reference_std > 0 else np.nan
                scaled_distance = distance / reference_std if reference_std > 0 else np.nan
                rows.append({
                    "reference_partition": reference_partition,
                    "comparison_partition": comparison_name,
                    "occupancy_class": int(occupancy_class),
                    "feature": str(feature),
                    "reference_n": int(reference_values.size),
                    "comparison_n": int(comparison_values.size),
                    "reference_mean": float(np.mean(reference_values)),
                    "comparison_mean": float(np.mean(comparison_values)),
                    "reference_std": reference_std,
                    "mean_shift": mean_shift,
                    "standardized_mean_shift": float(scaled_mean_shift),
                    "wasserstein_distance": distance,
                    "wasserstein_distance_reference_sd": float(scaled_distance),
                })
    return pd.DataFrame(rows)


def summarize_class_predictions(
    models: Mapping[str, Mapping[str, Any]],
    partitions: PartitionData,
    class_labels: Sequence[int] = (0, 1, 2, 3),
) -> pd.DataFrame:
    """Return confusion-derived support, precision and recall for each model/class."""
    partition_names = _validate_partitions(partitions)
    rows: list[dict[str, Any]] = []
    labels = tuple(int(label) for label in class_labels)

    for model_name, partition_models in models.items():
        for partition_name in partition_names:
            if partition_name not in partition_models:
                continue
            features, target = partitions[partition_name]
            model = partition_models[partition_name]
            y_true = np.asarray(target, dtype=int)
            y_pred = np.asarray(model.predict(features), dtype=int)
            probabilities = None
            model_classes: list[int] = []
            if hasattr(model, "predict_proba"):
                probabilities = np.asarray(model.predict_proba(features), dtype=float)
                model_classes = [int(value) for value in getattr(model, "classes_", range(probabilities.shape[1]))]
                if probabilities.shape[0] != len(y_true):
                    raise ValueError(
                        f"Model {model_name!r} returned the wrong number of probability rows "
                        f"for {partition_name!r}"
                    )
            if len(y_true) != len(y_pred):
                raise ValueError(
                    f"Model {model_name!r} returned the wrong number of predictions for {partition_name!r}"
                )
            for label in labels:
                true_mask = y_true == label
                predicted_mask = y_pred == label
                true_support = int(true_mask.sum())
                predicted_support = int(predicted_mask.sum())
                true_positive = int(np.logical_and(true_mask, predicted_mask).sum())
                precision = true_positive / predicted_support if predicted_support else np.nan
                recall = true_positive / true_support if true_support else np.nan
                probability_for_class = np.nan
                probability_on_true_class = np.nan
                mean_max_probability = np.nan
                if probabilities is not None and label in model_classes:
                    probability_column = model_classes.index(label)
                    probability_for_class = float(np.mean(probabilities[:, probability_column]))
                    if true_support:
                        probability_on_true_class = float(
                            np.mean(probabilities[true_mask, probability_column])
                        )
                    mean_max_probability = float(np.mean(np.max(probabilities, axis=1)))
                rows.append({
                    "model": str(model_name),
                    "partition": partition_name,
                    "occupancy_class": label,
                    "true_support": true_support,
                    "predicted_support": predicted_support,
                    "true_positive": true_positive,
                    "false_negative": true_support - true_positive,
                    "false_positive": predicted_support - true_positive,
                    "precision": float(precision),
                    "recall": float(recall),
                    "mean_probability_for_class": probability_for_class,
                    "mean_probability_for_class_on_true_rows": probability_on_true_class,
                    "mean_max_probability": mean_max_probability,
                })
    return pd.DataFrame(rows)
