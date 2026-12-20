"""Classification metrics suited to imbalanced, partially observed class sets."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, recall_score


CLASS_LABELS = [0, 1, 2, 3]


def evaluate_classifier(model: Any, X, y_true, *, predictions=None) -> dict[str, Any]:
    """Evaluate a fitted classifier without scoring classes absent from the truth set.

    Macro-F1 is averaged over classes represented in ``y_true``. Classes absent
    from the evaluation block are reported as unevaluated, not assigned an
    artificial zero F1. Predictions into an absent class remain visible through
    accuracy, count MAE, and ``unsupported_prediction_rate``.
    """
    y_pred = np.asarray(model.predict(X) if predictions is None else predictions).astype(int)
    y_actual = np.asarray(y_true).astype(int)
    if len(y_pred) != len(y_actual):
        raise ValueError("Predictions and true labels must have equal lengths")
    if len(y_actual) == 0:
        raise ValueError("At least one ground-truth label is required for evaluation")

    evaluated_labels = sorted(int(label) for label in np.unique(y_actual))
    unevaluated_labels = sorted(set(CLASS_LABELS) - set(evaluated_labels))
    recalls = recall_score(
        y_actual,
        y_pred,
        labels=evaluated_labels,
        average=None,
        zero_division=0,
    )
    supports = {
        str(label): int(np.sum(y_actual == label))
        for label in evaluated_labels
    }
    unsupported_prediction_rate = float(
        np.mean(~np.isin(y_pred, evaluated_labels))
    )

    return {
        "accuracy": float(accuracy_score(y_actual, y_pred)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(
            f1_score(y_actual, y_pred, labels=evaluated_labels, average="macro", zero_division=0)
        ),
        "count_mae": float(mean_absolute_error(y_actual, y_pred)),
        "evaluated_classes": evaluated_labels,
        "unevaluated_classes": unevaluated_labels,
        "per_class_support": supports,
        "per_class_recall": {
            str(label): float(value)
            for label, value in zip(evaluated_labels, recalls, strict=True)
        },
        "unsupported_prediction_rate": unsupported_prediction_rate,
    }
