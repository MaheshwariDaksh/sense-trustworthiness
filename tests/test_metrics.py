import numpy as np

from sensor_trust.metrics import evaluate_classifier


class FixedPredictor:
    def predict(self, X):
        return np.array([0, 0, 2, 3])


def test_evaluate_classifier_reports_imbalance_aware_metrics_and_count_error():
    y_true = np.array([0, 1, 2, 3])
    result = evaluate_classifier(FixedPredictor(), np.zeros((4, 1)), y_true)

    assert result["accuracy"] == 0.75
    assert "macro_f1" in result
    assert "balanced_accuracy" in result
    assert result["count_mae"] == 0.25
    assert set(result["per_class_recall"]) == {"0", "1", "2", "3"}


def test_macro_f1_uses_only_classes_present_in_truth_and_flags_unsupported_predictions():
    class PredictsAbsentClass:
        def predict(self, X):
            return np.array([0, 1, 2, 3])

    result = evaluate_classifier(PredictsAbsentClass(), np.zeros((4, 1)), np.array([0, 0, 2, 3]))

    assert result["evaluated_classes"] == [0, 2, 3]
    assert result["unevaluated_classes"] == [1]
    assert set(result["per_class_recall"]) == {"0", "2", "3"}
    assert result["per_class_support"] == {"0": 2, "2": 1, "3": 1}
    assert result["unsupported_prediction_rate"] == 0.25
