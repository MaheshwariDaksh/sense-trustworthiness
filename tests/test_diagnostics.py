import numpy as np
import pandas as pd
import pytest

from sensor_trust.diagnostics import (
    compare_class_conditional_features,
    summarize_class_predictions,
    summarize_feature_distributions,
)


class FixedModel:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        assert len(X) == len(self.predictions)
        return self.predictions


def _partitions():
    train_X = pd.DataFrame({"signal": [0.0, 2.0, 10.0, 12.0]})
    train_y = pd.Series([0, 0, 3, 3])
    validation_X = pd.DataFrame({"signal": [1.0, 3.0, 14.0, 16.0]})
    validation_y = pd.Series([0, 0, 3, 3])
    test_X = pd.DataFrame({"signal": [2.0, 4.0, 20.0, 22.0]})
    test_y = pd.Series([0, 0, 3, 3])
    return {
        "train": (train_X, train_y),
        "validation": (validation_X, validation_y),
        "test": (test_X, test_y),
    }


def test_feature_distribution_summary_is_partitioned_by_true_class():
    result = summarize_feature_distributions(_partitions())
    row = result.loc[
        (result["partition"] == "test")
        & (result["occupancy_class"] == 3)
        & (result["feature"] == "signal")
    ].iloc[0]

    assert row["n"] == 2
    assert row["mean"] == pytest.approx(21.0)
    assert row["median"] == pytest.approx(21.0)


def test_class_conditional_feature_comparison_reports_standardized_and_wasserstein_shift():
    result = compare_class_conditional_features(_partitions())
    row = result.loc[
        (result["comparison_partition"] == "test")
        & (result["occupancy_class"] == 3)
        & (result["feature"] == "signal")
    ].iloc[0]

    assert row["reference_n"] == 2
    assert row["comparison_n"] == 2
    assert row["mean_shift"] == pytest.approx(10.0)
    assert row["standardized_mean_shift"] == pytest.approx(10.0)
    assert row["wasserstein_distance"] == pytest.approx(10.0)
    assert row["wasserstein_distance_reference_sd"] == pytest.approx(10.0)


def test_class_conditional_feature_comparison_skips_classes_absent_from_comparison():
    partitions = _partitions()
    partitions["test"] = (
        partitions["test"][0].iloc[:2].copy(),
        pd.Series([0, 0]),
    )
    result = compare_class_conditional_features(partitions)

    assert not (
        (result["comparison_partition"] == "test")
        & (result["occupancy_class"] == 3)
    ).any()


def test_prediction_diagnostics_expose_class_three_false_negatives_and_zero_predicted_support():
    partitions = {
        "validation": (pd.DataFrame({"x": [0, 1, 2, 3]}), pd.Series([0, 0, 3, 3])),
        "test": (pd.DataFrame({"x": [0, 1, 2, 3]}), pd.Series([0, 0, 3, 3])),
    }
    models = {
        "toy": {
            "validation": FixedModel([0, 0, 3, 3]),
            "test": FixedModel([0, 0, 0, 0]),
        }
    }
    result = summarize_class_predictions(models, partitions)
    row = result.loc[
        (result["partition"] == "test") & (result["model"] == "toy")
        & (result["occupancy_class"] == 3)
    ].iloc[0]

    assert row["true_support"] == 2
    assert row["predicted_support"] == 0
    assert row["true_positive"] == 0
    assert row["recall"] == 0.0
    assert np.isnan(row["precision"])
    assert np.isnan(row["mean_probability_for_class"])
