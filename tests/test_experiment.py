from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sensor_trust.data import SENSOR_FEATURES, TARGET_COLUMN
from sensor_trust.experiment import run_study


def test_run_study_writes_session_aware_reproducible_outputs(tmp_path):
    rng = np.random.default_rng(9)
    rows_per_session = 48
    timestamps = []
    targets = []
    session_labels = {
        1: [1, 2],
        2: [1, 2, 3],
        3: [0, 1, 2, 3],
        4: [3],
        5: [0, 1, 2],
        6: [0, 2, 3],
        7: [0],
        8: [0, 2, 3],
    }
    for session_id, classes in session_labels.items():
        start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=session_id - 1)
        timestamps.extend(start + pd.Timedelta(seconds=30 * offset) for offset in range(rows_per_session))
        targets.extend(np.resize(np.array(classes), rows_per_session).tolist())

    frame = pd.DataFrame({
        "Date": pd.DatetimeIndex(timestamps).strftime("%Y/%m/%d"),
        "Time": pd.DatetimeIndex(timestamps).strftime("%H:%M:%S"),
    })
    for index, column in enumerate(SENSOR_FEATURES):
        frame[column] = rng.normal(loc=10 + index, scale=1.0, size=len(frame))
    frame["S5_CO2_Slope"] = 0.0
    frame[TARGET_COLUMN] = targets
    dataset_path = tmp_path / "synthetic.csv"
    frame.to_csv(dataset_path, index=False)

    output_dir = tmp_path / "results"
    result = run_study(dataset_path, output_dir=output_dir, seeds=(11,))

    assert result["n_metric_rows"] > 0
    assert result["n_validation_lighting_drift_scenarios"] == 12
    assert (output_dir / "data_audit.json").exists()
    assert (output_dir / "run_manifest.json").exists()
    assert (output_dir / "metrics.csv").exists()
    assert (output_dir / "scenario_summary.csv").exists()
    assert (output_dir / "validation_lighting_drift_summary.csv").exists()
    assert (output_dir / "feature_distribution_by_partition.csv").exists()
    assert (output_dir / "class_conditional_feature_shift.csv").exists()
    assert (output_dir / "prediction_diagnostics.csv").exists()
    summary = pd.read_csv(output_dir / "scenario_summary.csv")
    assert "replicate_count" in summary.columns
    assert "macro_f1_mean" in summary.columns
    assert "realized_missing_cell_rate_mean" in summary.columns
    assert "prediction_flip_rate_mean" in summary.columns
    assert "mean_probability_total_variation_mean" in summary.columns
    assert "mean_abs_feature_shift_native_mean" in summary.columns
    assert (output_dir / "figures" / "class_distribution.png").exists()
    assert (output_dir / "figures" / "clean_test_confusion_matrices.png").exists()
    assert (output_dir / "figures" / "burst_dropout_comparison.png").exists()
    assert result["split"]["split_method"] == "gap_defined_recording_blocks"
    assert result["split"]["train_session_ids"] == [1, 2, 3, 4, 5]
    assert result["split"]["validation_session_ids"] == [6]
    assert result["split"]["diagnostic_session_ids"] == [7]
    assert result["split"]["test_session_ids"] == [8]
    assert result["split"]["class_counts"]["test"] == {"0": 16, "2": 16, "3": 16}
    assert result["split"]["class_counts"]["diagnostic"] == {"0": 48}
    metrics = pd.read_csv(output_dir / "metrics.csv")
    validation = metrics.loc[metrics["scenario"] == "clean_validation"]
    final_test = metrics.loc[metrics["scenario"] == "clean_test"]
    assert validation["unevaluated_classes"].str.contains("1").all()
    assert final_test["evaluated_classes"].str.contains("0").all()
    assert final_test["evaluated_classes"].str.contains("2").all()
    assert final_test["evaluated_classes"].str.contains("3").all()
    ramp = metrics.loc[metrics["scenario"] == "ramp_drift"]
    assert ramp["perturbed_rows"].gt(0).all()
    assert ramp["max_abs_feature_shift_native"].gt(0).all()
    assert ramp["prediction_flip_rate"].between(0, 1).all()
    assert ramp["mean_probability_total_variation"].between(0, 1).all()
    lighting_ramp = metrics.loc[
        metrics["scenario"] == "validation_lighting_ramp_drift"
    ]
    assert len(lighting_ramp) == 12 * 4
    assert set(lighting_ramp["intervention"]) == {
        "S1_Light", "S2_Light", "S3_Light", "all_three_light_channels"
    }
    assert lighting_ramp["perturbed_rows"].gt(0).all()
    assert lighting_ramp["max_abs_feature_shift_native"].gt(0).all()
    assert lighting_ramp["class_3_support"].eq(16).all()
    assert lighting_ramp["class_3_recall"].between(0, 1).all()
    assert lighting_ramp["perturbed_class3_rows"].gt(0).all()
    assert lighting_ramp["class_3_prediction_flip_rate"].between(0, 1).all()
    assert lighting_ramp["class_3_mean_probability_total_variation"].between(0, 1).all()
    lighting_summary = pd.read_csv(output_dir / "validation_lighting_drift_summary.csv")
    assert len(lighting_summary) == 4 * 3 * 4
    assert "class_3_prediction_flip_rate_mean" in lighting_summary.columns
    assert "class_3_mean_probability_total_variation_mean" in lighting_summary.columns
    assert lighting_summary["perturbed_class3_rows_mean"].gt(0).all()
    manifest = pd.read_json(output_dir / "run_manifest.json", typ="series")
    assert manifest["scenarios"]["validation_lighting_ramp_drift"]["partition"] == "validation only"
    assert manifest["scenarios"]["validation_lighting_ramp_drift"]["onset"] == (
        "At first class-3 validation row; ramp reaches requested offset at last class-3 row, "
        "then holds constant"
    )
    shifts = pd.read_csv(output_dir / "class_conditional_feature_shift.csv")
    assert "wasserstein_distance_reference_sd" in shifts.columns
    assert {"validation", "test"}.issubset(set(shifts["comparison_partition"]))
    predictions = pd.read_csv(output_dir / "prediction_diagnostics.csv")
    assert {
        "true_support", "predicted_support", "precision", "recall",
        "mean_probability_for_class_on_true_rows",
    }.issubset(predictions.columns)


def test_evaluate_all_measures_prediction_flips_and_probability_shift_against_clean_reference():
    from sensor_trust.experiment import _evaluate_all

    class ThresholdModel:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return (X["signal"].to_numpy() >= 1.0).astype(int)

        def predict_proba(self, X):
            positive = np.clip(X["signal"].to_numpy(dtype=float), 0.0, 1.0)
            return np.column_stack([1.0 - positive, positive])

    model = ThresholdModel()
    clean_X = pd.DataFrame({"signal": [0.0, 0.2, 0.8, 1.0]})
    drifted_X = pd.DataFrame({"signal": [0.8, 1.0, 1.0, 1.0]})
    reference_predictions = {"threshold": model.predict(clean_X)}
    reference_probabilities = {"threshold": model.predict_proba(clean_X)}

    rows = _evaluate_all(
        {"threshold": model},
        drifted_X,
        pd.Series([0, 0, 1, 1]),
        scenario="ramp_drift",
        severity=1.0,
        seed=7,
        intervention="signal",
        reference_predictions=reference_predictions,
        reference_probabilities=reference_probabilities,
        perturbation_metadata={
            "perturbed_features": "signal",
            "perturbed_rows": 2,
            "perturbed_cells": 2,
            "max_abs_feature_shift_native": 0.8,
        },
    )

    assert rows[0]["prediction_flip_count"] == 2
    assert rows[0]["prediction_flip_rate"] == pytest.approx(0.5)
    assert rows[0]["mean_probability_total_variation"] > 0.0
    assert rows[0]["max_abs_feature_shift_native"] == pytest.approx(0.8)


def test_perturbation_summary_handles_nan_preserving_dataframe_stack(monkeypatch):
    """Shift statistics must not become NaN when stack retains unchanged cells.

    pandas 3 uses the new stack implementation by default, which retains missing
    combinations. This simulates that behavior while keeping the test runnable
    on the project's pandas 2.x environment as well.
    """
    from sensor_trust.experiment import _summarize_perturbation

    original = pd.DataFrame({
        "drifting_sensor": [10.0, 10.0, 10.0],
        "unchanged_sensor": [1.0, 2.0, 3.0],
    })
    corrupted = original.copy()
    corrupted["drifting_sensor"] = [10.0, 11.0, 12.0]

    def stack_preserving_missing(frame, *args, **kwargs):
        return pd.Series(frame.to_numpy().reshape(-1))

    monkeypatch.setattr(pd.DataFrame, "stack", stack_preserving_missing)

    training_reference = pd.DataFrame({
        "drifting_sensor": [9.0, 10.0, 11.0],
        "unchanged_sensor": [1.0, 2.0, 3.0],
    })
    summary = _summarize_perturbation(original, corrupted, training_reference)

    assert summary["mean_abs_feature_shift_native"] == pytest.approx(1.5)
    assert summary["max_abs_feature_shift_native"] == pytest.approx(2.0)
    assert summary["max_abs_feature_shift_training_sd"] > 0.0


def test_validation_lighting_drift_scenarios_cover_each_light_sensor_and_joint_case():
    from sensor_trust.experiment import _make_validation_lighting_drift_scenarios

    validation_X = pd.DataFrame({
        "S1_Light": [100.0, 80.0, 60.0, 40.0, 20.0, 10.0],
        "S2_Light": [120.0, 90.0, 60.0, 30.0, 15.0, 5.0],
        "S3_Light": [150.0, 120.0, 90.0, 60.0, 30.0, 10.0],
        "S1_Temp": [25.0] * 6,
    })
    train_X = pd.DataFrame({
        "S1_Light": [90.0, 100.0, 110.0],
        "S2_Light": [80.0, 100.0, 120.0],
        "S3_Light": [70.0, 100.0, 130.0],
        "S1_Temp": [24.0, 25.0, 26.0],
    })

    validation_y = pd.Series([2, 3, 3, 3, 2, 0])
    scenarios = _make_validation_lighting_drift_scenarios(
        validation_X, validation_y, train_X, seeds=(13,)
    )

    assert len(scenarios) == 12
    assert {item.intervention for item in scenarios} == {
        "S1_Light", "S2_Light", "S3_Light", "all_three_light_channels"
    }
    for scenario in scenarios:
        assert scenario.scenario == "validation_lighting_ramp_drift"
        assert scenario.metadata["perturbed_rows"] > 0
        assert scenario.metadata["drift_start_position"] <= 1
        assert scenario.metadata["drift_ramp_end_position"] == 3
        class3_mask = validation_y.eq(3)
        affected = scenario.metadata["perturbed_features"].split(",")
        assert any(
            not scenario.features.loc[class3_mask, column].equals(
                validation_X.loc[class3_mask, column]
            )
            for column in affected
        )
        assert scenario.metadata["max_abs_feature_shift_native"] > 0
        assert scenario.features[["S1_Light", "S2_Light", "S3_Light"]].ge(0).all().all()
        pd.testing.assert_series_equal(
            scenario.features["S1_Temp"], validation_X["S1_Temp"]
        )
    joint = next(item for item in scenarios if item.intervention == "all_three_light_channels")
    assert set(joint.metadata["perturbed_features"].split(",")) == {
        "S1_Light", "S2_Light", "S3_Light"
    }


def test_evaluate_all_measures_prediction_and_probability_changes_on_true_class3_rows():
    from sensor_trust.experiment import _evaluate_all

    class OccupancyThresholdModel:
        classes_ = np.array([0, 2, 3])

        def predict(self, X):
            return np.where(X["signal"].to_numpy(dtype=float) >= 0.5, 3, 0)

        def predict_proba(self, X):
            p3 = np.clip(X["signal"].to_numpy(dtype=float), 0.0, 1.0)
            return np.column_stack([1.0 - p3, np.zeros(len(p3)), p3])

    model = OccupancyThresholdModel()
    clean_X = pd.DataFrame({"signal": [0.1, 0.8, 0.2, 0.9]})
    changed_X = pd.DataFrame({"signal": [0.1, 0.4, 0.2, 0.6]})
    y = pd.Series([0, 3, 0, 3])

    rows = _evaluate_all(
        {"test_model": model},
        changed_X,
        y,
        scenario="validation_lighting_ramp_drift",
        severity=1.0,
        seed=7,
        intervention="all_three_light_channels",
        reference_predictions={"test_model": model.predict(clean_X)},
        reference_probabilities={"test_model": model.predict_proba(clean_X)},
    )

    assert rows[0]["class_3_prediction_flip_count"] == 1
    assert rows[0]["class_3_prediction_flip_rate"] == pytest.approx(0.5)
    assert rows[0]["class_3_mean_probability_total_variation"] == pytest.approx(0.35)
