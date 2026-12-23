import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "run_interpretable_anomaly_study.py"
SPEC = importlib.util.spec_from_file_location("run_interpretable_anomaly_study", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


FEATURES = (
    "S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp",
    "S1_Light", "S2_Light", "S3_Light", "S4_Light",
    "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound",
    "S5_CO2", "S6_PIR", "S7_PIR",
)


def _synthetic_dataset(path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(20261224)
    rows = []
    timestamps = []
    labels = []
    start = pd.Timestamp("2017-12-22 10:49:41")
    block_sizes = {1: 120, 2: 120, 3: 120, 4: 30, 5: 600, 6: 200, 7: 200, 8: 200}
    for _, n_rows in block_sizes.items():
        if timestamps:
            start = timestamps[-1] + pd.Timedelta(minutes=5)
        step = np.arange(n_rows)
        light = 100 + 20 * np.sin(step / 18) + rng.normal(0, 2, n_rows)
        temperature = 25 + 0.25 * np.sin(step / 40) + rng.normal(0, 0.06, n_rows)
        sound = 0.2 + 0.05 * np.sin(step / 7) + rng.normal(0, 0.01, n_rows)
        co2 = 430 + 60 * np.sin(step / 55) + rng.normal(0, 5, n_rows)
        occupancy = rng.integers(0, 4, n_rows)
        values = {
            "S1_Temp": temperature + rng.normal(0, 0.05, n_rows),
            "S2_Temp": temperature * 0.98 + rng.normal(0, 0.07, n_rows),
            "S3_Temp": temperature * 1.02 + rng.normal(0, 0.06, n_rows),
            "S4_Temp": temperature + 0.3 + rng.normal(0, 0.06, n_rows),
            "S1_Light": light + rng.normal(0, 3, n_rows),
            "S2_Light": light * 1.2 + rng.normal(0, 4, n_rows),
            "S3_Light": light * 0.8 + 5 + rng.normal(0, 3, n_rows),
            "S4_Light": light * 0.3 + rng.normal(0, 2, n_rows),
            "S1_Sound": sound + rng.normal(0, 0.015, n_rows),
            "S2_Sound": sound * 0.9 + rng.normal(0, 0.02, n_rows),
            "S3_Sound": sound * 1.1 + rng.normal(0, 0.02, n_rows),
            "S4_Sound": sound * 0.7 + rng.normal(0, 0.015, n_rows),
            "S5_CO2": co2 + rng.normal(0, 8, n_rows),
            "S6_PIR": (rng.random(n_rows) < (0.1 + occupancy * 0.12)).astype(int),
            "S7_PIR": (rng.random(n_rows) < (0.08 + occupancy * 0.11)).astype(int),
        }
        timestamps.extend(start + pd.Timedelta(seconds=30 * i) for i in range(n_rows))
        rows.extend({name: float(column[i]) for name, column in values.items()} for i in range(n_rows))
        labels.extend(occupancy.tolist())

    frame = pd.DataFrame(rows)
    frame.insert(0, "Date", [value.strftime("%Y/%m/%d") for value in timestamps])
    frame.insert(1, "Time", [value.strftime("%H:%M:%S") for value in timestamps])
    frame["Room_Occupancy_Count"] = labels
    frame.to_csv(path, index=False)
    return frame


def test_synthetic_interventions_are_deterministic_and_label_masks_are_posthoc():
    rng = np.random.default_rng(7)
    reference = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    control = pd.DataFrame(rng.normal(size=(180, len(FEATURES))), columns=FEATURES)
    original = control.copy(deep=True)

    for scenario in study.SCENARIOS:
        first = study._make_episode(control, reference, scenario, seed=31, onset_fraction=0.4)
        second = study._make_episode(control, reference, scenario, seed=31, onset_fraction=0.4)
        pd.testing.assert_frame_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        assert first[2] == second[2]
        assert first[3] == second[3]
        assert first[1].dtype == bool
        assert first[1].any()
        assert first[1].sum() <= len(control)

    pd.testing.assert_frame_equal(control, original)


def test_synthetic_episode_truth_only_marks_the_intervention_interval():
    rng = np.random.default_rng(8)
    reference = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    control = pd.DataFrame(rng.normal(size=(180, len(FEATURES))), columns=FEATURES)

    _, truth, onset, _ = study._make_episode(
        control, reference, "light_step", seed=19, onset_fraction=0.35
    )

    assert not truth[:onset].any()
    assert truth[onset:].all()

    _, spike_truth, spike_onset, _ = study._make_episode(
        control, reference, "impulse_spikes", seed=19, onset_fraction=0.35
    )
    assert not spike_truth[:spike_onset].any()
    assert 0 < spike_truth.sum() < (len(control) - spike_onset)


def test_chronological_split_excludes_validation_labels_from_reference_and_calibration():
    rng = np.random.default_rng(9)
    sizes = [120, 120, 120, 30, 600, 200, 200, 200]
    frames = []
    times = []
    current = pd.Timestamp("2017-12-22 10:00:00")
    for size in sizes:
        if times:
            current = times[-1] + pd.Timedelta(minutes=5)
        else:
            current += pd.Timedelta(minutes=5)
        frames.append(pd.DataFrame(rng.normal(size=(size, len(FEATURES))), columns=FEATURES))
        times.extend(current + pd.Timedelta(seconds=30 * i) for i in range(size))
    features = pd.concat(frames, ignore_index=True)
    timestamps = pd.Series(times)

    splits = study._chronological_splits(features, timestamps)

    assert len(splits["reference"]) == 360
    assert len(splits["calibration"]) == 420
    assert len(splits["control_candidate"]) == 180
    assert len(splits["natural_block6"]) == 200
    assert "Room_Occupancy_Count" not in splits["reference"].columns


def test_end_to_end_study_writes_auditable_outputs_without_detector_labels(tmp_path):
    dataset = tmp_path / "synthetic_occupancy.csv"
    output = tmp_path / "results"
    frame = _synthetic_dataset(dataset)

    manifest = study.run_study(dataset, output, replicates=2)

    assert manifest["rows"] == len(frame)
    assert len(manifest["sensor_features"]) == 15
    assert len(manifest["synthetic_scenarios"]) == len(study.SCENARIOS)
    assert manifest["synthetic_replicates_per_scenario"] == 2
    assert "Room_Occupancy_Count" not in manifest["sensor_features"]
    assert manifest["target_policy"].startswith("Occupancy labels are never passed")
    assert {
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "scipy",
        "matplotlib",
    }.issubset(manifest["environment"])
    assert "Continuous ranking metrics exclude rows" in manifest["missingness_policy"]

    episodes = pd.read_csv(output / "synthetic_episode_metrics.csv")
    assert len(episodes) == 5 * len(study.SCENARIOS) * 2
    assert set(episodes["method"]) == set(manifest["methods"])
    assert "any_alert_intersects_intervention" in episodes.columns
    assert "score_alert_rate" in episodes.columns
    assert "missingness_alert_rate" in episodes.columns
    assert "detected_after_onset" not in episodes.columns

    summary = pd.read_csv(output / "synthetic_method_summary.csv")
    assert "episode_overlap_rate" in summary.columns
    assert "detection_rate" not in summary.columns
    assert "alert_rate_median" in summary.columns
    assert "pre_onset_alert_rate_median" in summary.columns

    threshold_summary = pd.read_csv(output / "threshold_sensitivity_summary.csv")
    assert "episode_overlap_rate" in threshold_summary.columns
    assert "alert_rate_median" in threshold_summary.columns

    natural_summary = pd.read_csv(output / "natural_stream_alert_summary.csv")
    assert {"score_alert_rows", "missingness_alert_rows"}.issubset(natural_summary.columns)

    threshold = pd.read_csv(output / "threshold_sensitivity.csv")
    assert set(threshold["threshold_quantile"]) == {0.90, 0.95, 0.99}
    assert threshold["method"].nunique() == 5

    calibration = pd.read_csv(output / "calibration_diagnostics.csv")
    regime_rows = calibration[calibration["method"] == "pairwise_invariant_regime3"]
    assert not regime_rows.empty
    assert regime_rows["calibration_rows_in_regime"].sum() == 420
    assert (
        regime_rows["calibration_scoreable_rows_in_regime"]
        <= regime_rows["calibration_rows_in_regime"]
    ).all()
    assert "shared detector-agnostic binary rule" in manifest["missingness_policy"]

    explanations = pd.read_csv(output / "incident_explanation_example.csv")
    assert not explanations.empty
    assert {"equation", "observed_feature_y", "expected_feature_y", "standardized_residual"}.issubset(explanations.columns)
    assert (output / "learned_invariant_library.csv").exists()
    assert (output / "calibration_diagnostics.csv").exists()
    assert (output / "average_precision_heatmap.png").exists()


def test_shared_missingness_rule_does_not_rewrite_continuous_detector_scores():
    class FixedDetector:
        def score_samples(self, frame):
            return pd.DataFrame(
                {
                    "anomaly_score": [1.0, np.nan, 3.0],
                    "threshold": [2.0, 2.0, 2.0],
                    "score_alert": [False, False, True],
                },
                index=frame.index,
            )

    frame = pd.DataFrame({"sensor_a": [10.0, np.nan, 30.0]})

    scored = study._score(FixedDetector(), frame)

    assert scored["anomaly_score"].iloc[0] == 1.0
    assert np.isnan(scored["anomaly_score"].iloc[1])
    assert scored["anomaly_score"].iloc[2] == 3.0
    assert scored["score_alert"].tolist() == [False, False, True]
    assert scored["missingness_alert"].tolist() == [False, True, False]
    assert scored["is_anomaly"].tolist() == [False, True, True]


def test_missing_rows_are_excluded_from_continuous_score_ranking_metrics():
    truth = np.array([False, True, True, False], dtype=bool)
    scored = pd.DataFrame(
        {
            "anomaly_score": [0.1, np.nan, np.nan, 0.8],
            "threshold": [0.5, 0.5, 0.5, 0.5],
            "score_alert": [False, False, False, True],
            "missingness_alert": [False, True, True, False],
            "is_anomaly": [False, True, True, True],
        }
    )

    result = study._episode_metrics(
        method="fixture",
        scenario="burst_dropout",
        replicate=1,
        seed=17,
        affected=["sensor_a"],
        onset=1,
        truth=truth,
        scored=scored,
        interval_seconds=30.0,
    )

    assert np.isnan(result["roc_auc"])
    assert np.isnan(result["average_precision"])
    assert result["scoreable_rows"] == 2
    assert result["score_coverage_rate"] == 0.5
    assert result["missingness_alert_rate"] == 0.5
    assert result["any_alert_intersects_intervention"] is True
    assert result["first_overlap_delay_seconds"] == 0.0


def test_episode_summary_calls_any_overlap_a_hit_and_reports_alert_burden():
    episodes = pd.DataFrame(
        [
            {
                "method": "fixture",
                "scenario": "light_step",
                "any_alert_intersects_intervention": True,
                "roc_auc": 0.8,
                "average_precision": 0.7,
                "precision": 0.8,
                "recall": 0.6,
                "f1": 0.6857,
                "alert_rate": 0.25,
                "score_alert_rate": 0.25,
                "missingness_alert_rate": 0.0,
                "pre_onset_alert_rate": 0.05,
                "pre_onset_score_alert_rate": 0.05,
                "pre_onset_missingness_alert_rate": 0.0,
                "score_coverage_rate": 1.0,
                "first_overlap_delay_seconds": 30.0,
            },
            {
                "method": "fixture",
                "scenario": "light_step",
                "any_alert_intersects_intervention": False,
                "roc_auc": 0.7,
                "average_precision": 0.6,
                "precision": 0.7,
                "recall": 0.4,
                "f1": 0.5091,
                "alert_rate": 0.15,
                "score_alert_rate": 0.05,
                "missingness_alert_rate": 0.0,
                "pre_onset_alert_rate": 0.10,
                "pre_onset_score_alert_rate": 0.10,
                "pre_onset_missingness_alert_rate": 0.0,
                "score_coverage_rate": 1.0,
                "first_overlap_delay_seconds": np.nan,
            },
        ]
    )

    summary = study._summarise_episodes(episodes).iloc[0]

    assert summary["episode_overlap_rate"] == 0.5
    assert "detection_rate" not in summary.index
    assert summary["alert_rate_median"] == 0.2
    assert np.isclose(summary["pre_onset_alert_rate_median"], 0.075)
    assert summary["score_coverage_rate_median"] == 1.0
    assert summary["first_overlap_delay_seconds_median"] == 30.0
