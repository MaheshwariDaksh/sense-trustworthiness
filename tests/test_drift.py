import numpy as np
import pandas as pd
import pytest

from sensor_trust.drift import LabelBlindDistributionMonitor


def _monitor_frames():
    rng = np.random.default_rng(2026)
    reference = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 600),
        "co2": rng.normal(450.0, 20.0, 600),
    })
    calibration = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 300),
        "co2": rng.normal(450.0, 20.0, 300),
    })
    return reference, calibration


def test_monitor_detects_sustained_label_blind_distribution_shift():
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(
        window_size=30,
        step_size=10,
        threshold_quantile=0.95,
        consecutive_windows=2,
    ).fit(reference, calibration)

    stream = pd.DataFrame({
        "light": np.concatenate([np.full(60, 100.0), np.full(120, 65.0)]),
        "co2": np.full(180, 450.0),
    })
    timestamps = pd.date_range("2026-01-01", periods=len(stream), freq="30s")
    scores = monitor.score(stream, timestamps=timestamps)

    assert scores["sustained_global_alert"].any()
    assert scores.loc[scores["window_start_position"] >= 60, "global_score"].max() > monitor.global_threshold_
    assert "light" in monitor.feature_names_
    assert not any("target" in name.lower() or "label" in name.lower() for name in monitor.feature_names_)


def test_monitor_requires_two_consecutive_windows_when_configured():
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(
        window_size=20,
        step_size=20,
        threshold_quantile=0.95,
        consecutive_windows=2,
    ).fit(reference, calibration)

    first_only = reference.iloc[:60].copy().reset_index(drop=True)
    first_only.loc[:19, "light"] = 65.0
    timestamps = pd.date_range("2026-01-01", periods=len(first_only), freq="30s")
    scores = monitor.score(first_only, timestamps=timestamps)

    assert scores["raw_global_alert"].any()
    assert not scores["sustained_global_alert"].any()


def test_monitor_validates_feature_schema_and_window_lengths():
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(window_size=30, step_size=10)

    with pytest.raises(ValueError, match="identical feature columns"):
        monitor.fit(reference, calibration.rename(columns={"co2": "temperature"}))

    with pytest.raises(ValueError, match="fewer than window_size"):
        monitor.fit(reference.iloc[:10], calibration)


@pytest.mark.parametrize("label_name", [
    "Room_Occupancy_Count",
    "Occupancy",
    "Occupancy_Count",
    "Target",
    "Label",
    "y",
])
def test_monitor_rejects_known_target_or_label_columns_at_all_label_blind_boundaries(label_name):
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(window_size=20, step_size=10)

    reference_with_label = reference.assign(**{label_name: 0})
    calibration_with_label = calibration.assign(**{label_name: 0})
    with pytest.raises(ValueError, match="target/label columns are not allowed"):
        monitor.fit(reference_with_label, calibration)
    with pytest.raises(ValueError, match="target/label columns are not allowed"):
        monitor.fit(reference, calibration_with_label)

    monitor.fit(reference, calibration)
    stream = calibration.iloc[:40].copy()
    stream_with_label = stream.assign(**{label_name: 0})
    with pytest.raises(ValueError, match="target/label columns are not allowed"):
        monitor.score(stream_with_label)
    with pytest.raises(ValueError, match="target/label columns are not allowed"):
        monitor.score_adaptive(stream_with_label, update_policy="unguarded")


def test_monitor_accepts_valid_sensor_only_subset():
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(window_size=20, step_size=10).fit(
        reference[["light"]], calibration[["light"]]
    )

    scores = monitor.score(calibration.iloc[:40][["light"]])
    adaptive_scores = monitor.score_adaptive(
        calibration.iloc[:40][["light"]], update_policy="unguarded"
    )

    assert monitor.feature_names_ == ("light",)
    assert not scores.empty
    assert not adaptive_scores.empty


def test_monitor_score_requires_monotonic_timestamps_with_matching_length():
    reference, calibration = _monitor_frames()
    monitor = LabelBlindDistributionMonitor(window_size=20, step_size=10).fit(
        reference, calibration
    )
    stream = calibration.iloc[:40].copy()
    timestamps = pd.date_range("2026-01-01", periods=40, freq="30s")[::-1]

    with pytest.raises(ValueError, match="timestamps must be sorted"):
        monitor.score(stream, timestamps=timestamps)

    with pytest.raises(ValueError, match="same length"):
        monitor.score(stream, timestamps=pd.date_range("2026-01-01", periods=39, freq="30s"))


def test_recording_block_ids_use_timestamps_only_and_split_after_gap_threshold():
    from sensor_trust.drift import derive_recording_block_ids

    timestamps = pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:00:30",
        "2026-01-01 00:05:00",
        "2026-01-01 00:05:30",
    ])

    assert derive_recording_block_ids(timestamps, gap_threshold_seconds=120).tolist() == [1, 1, 2, 2]


def test_sustained_alert_mask_requires_configured_consecutive_crossings():
    from sensor_trust.drift import sustained_alert_mask

    observed = sustained_alert_mask([False, True, True, False, True, True, True], 2)

    assert observed.tolist() == [False, False, True, False, False, True, True]
