import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sensor_trust.data import SENSOR_FEATURES, TARGET_COLUMN
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_adaptive_reference_study.py"
_SPEC = importlib.util.spec_from_file_location("run_adaptive_reference_study", _SCRIPT_PATH)
_SCRIPT = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_SCRIPT)
_select_partitions = _SCRIPT._select_partitions
_make_synthetic_scenarios = _SCRIPT._make_synthetic_scenarios
run_study = _SCRIPT.run_study


def _block_stream(block_rows):
    rng = np.random.default_rng(20261221)
    frames = []
    timestamps = []
    current = pd.Timestamp("2026-01-01 00:00:00")
    for block_index, rows in enumerate(block_rows, start=1):
        block_times = pd.date_range(current, periods=rows, freq="30s")
        timestamps.extend(block_times)
        frame = pd.DataFrame({
            feature: rng.normal(100 + feature_index, 5 + feature_index * 0.1, rows)
            for feature_index, feature in enumerate(SENSOR_FEATURES)
        })
        frame["S6_PIR"] = rng.integers(0, 2, rows)
        frame["S7_PIR"] = rng.integers(0, 2, rows)
        frames.append(frame)
        current = block_times[-1] + pd.Timedelta(hours=1)
    return pd.concat(frames, ignore_index=True), pd.Series(timestamps)


def _write_dataset(path: Path):
    features, timestamps = _block_stream([200, 200, 200, 10, 700, 200])
    frame = features.copy()
    frame.insert(0, "Date", timestamps.dt.strftime("%Y/%m/%d"))
    frame.insert(1, "Time", timestamps.dt.strftime("%H:%M:%S"))
    frame[TARGET_COLUMN] = 0
    frame.to_csv(path, index=False)


def test_partition_selection_uses_timestamp_blocks_and_chronological_prefix_suffix():
    features, timestamps = _block_stream([30, 30, 30, 5, 300, 60])

    parts = _select_partitions(features, timestamps, calibration_fraction=0.7)

    assert len(parts["reference_X"]) == 90
    assert len(parts["calibration_X"]) == 210
    assert len(parts["control_X"]) == 90
    assert len(parts["natural_X"]) == 60
    assert parts["calibration_time"].max() < parts["control_time"].min()
    assert parts["control_time"].max() < parts["natural_time"].min()


def test_synthetic_scenarios_push_selected_channels_away_from_reference_without_labels():
    control, timestamps = _block_stream([300])
    reference, _ = _block_stream([300])
    reference["S4_Light"] -= 20.0
    reference["S1_Temp"] += 2.0

    scenarios = _make_synthetic_scenarios(control, timestamps, reference)

    names = {row["scenario"] for row in scenarios}
    assert names == {
        "slow_ramp_s4_light_4sd",
        "abrupt_step_s4_light_3sd",
        "slow_ramp_s1_temp_4sd",
        "abrupt_step_s1_temp_4sd",
    }
    abrupt = next(row for row in scenarios if row["scenario"] == "abrupt_step_s4_light_3sd")
    channel = "S4_Light"
    expected = control[channel].iloc[abrupt["onset_position"]] + 3.0 * reference[channel].std(ddof=0)
    assert np.isclose(abrupt["features"][channel].iloc[abrupt["onset_position"]], expected)
    assert abrupt["realized_shift_sd_by_channel"][channel] == pytest.approx(3.0)
    slow = next(row for row in scenarios if row["scenario"] == "slow_ramp_s1_temp_4sd")
    assert slow["direction_by_channel"]["S1_Temp"] == "downward"
    assert slow["features"]["S1_Temp"].iloc[slow["onset_position"]] == control["S1_Temp"].iloc[slow["onset_position"]]


def test_adaptive_reference_runner_writes_manifest_control_rates_and_figures(tmp_path):
    dataset_path = tmp_path / "synthetic_blocks.csv"
    _write_dataset(dataset_path)
    output_dir = tmp_path / "adaptive-results"

    result = run_study(dataset_path, output_dir)

    assert result["window_score_rows"] > 0
    assert result["scenario_summary_rows"] == 2 + (2 + 4) * 5 + 2
    for name in [
        "run_manifest.json",
        "window_scores.csv",
        "scenario_summary.csv",
        "thresholds.csv",
        "control_alert_rates.csv",
    ]:
        assert (output_dir / name).exists()
    assert (output_dir / "figures" / "fixed_threshold_control_alert_rates.png").exists()
    assert (output_dir / "figures" / "q95_control_policy_alert_rates.png").exists()
    assert (output_dir / "figures" / "synthetic_alert_episodes_q95.png").exists()
    assert (output_dir / "figures" / "reference_movement_q95.png").exists()
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["detector_information_boundary"]["occupancy_labels_passed_to_detector"] is False
    summary = pd.read_csv(output_dir / "scenario_summary.csv")
    assert set(summary["monitor_policy"]) == {
        "fixed", "guarded_a0p01_gate0p25", "guarded_a0p02_gate0p50",
        "guarded_a0p05_gate0p75", "unguarded_a0p05",
    }
    assert set(summary.loc[summary["threshold_quantile"].eq(0.90), "monitor_policy"]) == {"fixed"}
    assert set(summary.loc[summary["threshold_quantile"].eq(0.99), "monitor_policy"]) == {"fixed"}
    assert set(summary["threshold_quantile"]) == {0.90, 0.95, 0.99}
