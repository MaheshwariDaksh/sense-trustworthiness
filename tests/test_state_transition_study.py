import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "run_state_transition_study.py"
SPEC = importlib.util.spec_from_file_location("run_state_transition_study", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def _synthetic_dataset(path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(20261224)
    rows = []
    timestamps = []
    labels = []
    start = pd.Timestamp("2017-12-22 10:49:41")
    block_sizes = {1: 180, 2: 180, 3: 180, 4: 30, 5: 2400, 6: 360, 7: 200, 8: 200}
    for _, n_rows in block_sizes.items():
        if timestamps:
            start = timestamps[-1] + pd.Timedelta(minutes=5)
        step = np.arange(n_rows)
        regime = (step // study.WINDOW_SIZE) % 2
        base = 100.0 + regime * 450.0 + 18.0 * np.sin(step / 15)
        temperature = 24.0 + regime * 2.0 + 0.2 * np.sin(step / 28)
        sound = 0.2 + regime * 0.1 + 0.02 * np.sin(step / 6)
        co2 = 420.0 + regime * 70.0 + 15.0 * np.sin(step / 40)
        occupancy = rng.integers(0, 4, n_rows)
        values = {
            "S1_Temp": temperature + rng.normal(0, 0.04, n_rows),
            "S2_Temp": temperature * 0.98 + rng.normal(0, 0.05, n_rows),
            "S3_Temp": temperature * 1.02 + rng.normal(0, 0.05, n_rows),
            "S4_Temp": temperature + 0.3 + rng.normal(0, 0.05, n_rows),
            "S1_Light": base + rng.normal(0, 2, n_rows),
            "S2_Light": base * 1.2 + rng.normal(0, 2, n_rows),
            "S3_Light": base * 0.8 + 5 + rng.normal(0, 2, n_rows),
            "S4_Light": base * 0.3 + rng.normal(0, 1, n_rows),
            "S1_Sound": sound + rng.normal(0, 0.008, n_rows),
            "S2_Sound": sound * 0.9 + rng.normal(0, 0.01, n_rows),
            "S3_Sound": sound * 1.1 + rng.normal(0, 0.01, n_rows),
            "S4_Sound": sound * 0.7 + rng.normal(0, 0.008, n_rows),
            "S5_CO2": co2 + rng.normal(0, 4, n_rows),
            "S6_PIR": (rng.random(n_rows) < (0.15 + occupancy * 0.1)).astype(int),
            "S7_PIR": (rng.random(n_rows) < (0.1 + occupancy * 0.12)).astype(int),
        }
        timestamps.extend(start + pd.Timedelta(seconds=30 * i) for i in range(n_rows))
        rows.extend(
            {name: float(column[i]) for name, column in values.items()}
            for i in range(n_rows)
        )
        labels.extend(occupancy.tolist())

    frame = pd.DataFrame(rows)
    frame.insert(0, "Date", [value.strftime("%Y/%m/%d") for value in timestamps])
    frame.insert(1, "Time", [value.strftime("%H:%M:%S") for value in timestamps])
    frame["Room_Occupancy_Count"] = labels
    frame.to_csv(path, index=False)
    return frame


def test_state_transition_study_writes_auditable_label_free_outputs(tmp_path):
    dataset_path = tmp_path / "occupancy.csv"
    output_dir = tmp_path / "results"
    frame = _synthetic_dataset(dataset_path)

    manifest = study.run_study(dataset_path, output_dir, replicates=2)

    assert manifest["rows"] == len(frame)
    assert manifest["window_policy"]["window_size_rows"] == 15
    assert manifest["split_protocol"]["reference_windows"] == 36
    assert manifest["target_policy"].startswith("Occupancy labels are not provided")
    assert manifest["method"]["adaptation"] == "none; cluster centres and transition counts remain frozen while scoring"
    assert manifest["synthetic_replicates_per_scenario"] == 2
    assert manifest["split_protocol"]["reference_blocks"] == [1, 2, 3]
    assert manifest["method"]["fitted_states"] == 3

    expected = {
        "run_manifest.json",
        "natural_stream_window_triage.csv",
        "natural_stream_triage_summary.csv",
        "reference_transition_matrix.csv",
        "reference_state_centers_scaled.csv",
        "synthetic_episode_metrics.csv",
        "synthetic_episode_summary.csv",
    }
    assert expected.issubset({path.name for path in output_dir.iterdir()})

    metrics = pd.read_csv(output_dir / "synthetic_episode_metrics.csv")
    assert len(metrics) == 8
    assert set(metrics["scenario"]) == set(study.SCENARIOS)
    assert metrics["affected_features"].str.len().gt(0).all()
    assert set(metrics["decision_at_onset"]).issubset({
        "in_state",
        "known_state_transition",
        "unseen_state_transition_candidate",
        "short_unmatched_state_candidate",
        "transient_excursion_candidate",
        "unmatched_persistent_state_candidate",
    })

    saved_manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["dataset_sha256"] == study._sha256(dataset_path)
    assert "cross-building validation" in " ".join(saved_manifest["interpretation_limits"])


def test_study_requires_a_positive_replicate_count():
    with np.testing.assert_raises_regex(ValueError, "replicates must be at least one"):
        study.run_study("not-read-because-invalid.csv", "unused", replicates=0)


def test_changing_occupancy_labels_does_not_change_any_sensor_only_output(tmp_path):
    original_path = tmp_path / "occupancy_original.csv"
    changed_path = tmp_path / "occupancy_changed_labels.csv"
    _synthetic_dataset(original_path)
    changed = pd.read_csv(original_path)
    changed["Room_Occupancy_Count"] = 0
    changed.to_csv(changed_path, index=False)

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    study.run_study(original_path, first_dir, replicates=2)
    study.run_study(changed_path, second_dir, replicates=2)

    for filename in (
        "natural_stream_window_triage.csv",
        "natural_stream_triage_summary.csv",
        "reference_transition_matrix.csv",
        "reference_state_centers_scaled.csv",
        "synthetic_episode_metrics.csv",
        "synthetic_episode_summary.csv",
    ):
        pd.testing.assert_frame_equal(
            pd.read_csv(first_dir / filename),
            pd.read_csv(second_dir / filename),
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
