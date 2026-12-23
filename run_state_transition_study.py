"""Run the finite-state transition diagnostic on the UCI occupancy stream.

Occupancy labels are not provided to the state model, transition counts,
calibration, synthetic intervention logic, or triage scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from sensor_trust.data import SENSOR_FEATURES, load_dataset
from sensor_trust.drift import derive_recording_block_ids
from sensor_trust.state_transition import StateTransitionMonitor

WINDOW_SIZE = 15
SINGLE_SENSOR = "S2_Light"
LIGHT_GROUP = ("S1_Light", "S2_Light", "S3_Light", "S4_Light")
SCENARIOS = {
    "transient_single_sensor_excursion": {
        "features": (SINGLE_SENSOR,),
        "duration_windows": 1,
        "shift_reference_sd": 8.0,
    },
    "persistent_single_sensor_shift": {
        "features": (SINGLE_SENSOR,),
        "duration_windows": None,
        "shift_reference_sd": 8.0,
    },
    "transient_light_group_change": {
        "features": LIGHT_GROUP,
        "duration_windows": 1,
        "shift_reference_sd": 4.0,
    },
    "persistent_light_group_shift": {
        "features": LIGHT_GROUP,
        "duration_windows": None,
        "shift_reference_sd": 4.0,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _chronological_splits(
    features: pd.DataFrame,
    timestamps: pd.Series,
) -> dict[str, Any]:
    """Build gap-separated reference sequences and later calibration streams."""
    blocks = derive_recording_block_ids(timestamps, gap_threshold_seconds=120.0)
    available = set(int(value) for value in blocks.unique())
    required = {1, 2, 3, 5, 6}
    if not required.issubset(available):
        raise ValueError(f"Expected chronological blocks {sorted(required)}; found {sorted(available)}")

    reference_sequences = [
        features.loc[blocks == block_id].reset_index(drop=True)
        for block_id in (1, 2, 3)
    ]
    block5 = features.loc[blocks == 5].reset_index(drop=True)
    block6 = features.loc[blocks == 6].reset_index(drop=True)
    calibration_end = int(np.floor(len(block5) * 0.70))
    calibration = block5.iloc[:calibration_end].reset_index(drop=True)
    control_candidate = block5.iloc[calibration_end:].reset_index(drop=True)

    if any(len(sequence) < WINDOW_SIZE for sequence in reference_sequences):
        raise ValueError("Each reference block must contain at least one complete sensor window")
    if len(calibration) < 2 * WINDOW_SIZE:
        raise ValueError("Calibration block must contain at least two complete sensor windows")
    if len(control_candidate) < 4 * WINDOW_SIZE or len(block6) < WINDOW_SIZE:
        raise ValueError("Control and natural streams are too short for the predeclared protocol")

    return {
        "reference_sequences": reference_sequences,
        "calibration": calibration,
        "control_candidate": control_candidate,
        "natural_block6": block6,
        "block_ids": blocks,
        "calibration_end": calibration_end,
    }


def _stable_onset_candidates(base_scores: pd.DataFrame) -> list[int]:
    """Choose starts whose adjacent baseline windows share a supported state."""
    candidates = []
    for index in range(1, len(base_scores) - 1):
        same_state = base_scores.loc[index - 1, "state_id"] == base_scores.loc[index + 1, "state_id"]
        supported = not base_scores.loc[index - 1, "novelty"] and not base_scores.loc[index + 1, "novelty"]
        if same_state and supported:
            candidates.append(index)
    return candidates or list(range(1, len(base_scores) - 1))


def _inject_shift(
    control: pd.DataFrame,
    *,
    onset_window: int,
    duration_windows: int | None,
    reference: pd.DataFrame,
    features: tuple[str, ...],
    shift_reference_sd: float,
) -> pd.DataFrame:
    result = control.copy(deep=True).reset_index(drop=True)
    start = onset_window * WINDOW_SIZE
    end = len(result) if duration_windows is None else min(
        len(result), start + duration_windows * WINDOW_SIZE
    )
    for feature in features:
        feature_scale = float(reference[feature].std(ddof=1))
        if not np.isfinite(feature_scale) or feature_scale <= 0.0:
            raise ValueError(f"Reference scale for {feature} must be positive and finite")
        result.loc[start:end - 1, feature] += shift_reference_sd * feature_scale
    return result


def _synthetic_episode_metrics(
    monitor: StateTransitionMonitor,
    control: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    replicates: int,
) -> pd.DataFrame:
    baseline = monitor.score_samples(control)
    onset_candidates = _stable_onset_candidates(baseline)

    rows: list[dict[str, Any]] = []
    for scenario, settings in SCENARIOS.items():
        for replicate in range(replicates):
            onset = onset_candidates[replicate % len(onset_candidates)]
            injected = _inject_shift(
                control,
                onset_window=onset,
                duration_windows=settings["duration_windows"],
                reference=reference,
                features=settings["features"],
                shift_reference_sd=float(settings["shift_reference_sd"]),
            )
            scored = monitor.score_samples(injected)
            decisions = scored["decision"].astype(str)
            pre_onset_candidates = scored.loc[:onset - 1, "candidate_alert"]
            post_onset_candidates = scored.loc[onset:, "candidate_alert"]
            rows.append({
                "scenario": scenario,
                "replicate": replicate + 1,
                "onset_window": onset,
                "decision_at_onset": str(decisions.iloc[onset]),
                "novelty_at_onset": bool(scored.loc[onset, "novelty"]),
                "candidate_alert_at_onset": bool(scored.loc[onset, "candidate_alert"]),
                "transition_review_at_onset": bool(scored.loc[onset, "transition_review"]),
                "pre_onset_candidate_rate": float(pre_onset_candidates.mean()),
                "post_onset_candidate_rate": float(post_onset_candidates.mean()),
                "injected_shift_reference_sd": float(settings["shift_reference_sd"]),
                "affected_features": ",".join(settings["features"]),
            })
    return pd.DataFrame(rows)


def run_study(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    replicates: int = 10,
) -> dict[str, Any]:
    """Fit and evaluate the reference-only finite-state diagnostic."""
    if replicates < 1:
        raise ValueError("replicates must be at least one")
    csv_path = Path(dataset_path)
    bundle = load_dataset(csv_path)
    splits = _chronological_splits(bundle.features, bundle.timestamps)
    reference_sequences = splits["reference_sequences"]
    calibration = splits["calibration"]
    control = splits["control_candidate"]
    natural = splits["natural_block6"]
    reference_combined = pd.concat(reference_sequences, ignore_index=True)

    monitor = StateTransitionMonitor(
        window_size=WINDOW_SIZE,
        n_states=3,
        novelty_quantile=0.99,
        min_transition_count=1,
        persistence_windows=3,
        random_state=42,
    ).fit(reference_sequences, calibration)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    natural_frames = []
    for stream_name, stream in (
        ("block5_control_candidate", control),
        ("block6_natural_stream", natural),
    ):
        scored = monitor.score_samples(stream)
        scored.insert(0, "stream", stream_name)
        natural_frames.append(scored)
    natural_scores = pd.concat(natural_frames, ignore_index=True)
    natural_scores.to_csv(out_dir / "natural_stream_window_triage.csv", index=False)

    natural_summary = (
        natural_scores.groupby(["stream", "decision"], as_index=False)
        .agg(
            windows=("decision", "size"),
            candidate_windows=("candidate_alert", "sum"),
            novelty_windows=("novelty", "sum"),
            median_state_distance=("state_distance", "median"),
        )
    )
    natural_summary.to_csv(out_dir / "natural_stream_triage_summary.csv", index=False)

    state_count = int(monitor.state_centers_.shape[0])
    transition_matrix = pd.DataFrame(
        monitor.reference_transition_counts_,
        columns=[f"to_state_{index}" for index in range(state_count)],
    )
    transition_matrix.insert(0, "from_state", range(state_count))
    transition_matrix.to_csv(out_dir / "reference_transition_matrix.csv", index=False)

    center_frame = pd.DataFrame(
        monitor.state_centers_, columns=monitor.summary_columns_
    )
    center_frame.insert(0, "state_id", range(state_count))
    center_frame.to_csv(out_dir / "reference_state_centers_scaled.csv", index=False)

    synthetic = _synthetic_episode_metrics(
        monitor,
        control,
        reference_combined,
        replicates=replicates,
    )
    synthetic.to_csv(out_dir / "synthetic_episode_metrics.csv", index=False)
    synthetic_summary = (
        synthetic.groupby("scenario", as_index=False)
        .agg(
            replicates=("replicate", "size"),
            onset_novelty_rate=("novelty_at_onset", "mean"),
            onset_candidate_alert_rate=("candidate_alert_at_onset", "mean"),
            onset_transition_review_rate=("transition_review_at_onset", "mean"),
            median_pre_onset_candidate_rate=("pre_onset_candidate_rate", "median"),
            median_post_onset_candidate_rate=("post_onset_candidate_rate", "median"),
        )
    )
    synthetic_summary.to_csv(out_dir / "synthetic_episode_summary.csv", index=False)

    transition_counts = monitor.reference_transition_counts_
    manifest = {
        "study_title": "Finite-state transition diagnostics for occupancy sensor streams",
        "study_version": "2.0.0",
        "dataset_source": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(csv_path),
        "rows": int(len(bundle.features)),
        "sensor_features": list(SENSOR_FEATURES),
        "target_policy": (
            "Occupancy labels are not provided to state fitting, transition counts, "
            "calibration, intervention design, or triage scoring."
        ),
        "timestamp_policy": "Timestamps are used only to form gap-separated chronological blocks.",
        "window_policy": {
            "window_size_rows": WINDOW_SIZE,
            "window_size_rationale": "15 rows provide more reference windows than a 60-row summary on this short single-room reference chronology.",
            "overlap": False,
            "summary_statistics": ["per-channel median", "per-channel interquartile range"],
            "trailing_partial_window": "discarded",
        },
        "split_protocol": {
            "reference_blocks": [1, 2, 3],
            "reference_rows_per_block": [int(len(sequence)) for sequence in reference_sequences],
            "reference_windows": int(sum(len(sequence) // WINDOW_SIZE for sequence in reference_sequences)),
            "calibration_block": 5,
            "calibration_fraction": 0.70,
            "calibration_rows": int(len(calibration)),
            "calibration_windows": int(len(monitor.calibration_distances_)),
            "control_candidate_rows": int(len(control)),
            "natural_block6_rows": int(len(natural)),
            "control_status": "not verified fault-free",
            "block6_status": "fault ground truth unknown",
            "blocks_4_7_8": "excluded from this study",
        },
        "method": {
            "name": "reference-only finite-state transition diagnostic",
            "algorithm": "K-means over robustly scaled non-overlapping window medians and IQRs",
            "requested_states": 3,
            "fitted_states": state_count,
            "transition_model": "first-order counts of adjacent reference states within each block",
            "transition_smoothing": "add-one for reporting probabilities; raw counts decide whether an edge was observed",
            "novelty_quantile": 0.99,
            "novelty_threshold": float(monitor.novelty_threshold_),
            "persistent_run_windows": 3,
            "reference_state_counts": monitor.reference_state_counts_.astype(int).tolist(),
            "reference_transition_counts": transition_counts.astype(int).tolist(),
            "adaptation": "none; cluster centres and transition counts remain frozen while scoring",
            "unseen_transition_policy": "report for review; do not convert an unseen edge alone into an anomaly alert",
            "candidate_alert_policy": "only out-of-support excursions are candidate alerts; state-edge novelty is reported separately",
        },
        "synthetic_scenarios": list(SCENARIOS),
        "synthetic_replicates_per_scenario": int(replicates),
        "synthetic_shift": {
            "single_sensor_feature": SINGLE_SENSOR,
            "light_group_features": list(LIGHT_GROUP),
            "single_sensor_shift": "8 reference standard deviations",
            "light_group_shift": "4 reference standard deviations per light channel",
            "transient_duration_windows": 1,
            "persistent_duration": "from onset to end of evaluated stream",
            "onset_selection": "prefer supported baseline windows whose adjacent states match",
            "evaluation_policy": "Report the state-triage decision at onset; do not declare a detector success rate from synthetic labels.",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "interpretation_limits": [
            "One room and one public dataset; no cross-room or cross-building validation.",
            "No physical sensor-fault labels; interventions are synthetic.",
            "Unsupervised K-means clusters are not known occupancy or physical operating states.",
            "An unseen transition is not necessarily abnormal or harmful and is not itself an anomaly alert.",
            "An unmatched persistent-state candidate is not proof of a sensor fault or a legitimate new state.",
            "Transient excursion classification is retrospective because it requires observing a return.",
            "No online latency, operational alerting, field false-alarm rate, or production readiness is established.",
            "This is a lightweight finite-state baseline, not a reproduction of the published STAD method.",
        ],
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/Occupancy_Estimation.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results-state-transition-v2"),
    )
    parser.add_argument("--replicates", type=int, default=10)
    args = parser.parse_args()
    manifest = run_study(args.data, args.output_dir, replicates=args.replicates)
    print(
        f"Completed {manifest['study_title']}: "
        f"{manifest['synthetic_replicates_per_scenario']} replicates per scenario."
    )
    print(f"Dataset SHA-256: {manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
