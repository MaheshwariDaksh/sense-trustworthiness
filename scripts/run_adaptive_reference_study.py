"""Compare fixed and adaptive label-blind sensor-distribution references.

Example:
    python scripts/run_adaptive_reference_study.py \
        --data data/raw/Occupancy_Estimation.csv \
        --output-dir results-adaptive-reference

Only sensor features and timestamps enter monitor fit and score methods. The
script does not use occupancy labels or model predictions for detector inputs,
partition selection, threshold calibration, or synthetic onset selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensor_trust.data import load_dataset
from sensor_trust.drift import LabelBlindDistributionMonitor, derive_recording_block_ids

WINDOW_SIZE = 60
STEP_SIZE = 15
CONSECUTIVE_WINDOWS = 2
CALIBRATION_FRACTION = 0.70
GAP_THRESHOLD_SECONDS = 120.0
REFERENCE_BLOCKS = (1, 2, 3)
CALIBRATION_BLOCK = 5
NATURAL_MONITOR_BLOCK = 6
LIGHT_CHANNELS = ("S1_Light", "S2_Light", "S3_Light")
THRESHOLD_QUANTILES = (0.90, 0.95, 0.99)
UNGUARDED_ADAPTATION_RATE = 0.05
GUARDED_CONFIGS = (
    {"name": "guarded_a0p01_gate0p25", "adaptation_rate": 0.01, "update_gate_fraction": 0.25},
    {"name": "guarded_a0p02_gate0p50", "adaptation_rate": 0.02, "update_gate_fraction": 0.50},
    {"name": "guarded_a0p05_gate0p75", "adaptation_rate": 0.05, "update_gate_fraction": 0.75},
)
SLOW_RAMP_ROWS = 360


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_partitions(
    features: pd.DataFrame,
    timestamps: pd.Series,
    *,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> dict[str, Any]:
    """Select chronological sensor-only partitions using timestamps alone."""
    if not 0.5 <= calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in [0.5, 1)")
    block_ids = derive_recording_block_ids(
        timestamps, gap_threshold_seconds=GAP_THRESHOLD_SECONDS
    )
    if len(block_ids) != len(features):
        raise ValueError("features and timestamps must have equal lengths")

    reference_mask = block_ids.isin(REFERENCE_BLOCKS)
    calibration_mask = block_ids.eq(CALIBRATION_BLOCK)
    natural_mask = block_ids.eq(NATURAL_MONITOR_BLOCK)
    if not reference_mask.any() or not calibration_mask.any() or not natural_mask.any():
        raise ValueError("Dataset is missing one or more required recording blocks")

    reference_X = features.loc[reference_mask].reset_index(drop=True)
    calibration_block_X = features.loc[calibration_mask].reset_index(drop=True)
    calibration_block_time = pd.Series(timestamps).loc[calibration_mask].reset_index(drop=True)
    cut = int(np.floor(calibration_fraction * len(calibration_block_X)))
    calibration_X = calibration_block_X.iloc[:cut].reset_index(drop=True)
    calibration_time = calibration_block_time.iloc[:cut].reset_index(drop=True)
    control_X = calibration_block_X.iloc[cut:].reset_index(drop=True)
    control_time = calibration_block_time.iloc[cut:].reset_index(drop=True)
    natural_X = features.loc[natural_mask].reset_index(drop=True)
    natural_time = pd.Series(timestamps).loc[natural_mask].reset_index(drop=True)

    if len(calibration_X) < WINDOW_SIZE or len(control_X) < WINDOW_SIZE:
        raise ValueError("Calibration and control partitions must each contain a full window")
    return {
        "reference_X": reference_X,
        "calibration_X": calibration_X,
        "calibration_time": calibration_time,
        "control_X": control_X,
        "control_time": control_time,
        "natural_X": natural_X,
        "natural_time": natural_time,
        "block_ids": block_ids,
        "calibration_cut_position": cut,
        "calibration_block_rows": int(len(calibration_block_X)),
    }


def _make_synthetic_scenarios(
    control_X: pd.DataFrame,
    control_time: pd.Series,
    reference_X: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Create fixed-position label-blind shifts on copies of the control stream."""
    scenarios: list[dict[str, Any]] = []
    definitions = (
        {
            "scenario": "slow_ramp_s4_light_4sd",
            "channels": ("S4_Light",),
            "onset_fraction": 0.20,
            "severity_sd": 4.0,
            "ramp_rows": SLOW_RAMP_ROWS,
        },
        {
            "scenario": "abrupt_step_s4_light_3sd",
            "channels": ("S4_Light",),
            "onset_fraction": 0.40,
            "severity_sd": 3.0,
            "ramp_rows": 1,
        },
        {
            "scenario": "slow_ramp_s1_temp_4sd",
            "channels": ("S1_Temp",),
            "onset_fraction": 0.20,
            "severity_sd": 4.0,
            "ramp_rows": SLOW_RAMP_ROWS,
        },
        {
            "scenario": "abrupt_step_s1_temp_4sd",
            "channels": ("S1_Temp",),
            "onset_fraction": 0.40,
            "severity_sd": 4.0,
            "ramp_rows": 1,
        },
    )
    for definition in definitions:
        changed = control_X.copy(deep=True)
        onset = int(np.floor(definition["onset_fraction"] * len(control_X)))
        ramp_rows = int(definition["ramp_rows"])
        ramp_end = min(onset + ramp_rows - 1, len(control_X) - 1)
        ramp_offsets = (
            np.ones(1, dtype=float)
            if ramp_rows == 1
            else np.linspace(0.0, 1.0, ramp_end - onset + 1)
        )
        offsets = np.concatenate([
            ramp_offsets,
            np.ones(len(control_X) - ramp_end - 1),
        ])
        realized: dict[str, float] = {}
        directions: dict[str, str] = {}
        for channel in definition["channels"]:
            training_sd = float(reference_X[channel].std(ddof=0))
            requested = float(definition["severity_sd"] * training_sd)
            # Move away from the reference centre using sensor-only statistics.
            direction = 1.0 if control_X[channel].median() >= reference_X[channel].median() else -1.0
            directions[channel] = "upward" if direction > 0 else "downward"
            raw_values = (
                changed.loc[onset:, channel].to_numpy(dtype=float)
                + direction * requested * offsets
            )
            if channel in {
                "S1_Light", "S2_Light", "S3_Light", "S4_Light",
                "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound", "S5_CO2",
            }:
                raw_values = np.clip(raw_values, 0.0, None)
            changed.loc[onset:, channel] = raw_values
            actual = (
                changed.loc[onset:, channel].to_numpy(dtype=float)
                - control_X.loc[onset:, channel].to_numpy(dtype=float)
            )
            realized[channel] = (
                float(np.max(np.abs(actual)) / training_sd) if training_sd > 0 else np.nan
            )
        scenarios.append({
            "scenario": definition["scenario"],
            "features": changed,
            "timestamps": control_time.copy(),
            "onset_position": onset,
            "onset_timestamp": control_time.iloc[onset].isoformat(),
            "channels": list(definition["channels"]),
            "direction_by_channel": directions,
            "severity_sd": float(definition["severity_sd"]),
            "ramp_rows": ramp_rows,
            "realized_shift_sd_by_channel": realized,
        })
    return scenarios


def _episode_starts(scores: pd.DataFrame) -> np.ndarray:
    sustained = scores["sustained_global_alert"].astype(bool).to_numpy()
    previous = np.concatenate([[False], sustained[:-1]])
    return np.flatnonzero(sustained & ~previous)


def _summarize_scores(
    scores: pd.DataFrame,
    *,
    scenario: str,
    policy: str,
    threshold_quantile: float,
    update_gate_fraction: float | None,
    adaptation_rate: float | None,
    onset_position: int | None = None,
    onset_timestamp: str = "",
    control_status: str = "",
) -> dict[str, Any]:
    starts = _episode_starts(scores)
    alert_end_positions = scores.iloc[starts]["window_end_position"].to_numpy(dtype=int)
    pre_events = alert_end_positions[alert_end_positions < onset_position] if onset_position is not None else np.array([], dtype=int)
    post_events = alert_end_positions[alert_end_positions >= onset_position] if onset_position is not None else np.array([], dtype=int)
    detection_end = int(post_events[0]) if post_events.size else None
    first_timestamp = ""
    if starts.size and "window_end_timestamp" in scores:
        first_timestamp = str(scores.iloc[int(starts[0])]["window_end_timestamp"])
    max_movement = (
        float(scores["max_reference_movement_training_sd"].max())
        if "max_reference_movement_training_sd" in scores else 0.0
    )
    final_movement = (
        float(scores["max_reference_movement_training_sd"].iloc[-1])
        if "max_reference_movement_training_sd" in scores else 0.0
    )
    max_displacement = (
        float(scores["max_reference_displacement_from_initial_training_sd"].max())
        if "max_reference_displacement_from_initial_training_sd" in scores else 0.0
    )
    final_displacement = (
        float(scores["max_reference_displacement_from_initial_training_sd"].iloc[-1])
        if "max_reference_displacement_from_initial_training_sd" in scores else 0.0
    )
    update_count = (
        int(scores["reference_updated_feature_count"].sum())
        if "reference_updated_feature_count" in scores else 0
    )
    return {
        "scenario": scenario,
        "monitor_policy": policy,
        "threshold_quantile": float(threshold_quantile),
        "adaptation_rate": adaptation_rate,
        "update_gate_fraction": update_gate_fraction,
        "control_status": control_status,
        "window_count": int(len(scores)),
        "raw_alert_windows": int(scores["raw_global_alert"].sum()),
        "sustained_alert_windows": int(scores["sustained_global_alert"].sum()),
        "sustained_alert_episodes": int(len(starts)),
        "sustained_alert_episodes_per_100_windows": float(100.0 * len(starts) / len(scores)),
        "raw_alert_window_rate": float(scores["raw_global_alert"].mean()),
        "sustained_alert_window_rate": float(scores["sustained_global_alert"].mean()),
        "max_global_score": float(scores["global_score"].max()),
        "global_threshold": float(scores["global_threshold"].iloc[0]),
        "first_alert_timestamp": first_timestamp,
        "onset_position": onset_position,
        "onset_timestamp": onset_timestamp,
        "pre_onset_alert_episodes": int(len(pre_events)),
        "detected_after_onset": bool(post_events.size),
        "detection_delay_rows": (
            int(detection_end - onset_position) if detection_end is not None else np.nan
        ),
        "detection_delay_seconds": (
            float((pd.Timestamp(scores.loc[scores["window_end_position"].eq(detection_end), "window_end_timestamp"].iloc[0])
                         - pd.Timestamp(onset_timestamp)).total_seconds())
            if detection_end is not None and onset_timestamp and "window_end_timestamp" in scores
            else np.nan
        ),
        "reference_update_feature_steps": update_count,
        "max_incremental_reference_movement_training_sd": max_movement,
        "final_incremental_reference_movement_training_sd": final_movement,
        "max_reference_displacement_from_initial_training_sd": max_displacement,
        "final_reference_displacement_from_initial_training_sd": final_displacement,
    }


def _score_all_policies(
    monitor: LabelBlindDistributionMonitor,
    features: pd.DataFrame,
    timestamps: pd.Series,
    *,
    scenario: str,
    threshold_quantile: float,
    onset_position: int | None = None,
    onset_timestamp: str = "",
    control_status: str = "",
    include_adaptive: bool = True,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    scores_list: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    policy_functions: list[tuple[str, Any, float | None, float | None]] = [
        ("fixed", lambda: monitor.score(features, timestamps=timestamps), 0.0, 0.0),
    ]
    if include_adaptive:
        for config in GUARDED_CONFIGS:
            rate = float(config["adaptation_rate"])
            gate = float(config["update_gate_fraction"])
            policy_functions.append((
                str(config["name"]),
                lambda rate=rate, gate=gate: monitor.score_adaptive(
                    features, timestamps=timestamps, adaptation_rate=rate,
                    update_gate_fraction=gate, update_policy="guarded",
                ),
                rate,
                gate,
            ))
        policy_functions.append((
            "unguarded_a0p05",
            lambda: monitor.score_adaptive(
                features, timestamps=timestamps, adaptation_rate=UNGUARDED_ADAPTATION_RATE,
                update_gate_fraction=0.75, update_policy="unguarded",
            ),
            UNGUARDED_ADAPTATION_RATE,
            1.0,
        ))
    for policy, scorer, rate, gate in policy_functions:
        scores = scorer()
        if "reference_updated_features" not in scores:
            scores["reference_updated_features"] = ""
            scores["reference_updated_feature_count"] = 0
            scores["new_observations_used"] = 0
            scores["max_reference_movement_training_sd"] = 0.0
            scores["max_reference_displacement_from_initial_training_sd"] = 0.0
        scores.insert(0, "monitor_policy", policy)
        scores.insert(0, "threshold_quantile", float(threshold_quantile))
        scores.insert(0, "scenario", scenario)
        scores["adaptation_rate"] = rate
        scores["update_gate_fraction"] = gate
        scores_list.append(scores)
        summaries.append(_summarize_scores(
            scores,
            scenario=scenario,
            policy=policy,
            threshold_quantile=threshold_quantile,
            update_gate_fraction=gate,
            adaptation_rate=rate,
            onset_position=onset_position,
            onset_timestamp=onset_timestamp,
            control_status=control_status,
        ))
    return scores_list, summaries


def _make_figures(summary: pd.DataFrame, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    policy_order = [
        "fixed",
        "guarded_a0p01_gate0p25",
        "guarded_a0p02_gate0p50",
        "guarded_a0p05_gate0p75",
        "unguarded_a0p05",
    ]
    policy_labels = [
        "Fixed",
        "Guarded α=.01 / gate=.25",
        "Guarded α=.02 / gate=.50",
        "Guarded α=.05 / gate=.75",
        "Unguarded α=.05",
    ]
    control = summary.loc[summary["scenario"].isin(["clean_control_suffix", "natural_block6"])].copy()

    # False-alarm threshold sensitivity is shown for the frozen monitor at all
    # three quantiles; adaptive policy comparisons are separately shown at Q95.
    fixed = control.loc[control["monitor_policy"].eq("fixed")]
    quantile_labels = [f"Q{int(q * 100)}" for q in THRESHOLD_QUANTILES]
    x = np.arange(len(THRESHOLD_QUANTILES))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for index, (scenario, label) in enumerate((
        ("clean_control_suffix", "Unmodified control suffix"),
        ("natural_block6", "Natural block 6 (unknown ground truth)"),
    )):
        values = []
        for quantile in THRESHOLD_QUANTILES:
            row = fixed.loc[
                fixed["scenario"].eq(scenario)
                & fixed["threshold_quantile"].eq(quantile)
            ]
            values.append(float(row["sustained_alert_episodes_per_100_windows"].iloc[0]))
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=label)
        for bar, value in zip(bars, values, strict=True):
            if value == 0:
                ax.text(bar.get_x() + bar.get_width() / 2, 0.008, "0", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(bottom=0, top=max(0.10, float(fixed["sustained_alert_episodes_per_100_windows"].max()) * 1.25))
    ax.set_xticks(x, quantile_labels)
    ax.set_ylabel("Sustained alert episodes per 100 windows")
    ax.set_title("Observed alert activity by fixed-monitor threshold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "fixed_threshold_control_alert_rates.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(path.name)

    q95_control = control.loc[control["threshold_quantile"].eq(0.95)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    x = np.arange(2)
    width = 0.15
    for index, (policy, label) in enumerate(zip(policy_order, policy_labels, strict=True)):
        values = []
        for scenario in ("clean_control_suffix", "natural_block6"):
            row = q95_control.loc[
                q95_control["scenario"].eq(scenario)
                & q95_control["monitor_policy"].eq(policy)
            ]
            values.append(float(row["sustained_alert_episodes_per_100_windows"].iloc[0]))
        bars = ax.bar(x + (index - 2) * width, values, width, label=label)
        for bar, value in zip(bars, values, strict=True):
            if value == 0:
                ax.text(bar.get_x() + bar.get_width() / 2, 0.008, "0", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_ylim(bottom=0, top=max(0.10, float(q95_control["sustained_alert_episodes_per_100_windows"].max()) * 1.25))
    ax.set_xticks(x, ["Unmodified control suffix", "Natural block 6"])
    ax.set_ylabel("Sustained alert episodes per 100 windows")
    ax.set_title("Observed alert activity by reference policy (Q95)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "q95_control_policy_alert_rates.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(path.name)

    scenarios = [
        "slow_ramp_s4_light_4sd",
        "abrupt_step_s4_light_3sd",
        "slow_ramp_s1_temp_4sd",
        "abrupt_step_s1_temp_4sd",
    ]
    plot_data = summary.loc[
        summary["scenario"].isin(scenarios) & summary["threshold_quantile"].eq(0.95)
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(scenarios))
    for index, (policy, label) in enumerate(zip(policy_order, policy_labels, strict=True)):
        values = []
        for scenario in scenarios:
            row = plot_data.loc[
                plot_data["scenario"].eq(scenario) & plot_data["monitor_policy"].eq(policy)
            ]
            values.append(float(row["sustained_alert_episodes"].iloc[0]))
        ax.bar(x + (index - 2) * width, values, width, label=label)
    ax.set_xticks(x, ["Slow S4 light ramp", "Abrupt S4 light step", "Slow S1 temperature ramp", "Abrupt S1 temperature step"])
    ax.set_ylabel("Sustained alert episodes")
    ax.set_title("Adaptive-reference response to synthetic shifts (Q95)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "synthetic_alert_episodes_q95.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(path.name)

    fig, ax = plt.subplots(figsize=(13, 6))
    for policy, label in zip(policy_order, policy_labels, strict=True):
        subset = plot_data.loc[plot_data["monitor_policy"].eq(policy)].set_index("scenario").reindex(scenarios)
        ax.plot(
            x,
            subset["final_reference_displacement_from_initial_training_sd"].to_numpy(dtype=float),
            marker="o",
            label=label,
        )
    ax.set_xticks(x, ["Slow S4 light ramp", "Abrupt S4 light step", "Slow S1 temperature ramp", "Abrupt S1 temperature step"])
    ax.set_ylabel("Final max displacement from initial reference (training SD)")
    ax.set_title("Cumulative reference displacement by policy (Q95)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = output_dir / "reference_movement_q95.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(path.name)
    return paths


def run_study(data_path: Path, output_dir: Path) -> dict[str, Any]:
    bundle = load_dataset(data_path)
    partitions = _select_partitions(bundle.features, bundle.timestamps)
    reference_X = partitions["reference_X"]
    calibration_X = partitions["calibration_X"]
    control_X = partitions["control_X"]
    control_time = partitions["control_time"]
    natural_X = partitions["natural_X"]
    natural_time = partitions["natural_time"]

    control_streams: list[dict[str, Any]] = [
        {
            "scenario": "clean_control_suffix",
            "features": control_X,
            "timestamps": control_time,
            "onset_position": None,
            "onset_timestamp": "",
            "control_status": "unmodified_chronological_control_candidate_not_verified_fault_free",
        },
        {
            "scenario": "natural_block6",
            "features": natural_X,
            "timestamps": natural_time,
            "onset_position": None,
            "onset_timestamp": "",
            "control_status": "natural_stream_ground_truth_unknown_not_a_false_alarm_denominator",
        },
    ]
    synthetic_streams = [
        {
            **scenario,
            "control_status": "synthetic_label_blind_intervention_on_control_suffix",
        }
        for scenario in _make_synthetic_scenarios(control_X, control_time, reference_X)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    all_scores: list[pd.DataFrame] = []
    all_summaries: list[dict[str, Any]] = []
    threshold_frames: list[pd.DataFrame] = []
    calibration_counts: dict[str, int] = {}

    for quantile in THRESHOLD_QUANTILES:
        print(f"[adaptive-study] calibrating Q{int(quantile * 100)}", flush=True)
        monitor = LabelBlindDistributionMonitor(
            window_size=WINDOW_SIZE,
            step_size=STEP_SIZE,
            threshold_quantile=quantile,
            consecutive_windows=CONSECUTIVE_WINDOWS,
        ).fit(reference_X, calibration_X)
        calibration_counts[str(quantile)] = int(len(monitor.calibration_scores_))
        thresholds = monitor.thresholds_frame()
        threshold_frames.append(thresholds)
        # Compare alert-threshold quantiles on untouched streams. Run the more
        # expensive synthetic sensitivity grid only at the pre-specified Q95.
        streams_for_quantile = list(control_streams)
        if np.isclose(quantile, 0.95):
            streams_for_quantile.extend(synthetic_streams)
        for stream in streams_for_quantile:
            scores_list, summaries = _score_all_policies(
                monitor,
                stream["features"],
                stream["timestamps"],
                scenario=stream["scenario"],
                threshold_quantile=quantile,
                onset_position=stream.get("onset_position"),
                onset_timestamp=stream.get("onset_timestamp", ""),
                control_status=stream["control_status"],
                include_adaptive=bool(np.isclose(quantile, 0.95)),
            )
            all_scores.extend(scores_list)
            all_summaries.extend(summaries)
            print(
                f"[adaptive-study] completed {stream['scenario']} at Q{int(quantile * 100)}",
                flush=True,
            )

    print("[adaptive-study] writing result tables and figures", flush=True)
    scores_frame = pd.concat(all_scores, ignore_index=True)
    summary_frame = pd.DataFrame(all_summaries)
    thresholds_frame = pd.concat(threshold_frames, ignore_index=True)
    control_frame = summary_frame.loc[
        summary_frame["scenario"].isin(["clean_control_suffix", "natural_block6"])
    ].copy()

    scores_path = output_dir / "window_scores.csv"
    summary_path = output_dir / "scenario_summary.csv"
    thresholds_path = output_dir / "thresholds.csv"
    control_path = output_dir / "control_alert_rates.csv"
    scores_frame.to_csv(scores_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    thresholds_frame.to_csv(thresholds_path, index=False)
    control_frame.to_csv(control_path, index=False)
    figure_names = _make_figures(summary_frame, output_dir / "figures")

    block_ids = partitions["block_ids"]
    manifest = {
        "protocol": "docs/research/adaptive-reference-protocol.md",
        "protocol_version": "2.0-adaptive-reference-comparison",
        "dataset": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(data_path),
        "detector_information_boundary": {
            "fit_inputs": ["reference sensor features", "calibration-prefix sensor features"],
            "score_inputs": ["monitoring sensor features", "timestamps"],
            "occupancy_labels_passed_to_detector": False,
            "model_predictions_passed_to_detector": False,
        },
        "partitions": {
            "block_derivation": "timestamps only; new block after gap > 120 seconds",
            "reference_blocks": list(REFERENCE_BLOCKS),
            "calibration_block": CALIBRATION_BLOCK,
            "calibration_fraction": CALIBRATION_FRACTION,
            "calibration_rows": int(len(calibration_X)),
            "control_suffix_rows": int(len(control_X)),
            "natural_monitor_block": NATURAL_MONITOR_BLOCK,
            "block_counts": {str(key): int(value) for key, value in block_ids.value_counts().sort_index().items()},
        },
        "fixed_monitor": {
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "persistence_consecutive_windows": CONSECUTIVE_WINDOWS,
            "threshold_quantiles": list(THRESHOLD_QUANTILES),
            "synthetic_sensitivity_threshold_quantile": 0.95,
            "calibration_window_counts": calibration_counts,
            "global_score": "maximum per-feature Wasserstein distance normalized by reference SD",
        },
        "adaptive_policies": {
            "guarded_sensitivity_grid": [
                {
                    "name": config["name"],
                    "adaptation_rate": config["adaptation_rate"],
                    "update_gate_fraction_of_feature_threshold": config["update_gate_fraction"],
                    "update_rule": "update a feature only when its pre-update score is <= gate fraction x its calibrated feature threshold",
                }
                for config in GUARDED_CONFIGS
            ],
            "unguarded_negative_control": {
                "adaptation_rate": UNGUARDED_ADAPTATION_RATE,
                "update_rule": "update every sufficiently observed feature after each scored window",
                "purpose": "illustrate risk of absorbing persistent distribution shifts",
            },
            "reference_update": "EWMA blend of empirical quantiles; initial update uses first complete window, later updates use only newly arrived rows",
            "movement_metric": "per-window incremental normalized Wasserstein distance; exactly zero for any window without an accepted feature update",
            "cumulative_displacement_metric": "normalized Wasserstein distance from the initial reference to the current reference; can remain nonzero in windows with no new update",
        },
        "synthetic_scenarios": [
            {
                "scenario": stream["scenario"],
                "channels": stream.get("channels", []),
                "onset_position": stream.get("onset_position"),
                "onset_timestamp": stream.get("onset_timestamp", ""),
                "severity_training_sd": stream.get("severity_sd"),
                "ramp_rows": stream.get("ramp_rows"),
                "realized_shift_sd_by_channel": stream.get("realized_shift_sd_by_channel", {}),
            }
            for stream in synthetic_streams
        ],
        "limitations": [
            "The unmodified block-5 suffix is a candidate control stream, not a verified fault-free period.",
            "Block 6 is natural data with unknown fault ground truth; alert activity is descriptive, not a false-positive rate.",
            "Thresholds are empirical quantiles of overlapping calibration windows; overlap induces dependence and does not provide a formal deployment guarantee.",
            "Synthetic slow ramps and abrupt shifts are scenario shapes, not labelled benign changes or real sensor faults.",
            "Adaptive updates can absorb genuine faults; fewer alerts alone are not evidence of safer monitoring.",
            "Only one room and one dataset are studied; this is not cross-building validation.",
        ],
        "outputs": [
            scores_path.name, summary_path.name, thresholds_path.name, control_path.name,
            *[f"figures/{name}" for name in figure_names],
        ],
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "window_score_rows": int(len(scores_frame)),
        "scenario_summary_rows": int(len(summary_frame)),
        "control_rows": int(len(control_frame)),
        "global_thresholds": {
            str(q): float(thresholds_frame.loc[
                thresholds_frame["threshold_quantile"].eq(q), "global_threshold"
            ].iloc[0]) for q in THRESHOLD_QUANTILES
        },
        "outputs": [str(path) for path in (
            manifest_path, scores_path, summary_path, thresholds_path, control_path
        )],
        "figures": figure_names,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/Occupancy_Estimation.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results-adaptive-reference"))
    args = parser.parse_args()
    result = run_study(args.data, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
