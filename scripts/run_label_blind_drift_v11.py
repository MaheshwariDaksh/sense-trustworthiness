"""Run the supplementary v1.1 label-blind drift-sensitivity benchmark.

Protocol: docs/research/label-blind-drift-protocol-v1.1.md

Example:
    python scripts/run_label_blind_drift_v11.py \
        --data data/raw/Occupancy_Estimation.csv \
        --output-dir results-label-blind-drift-v11

Only sensor features and timestamps enter the detector. Occupancy labels are used
only in separate post-hoc window-alignment CSVs after detector scores are frozen.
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
from sensor_trust.drift import (
    LabelBlindDistributionMonitor,
    derive_recording_block_ids,
    sustained_alert_mask,
)
from sensor_trust.faults import inject_ramp_drift

WINDOW_SIZE = 60
STEP_SIZE = 15
THRESHOLD_QUANTILE = 0.95
CONSECUTIVE_WINDOWS = 2
CALIBRATION_FRACTION = 0.70
GAP_THRESHOLD_SECONDS = 120.0
REFERENCE_BLOCKS = (1, 2, 3)
CALIBRATION_BLOCK = 5
NATURAL_MONITOR_BLOCK = 6
LIGHT_CHANNELS = ("S1_Light", "S2_Light", "S3_Light")
INTERVENTIONS = {
    "S1_Light": ("S1_Light",),
    "S2_Light": ("S2_Light",),
    "S3_Light": ("S3_Light",),
    "all_three_light_channels": LIGHT_CHANNELS,
}
DIRECTIONS = ("downward", "upward")
SEVERITIES = (0.5, 1.0, 2.0)
ONSET_FRACTIONS = (0.25, 0.50, 0.75)
RAMP_DURATION_ROWS = 120


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_scenarios(
    control_X: pd.DataFrame,
    control_time: pd.Series,
    training_X: pd.DataFrame,
) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = [{
        "scenario": "clean_control_suffix",
        "stream": "block5_control_suffix",
        "direction": "none",
        "intervention": "none",
        "severity_training_sd": 0.0,
        "onset_fraction": np.nan,
        "onset_position": np.nan,
        "onset_timestamp": "",
        "features": control_X.copy(deep=True),
        "realized": {},
    }]
    for direction in DIRECTIONS:
        sign = -1.0 if direction == "downward" else 1.0
        for intervention, columns in INTERVENTIONS.items():
            for severity in SEVERITIES:
                for onset_fraction in ONSET_FRACTIONS:
                    start = int(np.floor(onset_fraction * len(control_X)))
                    ramp_end = min(start + RAMP_DURATION_ROWS - 1, len(control_X) - 1)
                    if ramp_end <= start:
                        raise ValueError("Control suffix is too short for the pre-specified ramp")
                    changed = control_X.copy(deep=True)
                    realized: dict[str, dict[str, float | int]] = {}
                    for column in columns:
                        training_sd = float(training_X[column].std(ddof=0))
                        shift = sign * severity * training_sd
                        changed = inject_ramp_drift(
                            changed,
                            column=column,
                            start=start,
                            max_shift=shift,
                            lower_bound=0.0 if direction == "downward" else None,
                            ramp_end=ramp_end,
                        )
                        offsets = np.concatenate([
                            np.linspace(0.0, shift, ramp_end - start + 1),
                            np.full(len(control_X) - ramp_end - 1, shift, dtype=float),
                        ])
                        raw_requested = (
                            control_X[column].iloc[start:].to_numpy(dtype=float) + offsets
                        )
                        actual_delta = (
                            changed[column].iloc[start:].to_numpy(dtype=float)
                            - control_X[column].iloc[start:].to_numpy(dtype=float)
                        )
                        realized[column] = {
                            "requested_shift_training_sd": float(severity),
                            "max_realized_shift_training_sd": float(
                                np.max(np.abs(actual_delta)) / training_sd
                            ) if training_sd > 0 else np.nan,
                            "mean_realized_shift_training_sd": float(
                                np.mean(np.abs(actual_delta)) / training_sd
                            ) if training_sd > 0 else np.nan,
                            "clipped_cells": int(np.count_nonzero(raw_requested < 0.0))
                            if direction == "downward" else 0,
                            "affected_cells": int(np.count_nonzero(np.abs(actual_delta) > 1e-12)),
                        }
                    name = (
                        f"{direction}__{intervention}__{severity:g}sd__"
                        f"onset_{int(onset_fraction * 100)}pct"
                    )
                    scenarios.append({
                        "scenario": name,
                        "stream": "block5_control_suffix",
                        "direction": direction,
                        "intervention": intervention,
                        "severity_training_sd": severity,
                        "onset_fraction": onset_fraction,
                        "onset_position": start,
                        "onset_timestamp": control_time.iloc[start].isoformat(),
                        "features": changed,
                        "realized": realized,
                    })
    return scenarios


def _score_summary(
    *,
    scenario_name: str,
    stream_name: str,
    direction: str,
    intervention: str,
    severity: float,
    onset_fraction: float,
    onset_position: float,
    onset_timestamp: str,
    scores: pd.DataFrame,
    realized: dict[str, dict[str, float | int]],
) -> dict[str, Any]:
    sustained = scores["sustained_global_alert"].astype(bool)
    light_sustained = scores["sustained_light_group_alert"].astype(bool)
    pre_alerts = sustained & scores["window_end_position"].lt(int(onset_position)) if pd.notna(onset_position) else pd.Series(False, index=scores.index)
    post_alerts = sustained & scores["window_end_position"].ge(int(onset_position)) if pd.notna(onset_position) else pd.Series(False, index=scores.index)
    first_all = scores.loc[sustained].head(1)
    first_post = scores.loc[post_alerts].head(1)
    light_pre_alerts = light_sustained & scores["window_end_position"].lt(int(onset_position)) if pd.notna(onset_position) else pd.Series(False, index=scores.index)
    light_post_alerts = light_sustained & scores["window_end_position"].ge(int(onset_position)) if pd.notna(onset_position) else pd.Series(False, index=scores.index)
    first_light_all = scores.loc[light_sustained].head(1)
    first_light_post = scores.loc[light_post_alerts].head(1)
    out: dict[str, Any] = {
        "scenario": scenario_name,
        "stream": stream_name,
        "direction": direction,
        "intervention": intervention,
        "severity_training_sd": severity,
        "onset_fraction": onset_fraction,
        "onset_position": onset_position,
        "onset_timestamp": onset_timestamp,
        "window_count": int(len(scores)),
        "raw_alert_windows": int(scores["raw_global_alert"].sum()),
        "sustained_alert_windows": int(sustained.sum()),
        "sustained_alert_window_rate": float(sustained.mean()),
        "max_global_score": float(scores["global_score"].max()),
        "global_threshold": float(scores["global_threshold"].iloc[0]),
        "first_sustained_alert_timestamp": (
            first_all["window_end_timestamp"].iloc[0] if not first_all.empty else ""
        ),
        "pre_onset_sustained_alert": bool(pre_alerts.any()),
        "detected_after_onset": bool(first_post.shape[0]),
        "detection_delay_rows": np.nan,
        "detection_delay_seconds": np.nan,
        "channels_with_any_calibrated_exceedance": "",
        "light_group_threshold": float(scores["light_group_threshold"].iloc[0]),
        "light_group_max_score": float(scores["light_group_score"].max()),
        "light_group_raw_alert_windows": int(scores["raw_light_group_alert"].sum()),
        "light_group_sustained_alert_windows": int(light_sustained.sum()),
        "light_group_pre_onset_alert": bool(light_pre_alerts.any()),
        "light_group_detected_after_onset": bool(first_light_post.shape[0]),
        "light_group_first_sustained_alert_timestamp": (
            first_light_all["window_end_timestamp"].iloc[0] if not first_light_all.empty else ""
        ),
        "light_group_detection_delay_rows": np.nan,
        "light_group_detection_delay_seconds": np.nan,
    }
    channel_alert_columns = [col for col in scores if col.startswith("channel_alert__")]
    triggered_channels = [
        col.removeprefix("channel_alert__") for col in channel_alert_columns if scores[col].any()
    ]
    out["channels_with_any_calibrated_exceedance"] = ",".join(triggered_channels)
    if not first_post.empty:
        first = first_post.iloc[0]
        out["detection_delay_rows"] = int(first["window_end_position"] - int(onset_position))
        out["detection_delay_seconds"] = float(
            (pd.Timestamp(first["window_end_timestamp"]) - pd.Timestamp(onset_timestamp)).total_seconds()
        )
    if not first_light_post.empty:
        first_light = first_light_post.iloc[0]
        out["light_group_detection_delay_rows"] = int(
            first_light["window_end_position"] - int(onset_position)
        )
        out["light_group_detection_delay_seconds"] = float(
            (pd.Timestamp(first_light["window_end_timestamp"]) - pd.Timestamp(onset_timestamp)).total_seconds()
        )
    flattened = list(realized.values())
    out["max_realized_shift_training_sd"] = max(
        (float(row["max_realized_shift_training_sd"]) for row in flattened), default=0.0
    )
    out["mean_realized_shift_training_sd"] = float(np.mean([
        row["mean_realized_shift_training_sd"] for row in flattened
    ])) if flattened else 0.0
    out["clipped_cells"] = int(sum(row["clipped_cells"] for row in flattened))
    out["affected_cells"] = int(sum(row["affected_cells"] for row in flattened))
    return out


def _posthoc_label_audit(
    scores: pd.DataFrame,
    labels: pd.Series,
) -> pd.DataFrame:
    """Create a separate label-alignment file after the detector is finished."""
    values = labels.reset_index(drop=True).to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for row in scores.itertuples(index=False):
        start, end = int(row.window_start_position), int(row.window_end_position) + 1
        shares = pd.Series(values[start:end]).value_counts(normalize=True)
        rows.append({
            "window_index": int(row.window_index),
            "window_start_position": start,
            "window_end_position": end - 1,
            "window_end_timestamp": row.window_end_timestamp,
            "global_score": float(row.global_score),
            "raw_global_alert": bool(row.raw_global_alert),
            "sustained_global_alert": bool(row.sustained_global_alert),
            **{f"class_{label}_share": float(shares.get(label, 0.0)) for label in range(4)},
        })
    return pd.DataFrame(rows)


def _add_stream_scores(
    monitor: LabelBlindDistributionMonitor,
    features: pd.DataFrame,
    timestamps: pd.Series,
    *,
    scenario_name: str,
    stream_name: str,
    direction: str,
    intervention: str,
    severity: float,
    onset_fraction: float,
    light_group_threshold: float,
) -> pd.DataFrame:
    scores = monitor.score(features, timestamps=timestamps)
    light_group_columns = [f"score__{column}" for column in LIGHT_CHANNELS]
    scores["light_group_score"] = scores[light_group_columns].max(axis=1)
    scores["light_group_threshold"] = light_group_threshold
    light_raw = scores["light_group_score"].gt(light_group_threshold).to_numpy(dtype=bool)
    scores["raw_light_group_alert"] = light_raw
    scores["sustained_light_group_alert"] = sustained_alert_mask(
        light_raw, CONSECUTIVE_WINDOWS
    )
    scores.insert(0, "scenario", scenario_name)
    scores.insert(1, "stream", stream_name)
    scores.insert(2, "direction", direction)
    scores.insert(3, "intervention", intervention)
    scores.insert(4, "severity_training_sd", severity)
    scores.insert(5, "onset_fraction", onset_fraction)
    return scores


def _plot_natural_stream(scores: pd.DataFrame, threshold: float, output: Path) -> None:
    times = pd.to_datetime(scores["window_end_timestamp"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(times, scores["global_score"], label="Global max sensor-shift score", linewidth=1.5)
    ax.axhline(threshold, linestyle="--", label="Calibration threshold", linewidth=1.4)
    alerted = scores["sustained_global_alert"].astype(bool)
    if alerted.any():
        ax.scatter(times[alerted], scores.loc[alerted, "global_score"], s=24, label="Sustained alert")
    ax.set_title("Natural block-6 monitoring stream — labels not supplied to detector")
    ax.set_ylabel("Max normalized Wasserstein distance")
    ax.set_xlabel("Window end timestamp")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_detection_rates(summary: pd.DataFrame, output: Path) -> None:
    synthetic = summary.loc[summary["direction"].isin(DIRECTIONS)]
    grouped = synthetic.groupby(
        ["direction", "intervention", "severity_training_sd"], as_index=False
    ).agg(
        global_post_onset_detection_rate=("detected_after_onset", "mean"),
        light_group_post_onset_detection_rate=("light_group_detected_after_onset", "mean"),
        light_group_pre_onset_alert_rate=("light_group_pre_onset_alert", "mean"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, intervention in zip(axes.flat, INTERVENTIONS, strict=True):
        subset = grouped.loc[grouped["intervention"] == intervention]
        for direction in DIRECTIONS:
            direction_data = subset.loc[subset["direction"] == direction].sort_values("severity_training_sd")
            ax.plot(
                direction_data["severity_training_sd"],
                direction_data["global_post_onset_detection_rate"],
                marker="o",
                label=f"{direction} — all-sensor global",
            )
            ax.plot(
                direction_data["severity_training_sd"],
                direction_data["light_group_post_onset_detection_rate"],
                marker="s",
                label=f"{direction} — light-group post-onset",
            )
            ax.plot(
                direction_data["severity_training_sd"],
                direction_data["light_group_pre_onset_alert_rate"],
                marker="x",
                linestyle="--",
                label=f"{direction} — light-group pre-onset",
            )
        ax.set_title(intervention.replace("_", " "))
        ax.set_xticks([0.5, 1.0, 2.0], ["0.5 SD", "1 SD", "2 SD"])
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", alpha=0.25)
    axes[1, 0].set_xlabel("Requested shift magnitude")
    axes[1, 1].set_xlabel("Requested shift magnitude")
    axes[0, 0].set_ylabel("Scenario proportion")
    axes[1, 0].set_ylabel("Scenario proportion")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Supplementary label-blind detector sensitivity on block-5 control suffix")
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(data_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    bundle = load_dataset(data_path)
    block_ids = derive_recording_block_ids(
        bundle.timestamps, gap_threshold_seconds=GAP_THRESHOLD_SECONDS
    )
    reference_mask = block_ids.isin(REFERENCE_BLOCKS)
    block5_positions = np.flatnonzero(block_ids.eq(CALIBRATION_BLOCK).to_numpy())
    natural_mask = block_ids.eq(NATURAL_MONITOR_BLOCK)
    if not reference_mask.any() or len(block5_positions) < WINDOW_SIZE * 3 or not natural_mask.any():
        raise ValueError("Dataset does not contain the required reference, block-5 or block-6 rows")

    split_position = int(np.floor(CALIBRATION_FRACTION * len(block5_positions)))
    calibration_positions = block5_positions[:split_position]
    control_positions = block5_positions[split_position:]
    if len(control_positions) < WINDOW_SIZE:
        raise ValueError("Block-5 control suffix is too short for one monitoring window")

    reference_X = bundle.features.loc[reference_mask].reset_index(drop=True)
    calibration_X = bundle.features.iloc[calibration_positions].reset_index(drop=True)
    control_X = bundle.features.iloc[control_positions].reset_index(drop=True)
    control_time = bundle.timestamps.iloc[control_positions].reset_index(drop=True)
    natural_X = bundle.features.loc[natural_mask].reset_index(drop=True)
    natural_time = bundle.timestamps.loc[natural_mask].reset_index(drop=True)
    training_X = bundle.features.loc[block_ids.isin((1, 2, 3, 4, 5))].reset_index(drop=True)

    monitor = LabelBlindDistributionMonitor(
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        threshold_quantile=THRESHOLD_QUANTILE,
        consecutive_windows=CONSECUTIVE_WINDOWS,
    ).fit(reference_X, calibration_X)
    monitor.calibration_scores_.to_csv(output_dir / "calibration_prefix_window_scores.csv", index=False)
    light_calibration_scores = monitor.calibration_scores_[
        [f"score__{column}" for column in LIGHT_CHANNELS]
    ].max(axis=1).to_numpy(dtype=float)
    light_group_threshold = float(np.quantile(
        light_calibration_scores, THRESHOLD_QUANTILE, method="higher"
    ))
    threshold_frame = monitor.thresholds_frame()
    threshold_frame = pd.concat([threshold_frame, pd.DataFrame([{
        "feature": "LIGHT_GROUP_MAX(S1_Light,S2_Light,S3_Light)",
        "reference_scale": np.nan,
        "feature_threshold": light_group_threshold,
        "global_threshold": float(monitor.global_threshold_),
        "threshold_quantile": THRESHOLD_QUANTILE,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "consecutive_windows": CONSECUTIVE_WINDOWS,
    }])], ignore_index=True)
    threshold_frame.to_csv(output_dir / "sensor_thresholds.csv", index=False)

    clean_control_scores = _add_stream_scores(
        monitor, control_X, control_time,
        scenario_name="clean_control_suffix", stream_name="block5_control_suffix",
        direction="none", intervention="none", severity=0.0, onset_fraction=np.nan,
        light_group_threshold=light_group_threshold,
    )
    natural_scores = _add_stream_scores(
        monitor, natural_X, natural_time,
        scenario_name="natural_block6", stream_name="block6_natural_monitor",
        direction="none", intervention="none", severity=0.0, onset_fraction=np.nan,
        light_group_threshold=light_group_threshold,
    )
    all_score_frames = [clean_control_scores, natural_scores]
    summary_rows: list[dict[str, Any]] = []
    summary_rows.append(_score_summary(
        scenario_name="clean_control_suffix", stream_name="block5_control_suffix",
        direction="none", intervention="none", severity=0.0, onset_fraction=np.nan,
        onset_position=np.nan, onset_timestamp="", scores=clean_control_scores, realized={},
    ))
    summary_rows.append(_score_summary(
        scenario_name="natural_block6", stream_name="block6_natural_monitor",
        direction="none", intervention="none", severity=0.0, onset_fraction=np.nan,
        onset_position=np.nan, onset_timestamp="", scores=natural_scores, realized={},
    ))

    scenarios = _make_scenarios(control_X, control_time, training_X)
    for scenario in scenarios[1:]:
        scores = _add_stream_scores(
            monitor,
            scenario["features"],
            control_time,
            scenario_name=scenario["scenario"],
            stream_name=scenario["stream"],
            direction=scenario["direction"],
            intervention=scenario["intervention"],
            severity=scenario["severity_training_sd"],
            onset_fraction=scenario["onset_fraction"],
            light_group_threshold=light_group_threshold,
        )
        all_score_frames.append(scores)
        summary_rows.append(_score_summary(
            scenario_name=scenario["scenario"],
            stream_name=scenario["stream"],
            direction=scenario["direction"],
            intervention=scenario["intervention"],
            severity=scenario["severity_training_sd"],
            onset_fraction=scenario["onset_fraction"],
            onset_position=scenario["onset_position"],
            onset_timestamp=scenario["onset_timestamp"],
            scores=scores,
            realized=scenario["realized"],
        ))

    scores_frame = pd.concat(all_score_frames, ignore_index=True)
    scores_frame.to_csv(output_dir / "monitoring_window_scores.csv", index=False)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_dir / "scenario_detection_summary.csv", index=False)

    # Only after the monitor has generated all scores, create separate label audits.
    block5_labels = bundle.target.iloc[control_positions].reset_index(drop=True)
    block6_labels = bundle.target.loc[natural_mask].reset_index(drop=True)
    clean_control_audit = _posthoc_label_audit(clean_control_scores, block5_labels)
    clean_control_audit.insert(0, "stream", "block5_control_suffix")
    natural_audit = _posthoc_label_audit(natural_scores, block6_labels)
    natural_audit.insert(0, "stream", "block6_natural_monitor")
    pd.concat([clean_control_audit, natural_audit], ignore_index=True).to_csv(
        output_dir / "window_label_audit_POSTHOC.csv", index=False
    )

    _plot_natural_stream(
        natural_scores, monitor.global_threshold_, figures / "natural_block6_scores.png"
    )
    _plot_detection_rates(
        summary_frame, figures / "synthetic_detection_sensitivity.png"
    )

    manifest = {
        "protocol": "docs/research/label-blind-drift-protocol-v1.1.md",
        "protocol_version": "1.1-supplementary",
        "reason_for_supplement": (
            "Protocol v1 showed that downward injections at 25-75% of block 6 were largely clipped "
            "because the light readings were already at zero. The v1 results are retained unchanged."
        ),
        "dataset": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(data_path),
        "blocks": {
            "derivation": "timestamps only, gap > 120 seconds",
            "reference_blocks": list(REFERENCE_BLOCKS),
            "block5_calibration_fraction": CALIBRATION_FRACTION,
            "block5_calibration_rows": int(len(calibration_X)),
            "block5_control_suffix_rows": int(len(control_X)),
            "natural_monitor_block": NATURAL_MONITOR_BLOCK,
            "excluded_block4_reason": "3 observations; too short for a full rolling window",
            "block8": "excluded; already inspected in prior work",
        },
        "detector_information_boundary": {
            "fit_inputs": ["reference sensor features", "calibration-prefix sensor features"],
            "score_inputs": ["monitoring sensor features", "timestamps"],
            "labels_passed_to_fit_or_score": False,
            "model_predictions_passed_to_fit_or_score": False,
            "label_alignment_output": "window_label_audit_POSTHOC.csv",
        },
        "detector": {
            "statistic": "max over channels of 1-D Wasserstein distance / reference standard deviation",
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "global_threshold": float(monitor.global_threshold_),
            "calibration_window_count": int(len(monitor.calibration_scores_)),
            "persistence_consecutive_windows": CONSECUTIVE_WINDOWS,
            "overlapping_windows_are_dependent": True,
        },
        "secondary_targeted_light_monitor": {
            "channels": list(LIGHT_CHANNELS),
            "statistic": "max over the three light-channel normalized Wasserstein scores",
            "threshold_quantile": THRESHOLD_QUANTILE,
            "calibrated_on": "same block-5 calibration prefix; no labels",
            "threshold": light_group_threshold,
            "persistence_consecutive_windows": CONSECUTIVE_WINDOWS,
            "selection_context": "Channels preselected from prior exploratory labelled class-3 analysis; at runtime this monitor receives no labels.",
        },
        "synthetic_sensitivity": {
            "directions": list(DIRECTIONS),
            "interventions": list(INTERVENTIONS),
            "severities_training_sd": list(SEVERITIES),
            "onset_fractions_of_control_suffix": list(ONSET_FRACTIONS),
            "ramp_duration_rows": RAMP_DURATION_ROWS,
            "downward_lower_bound": 0.0,
            "scenario_count": len(scenarios) - 1,
            "onset_selection_uses_labels": False,
        },
        "limitations": [
            "The monitor detects marginal distribution changes, not a causal diagnosis of sensor faults.",
            "Legitimate occupancy and environmental changes can trigger or mask distribution alerts.",
            "The block-5 suffix may contain natural changes; pre-onset alerts are recorded rather than discarded.",
            "Overlapping windows are dependent; empirical calibration is not a formal operational false-alarm guarantee.",
            "The matched control and synthetic perturbations do not establish natural fault prevalence.",
            "Post-hoc labels are not detector inputs and must not be described as part of label-blind detection.",
        ],
        "outputs": [
            "calibration_prefix_window_scores.csv",
            "sensor_thresholds.csv",
            "monitoring_window_scores.csv",
            "scenario_detection_summary.csv",
            "window_label_audit_POSTHOC.csv",
            "figures/natural_block6_scores.png",
            "figures/synthetic_detection_sensitivity.png",
        ],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "reference_rows": int(len(reference_X)),
        "calibration_prefix_rows": int(len(calibration_X)),
        "control_suffix_rows": int(len(control_X)),
        "natural_block6_rows": int(len(natural_X)),
        "calibration_windows": int(len(monitor.calibration_scores_)),
        "control_monitor_windows": int(len(clean_control_scores)),
        "natural_block6_windows": int(len(natural_scores)),
        "synthetic_scenarios": int(len(scenarios) - 1),
        "global_threshold": float(monitor.global_threshold_),
        "light_group_threshold": light_group_threshold,
        "outputs": manifest["outputs"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to the UCI occupancy CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results-label-blind-drift-v11"))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
