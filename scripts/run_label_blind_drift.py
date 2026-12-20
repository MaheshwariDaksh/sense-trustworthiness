"""Run the pre-registered label-blind temporal sensor-distribution study.

Example:
    python scripts/run_label_blind_drift.py \
        --data data/raw/Occupancy_Estimation.csv \
        --output-dir results-label-blind-drift

The detector receives features and timestamps only. Occupancy labels are used only
in a separate, explicitly post-hoc window-composition audit after scores are fixed.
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
from sensor_trust.faults import inject_ramp_drift

WINDOW_SIZE = 60
STEP_SIZE = 15
THRESHOLD_QUANTILE = 0.95
CONSECUTIVE_WINDOWS = 2
GAP_THRESHOLD_SECONDS = 120.0
REFERENCE_BLOCKS = (1, 2, 3)
CALIBRATION_BLOCK = 5
MONITOR_BLOCK = 6
LIGHT_CHANNELS = ("S1_Light", "S2_Light", "S3_Light")
INTERVENTIONS = {
    "S1_Light": ("S1_Light",),
    "S2_Light": ("S2_Light",),
    "S3_Light": ("S3_Light",),
    "all_three_light_channels": LIGHT_CHANNELS,
}
SEVERITIES = (0.5, 1.0, 2.0)
ONSET_FRACTIONS = (0.25, 0.50, 0.75)
RAMP_DURATION_ROWS = 120


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_scenarios(
    validation_X: pd.DataFrame,
    validation_time: pd.Series,
    training_X: pd.DataFrame,
) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = [{
        "scenario": "clean_validation",
        "intervention": "none",
        "severity_training_sd": 0.0,
        "onset_fraction": np.nan,
        "onset_position": np.nan,
        "onset_timestamp": "",
        "features": validation_X.copy(deep=True),
        "requested_shift_by_feature": {},
        "realized_shift_metrics": {},
    }]
    for intervention, columns in INTERVENTIONS.items():
        for severity in SEVERITIES:
            for onset_fraction in ONSET_FRACTIONS:
                start = int(np.floor(onset_fraction * len(validation_X)))
                ramp_end = min(start + RAMP_DURATION_ROWS - 1, len(validation_X) - 1)
                if ramp_end <= start:
                    raise ValueError("Validation block is too short for the pre-registered ramp")
                changed = validation_X.copy(deep=True)
                requested: dict[str, float] = {}
                realized: dict[str, dict[str, float | int]] = {}
                for column in columns:
                    reference_sd = float(training_X[column].std(ddof=0))
                    shift = -severity * reference_sd
                    requested[column] = shift
                    changed = inject_ramp_drift(
                        changed,
                        column=column,
                        start=start,
                        max_shift=shift,
                        lower_bound=0.0,
                        ramp_end=ramp_end,
                    )
                    offsets = np.concatenate([
                        np.linspace(0.0, shift, ramp_end - start + 1),
                        np.full(len(validation_X) - ramp_end - 1, shift, dtype=float),
                    ])
                    raw_requested = validation_X[column].iloc[start:].to_numpy(dtype=float) + offsets
                    actual_delta = (
                        changed[column].iloc[start:].to_numpy(dtype=float)
                        - validation_X[column].iloc[start:].to_numpy(dtype=float)
                    )
                    denominator = reference_sd if reference_sd > 0 else np.nan
                    realized[column] = {
                        "requested_shift_training_sd": float(severity),
                        "max_realized_shift_training_sd": float(
                            np.nanmax(np.abs(actual_delta) / denominator)
                        ),
                        "mean_realized_shift_training_sd": float(
                            np.nanmean(np.abs(actual_delta) / denominator)
                        ),
                        "clipped_cells": int(np.count_nonzero(raw_requested < 0.0)),
                        "affected_cells": int(np.count_nonzero(np.abs(actual_delta) > 1e-12)),
                    }
                scenario_name = (
                    f"{intervention}__down_{severity:g}sd__onset_{int(onset_fraction * 100)}pct"
                )
                scenarios.append({
                    "scenario": scenario_name,
                    "intervention": intervention,
                    "severity_training_sd": severity,
                    "onset_fraction": onset_fraction,
                    "onset_position": start,
                    "onset_timestamp": validation_time.iloc[start].isoformat(),
                    "features": changed,
                    "requested_shift_by_feature": requested,
                    "realized_shift_metrics": realized,
                })
    return scenarios


def _summarize_scenario(
    scenario: dict[str, Any],
    scores: pd.DataFrame,
    validation_time: pd.Series,
) -> dict[str, Any]:
    sustained = scores["sustained_global_alert"].astype(bool)
    onset_position = scenario["onset_position"]
    first_alert = scores.loc[sustained].head(1)
    summary: dict[str, Any] = {
        "scenario": scenario["scenario"],
        "intervention": scenario["intervention"],
        "severity_training_sd": scenario["severity_training_sd"],
        "onset_fraction": scenario["onset_fraction"],
        "onset_position": onset_position,
        "onset_timestamp": scenario["onset_timestamp"],
        "window_count": int(len(scores)),
        "raw_alert_windows": int(scores["raw_global_alert"].sum()),
        "sustained_alert_windows": int(sustained.sum()),
        "sustained_alert_window_rate": float(sustained.mean()),
        "max_global_score": float(scores["global_score"].max()),
        "global_threshold": float(scores["global_threshold"].iloc[0]),
        "first_sustained_alert_timestamp": (
            first_alert["window_end_timestamp"].iloc[0] if not first_alert.empty else ""
        ),
        "pre_onset_sustained_alert": False,
        "detected_after_onset": False,
        "detection_delay_rows": np.nan,
        "detection_delay_seconds": np.nan,
        "channels_with_any_calibrated_exceedance": "",
    }
    channel_alert_columns = [column for column in scores if column.startswith("channel_alert__")]
    triggered = [
        column.removeprefix("channel_alert__")
        for column in channel_alert_columns
        if scores[column].any()
    ]
    summary["channels_with_any_calibrated_exceedance"] = ",".join(triggered)

    if pd.notna(onset_position):
        pre_onset = sustained & scores["window_end_position"].lt(int(onset_position))
        after_onset = sustained & scores["window_end_position"].ge(int(onset_position))
        summary["pre_onset_sustained_alert"] = bool(pre_onset.any())
        after_rows = scores.loc[after_onset]
        if not after_rows.empty:
            first_after = after_rows.iloc[0]
            summary["detected_after_onset"] = True
            end_position = int(first_after["window_end_position"])
            summary["detection_delay_rows"] = end_position - int(onset_position)
            alert_time = pd.Timestamp(first_after["window_end_timestamp"])
            onset_time = pd.Timestamp(scenario["onset_timestamp"])
            summary["detection_delay_seconds"] = float((alert_time - onset_time).total_seconds())

    realized = scenario["realized_shift_metrics"]
    all_realized = list(realized.values())
    summary["max_realized_shift_training_sd"] = (
        max(item["max_realized_shift_training_sd"] for item in all_realized)
        if all_realized else 0.0
    )
    summary["mean_realized_shift_training_sd"] = (
        float(np.mean([item["mean_realized_shift_training_sd"] for item in all_realized]))
        if all_realized else 0.0
    )
    summary["clipped_cells"] = int(sum(item["clipped_cells"] for item in all_realized))
    summary["affected_cells"] = int(sum(item["affected_cells"] for item in all_realized))
    return summary


def _posthoc_label_audit(
    scores: pd.DataFrame,
    validation_y: pd.Series,
) -> pd.DataFrame:
    """Align labels after detection is frozen; never called by detector methods."""
    rows: list[dict[str, Any]] = []
    labels = validation_y.reset_index(drop=True).to_numpy(dtype=int)
    for row in scores.itertuples(index=False):
        start = int(row.window_start_position)
        end = int(row.window_end_position) + 1
        window_labels = labels[start:end]
        counts = pd.Series(window_labels).value_counts(normalize=True)
        rows.append({
            "window_index": int(row.window_index),
            "window_start_position": start,
            "window_end_position": end - 1,
            "window_end_timestamp": row.window_end_timestamp,
            "global_score": float(row.global_score),
            "raw_global_alert": bool(row.raw_global_alert),
            "sustained_global_alert": bool(row.sustained_global_alert),
            **{f"class_{value}_share": float(counts.get(value, 0.0)) for value in range(4)},
        })
    return pd.DataFrame(rows)


def _plot_clean_scores(scores: pd.DataFrame, threshold: float, output_path: Path) -> None:
    times = pd.to_datetime(scores["window_end_timestamp"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(times, scores["global_score"], linewidth=1.5, label="Global sensor-shift score")
    ax.axhline(threshold, linestyle="--", linewidth=1.5, label="Calibrated global threshold")
    alerted = scores["sustained_global_alert"].astype(bool)
    if alerted.any():
        ax.scatter(times[alerted], scores.loc[alerted, "global_score"], s=24, label="Sustained alert")
    ax.set_ylabel("Max normalized Wasserstein distance")
    ax.set_xlabel("Validation block timestamp")
    ax.set_title("Label-blind distribution-shift monitoring — natural validation stream")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_synthetic_detection(summary: pd.DataFrame, output_path: Path) -> None:
    injected = summary.loc[summary["intervention"].ne("none")].copy()
    grouped = injected.groupby(["intervention", "severity_training_sd"], as_index=False).agg(
        scenario_count=("scenario", "size"),
        post_onset_detection_rate=("detected_after_onset", "mean"),
        pre_onset_alarm_rate=("pre_onset_sustained_alert", "mean"),
    )
    interventions = list(INTERVENTIONS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, intervention in zip(axes.flat, interventions, strict=True):
        subset = grouped.loc[grouped["intervention"] == intervention].sort_values("severity_training_sd")
        ax.plot(
            subset["severity_training_sd"],
            subset["post_onset_detection_rate"],
            marker="o",
            label="Post-onset detection rate",
        )
        ax.plot(
            subset["severity_training_sd"],
            subset["pre_onset_alarm_rate"],
            marker="x",
            linestyle="--",
            label="Pre-onset alarm rate",
        )
        ax.set_title(intervention.replace("_", " "))
        ax.set_xticks([0.5, 1.0, 2.0], ["0.5 SD", "1 SD", "2 SD"])
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", alpha=0.25)
    axes[1, 0].set_xlabel("Requested downward shift")
    axes[1, 1].set_xlabel("Requested downward shift")
    axes[0, 0].set_ylabel("Scenario proportion")
    axes[1, 0].set_ylabel("Scenario proportion")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Label-blind detector response to pre-specified synthetic lighting shifts")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run(data_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(data_path)
    block_ids = derive_recording_block_ids(
        bundle.timestamps,
        gap_threshold_seconds=GAP_THRESHOLD_SECONDS,
    )
    reference_mask = block_ids.isin(REFERENCE_BLOCKS)
    calibration_mask = block_ids.eq(CALIBRATION_BLOCK)
    monitor_mask = block_ids.eq(MONITOR_BLOCK)
    if not reference_mask.any() or not calibration_mask.any() or not monitor_mask.any():
        raise ValueError(
            "Expected recording blocks 1–3 (reference), 5 (calibration), and 6 (monitor)"
        )

    # Keep feature-only objects separate from the labels before detector fitting.
    reference_X = bundle.features.loc[reference_mask].reset_index(drop=True)
    calibration_X = bundle.features.loc[calibration_mask].reset_index(drop=True)
    validation_X = bundle.features.loc[monitor_mask].reset_index(drop=True)
    validation_time = bundle.timestamps.loc[monitor_mask].reset_index(drop=True)
    training_X = bundle.features.loc[block_ids.isin((1, 2, 3, 4, 5))].reset_index(drop=True)

    monitor = LabelBlindDistributionMonitor(
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        threshold_quantile=THRESHOLD_QUANTILE,
        consecutive_windows=CONSECUTIVE_WINDOWS,
    ).fit(reference_X, calibration_X)

    calibration_scores = monitor.calibration_scores_.copy()
    calibration_scores.to_csv(output_dir / "calibration_window_scores.csv", index=False)
    thresholds = monitor.thresholds_frame()
    thresholds.to_csv(output_dir / "sensor_thresholds.csv", index=False)

    scenarios = _build_scenarios(validation_X, validation_time, training_X)
    all_score_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    clean_scores: pd.DataFrame | None = None
    for scenario in scenarios:
        scores = monitor.score(scenario["features"], timestamps=validation_time)
        scores.insert(0, "scenario", scenario["scenario"])
        scores.insert(1, "intervention", scenario["intervention"])
        scores.insert(2, "severity_training_sd", scenario["severity_training_sd"])
        scores.insert(3, "onset_fraction", scenario["onset_fraction"])
        if scenario["scenario"] == "clean_validation":
            clean_scores = scores.copy()
        all_score_frames.append(scores)
        summary_rows.append(_summarize_scenario(scenario, scores, validation_time))

    scores_frame = pd.concat(all_score_frames, ignore_index=True)
    scores_frame.to_csv(output_dir / "validation_window_scores.csv", index=False)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_dir / "scenario_detection_summary.csv", index=False)
    assert clean_scores is not None

    # Post-hoc label alignment is intentionally downstream of all detector calls.
    validation_y = bundle.target.loc[monitor_mask].reset_index(drop=True)
    label_audit = _posthoc_label_audit(clean_scores, validation_y)
    label_audit.to_csv(output_dir / "validation_window_label_audit_POSTHOC.csv", index=False)

    _plot_clean_scores(
        clean_scores,
        monitor.global_threshold_,
        figures_dir / "natural_validation_global_score.png",
    )
    _plot_synthetic_detection(
        summary_frame,
        figures_dir / "synthetic_lighting_detection_rates.png",
    )

    block_counts = {
        str(int(block_id)): int(count)
        for block_id, count in block_ids.value_counts().sort_index().items()
    }
    manifest = {
        "protocol": "docs/research/label-blind-drift-protocol.md",
        "protocol_version": "1.0",
        "study": "Label-blind temporal sensor-distribution monitoring",
        "dataset": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(data_path),
        "block_derivation": {
            "input": "timestamps only",
            "gap_threshold_seconds": GAP_THRESHOLD_SECONDS,
            "block_row_counts": block_counts,
        },
        "partition_roles": {
            "reference_blocks": list(REFERENCE_BLOCKS),
            "calibration_block": CALIBRATION_BLOCK,
            "monitoring_block": MONITOR_BLOCK,
            "block_4_excluded_reason": "3 observations; less than one 60-observation window",
            "blocks_7_and_8": "excluded from fitting and calibration",
        },
        "detector_information_boundary": {
            "fit_inputs": ["reference sensor features", "calibration sensor features"],
            "score_inputs": ["monitoring sensor features", "timestamps"],
            "occupancy_labels_passed_to_detector": False,
            "model_predictions_passed_to_detector": False,
            "posthoc_label_audit_file": "validation_window_label_audit_POSTHOC.csv",
        },
        "detector": {
            "method": "maximum per-feature 1-D Wasserstein distance divided by reference standard deviation",
            "window_size_observations": WINDOW_SIZE,
            "step_size_observations": STEP_SIZE,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "threshold_calibration": "empirical quantile of global max scores on calibration block 5",
            "alert_persistence_consecutive_windows": CONSECUTIVE_WINDOWS,
            "calibration_window_count": int(len(calibration_scores)),
            "global_threshold": float(monitor.global_threshold_),
            "overlapping_window_dependence": True,
        },
        "synthetic_sensitivity": {
            "channels": list(LIGHT_CHANNELS),
            "interventions": list(INTERVENTIONS),
            "severities_training_sd": list(SEVERITIES),
            "onset_fractions_of_monitor_block": list(ONSET_FRACTIONS),
            "onset_selection_uses_labels": False,
            "ramp_duration_observations": RAMP_DURATION_ROWS,
            "direction": "downward",
            "physical_lower_bound": 0.0,
            "scenario_count": len(scenarios) - 1,
        },
        "limitations": [
            "The monitor detects marginal sensor-distribution changes, not causal sensor faults.",
            "Legitimate occupancy or environmental changes may trigger alerts.",
            "One reference, one calibration block and one natural monitoring block are available.",
            "Overlapping windows make successive scores dependent; the percentile is not a formal independent-window guarantee.",
            "Synthetic injections are not evidence of natural fault prevalence.",
            "The post-hoc occupancy audit is not part of detector fitting, calibration or scoring.",
            "The already-inspected block 8 is excluded from detector development and is not called an untouched test set.",
        ],
        "outputs": [
            "calibration_window_scores.csv",
            "sensor_thresholds.csv",
            "validation_window_scores.csv",
            "scenario_detection_summary.csv",
            "validation_window_label_audit_POSTHOC.csv",
            "figures/natural_validation_global_score.png",
            "figures/synthetic_lighting_detection_rates.png",
        ],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return {
        "dataset_rows": int(len(bundle.features)),
        "reference_rows": int(len(reference_X)),
        "calibration_rows": int(len(calibration_X)),
        "monitoring_rows": int(len(validation_X)),
        "calibration_windows": int(len(calibration_scores)),
        "monitoring_windows": int(len(clean_scores)),
        "synthetic_scenarios": int(len(scenarios) - 1),
        "global_threshold": float(monitor.global_threshold_),
        "outputs": manifest["outputs"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to the UCI occupancy CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results-label-blind-drift"))
    args = parser.parse_args()
    result = run(args.data, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
