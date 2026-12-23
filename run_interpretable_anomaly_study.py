"""Run the interpretable, label-blind sensor anomaly study on the UCI dataset.

This runner uses the sensor feature frame and timestamps only. Occupancy labels
are not accessed, passed to detectors, or used for fitting, regime discovery,
threshold calibration, synthetic intervention design, or scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sensor_trust.anomaly_baselines import (
    IsolationForestDetector,
    PCAReconstructionDetector,
    RobustZScoreDetector,
)
from sensor_trust.data import SENSOR_FEATURES, load_dataset
from sensor_trust.drift import derive_recording_block_ids
from sensor_trust.invariants import PairwiseInvariantMonitor


SEEDS = (17, 23, 31, 47, 59, 71, 83, 97, 101, 131)
SCENARIOS = (
    "light_step",
    "light_ramp",
    "temperature_step",
    "co2_ramp",
    "burst_dropout",
    "stuck_light",
    "impulse_spikes",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _chronological_splits(features: pd.DataFrame, timestamps: pd.Series) -> dict[str, pd.DataFrame]:
    blocks = derive_recording_block_ids(timestamps, gap_threshold_seconds=120.0)
    block_ids = sorted(blocks.unique().tolist())
    if not {1, 2, 3, 5, 6}.issubset(set(block_ids)):
        raise ValueError(f"Expected chronological blocks 1, 2, 3, 5 and 6; found {block_ids}")

    reference = features.loc[blocks.isin([1, 2, 3])].reset_index(drop=True)
    block5 = features.loc[blocks == 5].reset_index(drop=True)
    block6 = features.loc[blocks == 6].reset_index(drop=True)
    calibration_end = int(np.floor(len(block5) * 0.70))
    calibration = block5.iloc[:calibration_end].reset_index(drop=True)
    control_candidate = block5.iloc[calibration_end:].reset_index(drop=True)
    if len(reference) < 100 or len(calibration) < 100 or len(control_candidate) < 100 or len(block6) < 100:
        raise ValueError("Chronological blocks are too short for the predeclared study protocol")
    return {
        "reference": reference,
        "calibration": calibration,
        "control_candidate": control_candidate,
        "natural_block6": block6,
        "block_ids": blocks,
    }


def _fit_detectors(reference: pd.DataFrame, calibration: pd.DataFrame) -> dict[str, Any]:
    """Fit all unsupervised models without labels and with a shared calibration prefix."""
    quantile = 0.99
    detectors: dict[str, Any] = {
        "robust_z": RobustZScoreDetector(threshold_quantile=quantile),
        "isolation_forest": IsolationForestDetector(
            threshold_quantile=quantile, n_estimators=300, random_state=42
        ),
        "pca_reconstruction": PCAReconstructionDetector(
            threshold_quantile=quantile, retained_variance=0.90
        ),
        "pairwise_invariant_global": PairwiseInvariantMonitor(
            min_abs_correlation=0.35,
            max_invariants=32,
            max_pairs_per_feature=4,
            threshold_quantile=quantile,
            regime_count=1,
        ),
        "pairwise_invariant_regime3": PairwiseInvariantMonitor(
            min_abs_correlation=0.35,
            max_invariants=32,
            max_pairs_per_feature=4,
            threshold_quantile=quantile,
            regime_count=3,
            min_regime_rows=80,
            min_calibration_rows=25,
            random_state=42,
        ),
    }
    for detector in detectors.values():
        detector.fit(reference, calibration)
    return detectors


def _make_episode(
    control: pd.DataFrame,
    reference: pd.DataFrame,
    scenario: str,
    seed: int,
    onset_fraction: float,
) -> tuple[pd.DataFrame, np.ndarray, int, list[str]]:
    """Inject one deterministic synthetic intervention and retain its truth mask."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if not 0.0 < onset_fraction < 1.0:
        raise ValueError("onset_fraction must be between zero and one")
    result = control.copy(deep=True).reset_index(drop=True)
    n_rows = len(result)
    onset = min(max(int(round(n_rows * onset_fraction)), 1), n_rows - 2)
    truth = np.zeros(n_rows, dtype=bool)
    rng = np.random.default_rng(seed)
    scales = reference.std(axis=0, ddof=1).replace(0.0, 1.0)
    affected: list[str]

    if scenario == "light_step":
        affected = ["S2_Light"]
        result.loc[onset:, "S2_Light"] += 2.0 * float(scales["S2_Light"])
        truth[onset:] = True
    elif scenario == "light_ramp":
        affected = ["S1_Light"]
        ramp = np.linspace(0.0, 2.5 * float(scales["S1_Light"]), n_rows - onset)
        result.loc[onset:, "S1_Light"] = (
            result.loc[onset:, "S1_Light"].to_numpy(dtype=float) + ramp
        )
        truth[onset:] = True
    elif scenario == "temperature_step":
        affected = ["S2_Temp"]
        result.loc[onset:, "S2_Temp"] += 2.0 * float(scales["S2_Temp"])
        truth[onset:] = True
    elif scenario == "co2_ramp":
        affected = ["S5_CO2"]
        ramp = np.linspace(0.0, 2.0 * float(scales["S5_CO2"]), n_rows - onset)
        result.loc[onset:, "S5_CO2"] = np.maximum(
            0.0, result.loc[onset:, "S5_CO2"].to_numpy(dtype=float) + ramp
        )
        truth[onset:] = True
    elif scenario == "burst_dropout":
        affected = ["S5_CO2"]
        length = max(5, int(round(n_rows * 0.12)))
        end = min(n_rows, onset + length)
        result.loc[onset:end - 1, "S5_CO2"] = np.nan
        truth[onset:end] = True
    elif scenario == "stuck_light":
        affected = ["S3_Light"]
        length = max(5, int(round(n_rows * 0.18)))
        end = min(n_rows, onset + length)
        stuck_value = float(reference["S3_Light"].median())
        result.loc[onset:end - 1, "S3_Light"] = stuck_value
        truth[onset:end] = True
    else:
        affected = ["S1_Sound"]
        eligible = np.arange(onset, n_rows)
        count = max(5, int(round(len(eligible) * 0.05)))
        spike_rows = np.sort(rng.choice(eligible, size=min(count, len(eligible)), replace=False))
        result.loc[spike_rows, "S1_Sound"] += 5.0 * float(scales["S1_Sound"])
        truth[spike_rows] = True

    return result, truth, onset, affected


def _score(detector: Any, stream: pd.DataFrame) -> pd.DataFrame:
    """Keep continuous scores native; apply shared missingness as a separate alert."""
    result = detector.score_samples(stream)
    if "threshold" in result.columns:
        threshold = np.asarray(result["threshold"], dtype=float)
    else:
        threshold = np.full(len(result), float(detector.threshold_))

    # Do not overwrite or inflate continuous scores for rows with missing inputs.
    # Ranking metrics are computed only on rows with complete, finite scores.
    score = pd.to_numeric(result["anomaly_score"], errors="coerce").to_numpy(dtype=float)
    if "score_alert" in result.columns:
        score_alert = result["score_alert"].to_numpy(dtype=bool)
    elif "invariant_alert" in result.columns:
        score_alert = result["invariant_alert"].to_numpy(dtype=bool)
    else:
        score_alert = np.isfinite(score) & (score > threshold)

    # One detector-agnostic binary policy is shared by all five methods. Its
    # contribution is reported separately from the detector's native score.
    missing_alert = stream.isna().any(axis=1).to_numpy(dtype=bool)
    output = pd.DataFrame(
        {
            "anomaly_score": score,
            "threshold": threshold,
            "score_alert": score_alert,
            "missingness_alert": missing_alert,
            "is_anomaly": score_alert | missing_alert,
        },
        index=stream.index,
    )
    for column in (
        "regime_id",
        "invariant_alert",
        "alert_reason",
        "top_invariant_id",
        "top_invariant_pair",
        "top_invariant_equation",
    ):
        if column in result.columns:
            output[column] = result[column]
    return output


def _episode_metrics(
    method: str,
    scenario: str,
    replicate: int,
    seed: int,
    affected: list[str],
    onset: int,
    truth: np.ndarray,
    scored: pd.DataFrame,
    interval_seconds: float,
) -> dict[str, Any]:
    y_true = truth.astype(int)
    scores = scored["anomaly_score"].to_numpy(dtype=float)
    alerts = scored["is_anomaly"].to_numpy(dtype=bool)
    score_alerts = scored["score_alert"].to_numpy(dtype=bool)
    missing_alerts = scored["missingness_alert"].to_numpy(dtype=bool)

    # Continuous ranking metrics use complete, finite-score rows only. Missing
    # rows are evaluated by the separate shared binary missingness policy.
    scoreable = np.isfinite(scores) & ~missing_alerts
    scoreable_truth = y_true[scoreable]
    scoreable_scores = scores[scoreable]
    has_both_classes = len(np.unique(scoreable_truth)) == 2
    auc = (
        float(roc_auc_score(scoreable_truth, scoreable_scores))
        if has_both_classes
        else float("nan")
    )
    ap = (
        float(average_precision_score(scoreable_truth, scoreable_scores))
        if has_both_classes
        else float("nan")
    )

    positive_positions = np.flatnonzero(truth)
    if positive_positions.size == 0:
        raise ValueError("An intervention episode must contain at least one positive row")
    first_positive = int(positive_positions[0])
    overlap_positions = np.flatnonzero(alerts & truth)
    hit = bool(overlap_positions.size)
    delay_rows = int(overlap_positions[0] - first_positive) if hit else None

    return {
        "method": method,
        "scenario": scenario,
        "replicate": int(replicate),
        "seed": int(seed),
        "affected_channels": ",".join(affected),
        "onset_position": int(onset),
        "fault_positive_rows": int(truth.sum()),
        "scoreable_rows": int(scoreable.sum()),
        "score_coverage_rate": float(scoreable.mean()),
        "roc_auc": auc,
        "average_precision": ap,
        "precision": float(precision_score(y_true, alerts, zero_division=0)),
        "recall": float(recall_score(y_true, alerts, zero_division=0)),
        "f1": float(f1_score(y_true, alerts, zero_division=0)),
        "alert_rate": float(alerts.mean()),
        "score_alert_rate": float(score_alerts.mean()),
        "missingness_alert_rate": float(missing_alerts.mean()),
        "pre_onset_alert_rate": float(alerts[:first_positive].mean()) if first_positive else 0.0,
        "pre_onset_score_alert_rate": (
            float(score_alerts[:first_positive].mean()) if first_positive else 0.0
        ),
        "pre_onset_missingness_alert_rate": (
            float(missing_alerts[:first_positive].mean()) if first_positive else 0.0
        ),
        "any_alert_intersects_intervention": hit,
        "first_overlap_delay_rows": delay_rows,
        "first_overlap_delay_seconds": (
            float(delay_rows) * interval_seconds if delay_rows is not None else None
        ),
    }


def _summarise_episodes(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (method, scenario), group in episodes.groupby(["method", "scenario"], sort=True):
        row: dict[str, Any] = {
            "method": method,
            "scenario": scenario,
            "replicates": int(len(group)),
            # An episode hit only means at least one alert overlaps the injected
            # interval. It is not a sustained-detection rate or a recall measure.
            "episode_overlap_rate": float(group["any_alert_intersects_intervention"].mean()),
        }
        for metric in (
            "roc_auc",
            "average_precision",
            "precision",
            "recall",
            "f1",
            "alert_rate",
            "score_alert_rate",
            "missingness_alert_rate",
            "pre_onset_alert_rate",
            "pre_onset_score_alert_rate",
            "pre_onset_missingness_alert_rate",
            "score_coverage_rate",
            "first_overlap_delay_seconds",
        ):
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_median"] = float(values.median()) if not values.empty else None
            row[f"{metric}_q25"] = float(values.quantile(0.25)) if not values.empty else None
            row[f"{metric}_q75"] = float(values.quantile(0.75)) if not values.empty else None
        rows.append(row)
    return pd.DataFrame(rows)


def _normal_stream_summary(detectors: dict[str, Any], streams: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for stream_name, stream in streams.items():
        for method, detector in detectors.items():
            scored = _score(detector, stream)
            rows.append({
                "stream": stream_name,
                "ground_truth_status": (
                    "unmodified_control_candidate_not_verified_fault_free"
                    if stream_name == "block5_control_candidate"
                    else "natural_stream_ground_truth_unknown"
                ),
                "method": method,
                "rows": int(len(stream)),
                "observed_missing_cells": int(stream.isna().sum().sum()),
                "alert_rows": int(scored["is_anomaly"].sum()),
                "score_alert_rows": int(scored["score_alert"].sum()),
                "missingness_alert_rows": int(scored["missingness_alert"].sum()),
                "alert_rate": float(scored["is_anomaly"].mean()),
                "score_alert_rate": float(scored["score_alert"].mean()),
                "missingness_alert_rate": float(scored["missingness_alert"].mean()),
                "median_score": float(scored["anomaly_score"].median()),
                "p95_score": float(scored["anomaly_score"].quantile(0.95)),
                "maximum_score": float(scored["anomaly_score"].max()),
            })
    return pd.DataFrame(rows)


def _plot_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    pivot = summary.pivot(index="scenario", columns="method", values="average_precision_median")
    fig, ax = plt.subplots(figsize=(12, 6))
    image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(pivot.columns)), labels=pivot.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), labels=pivot.index)
    ax.set_title("Median average precision across synthetic sensor-fault episodes")
    ax.set_xlabel("Unsupervised detector")
    ax.set_ylabel("Synthetic intervention")
    fig.colorbar(image, ax=ax, label="Average precision")
    fig.tight_layout()
    fig.savefig(output_dir / "average_precision_heatmap.png", dpi=180)
    plt.close(fig)


def _plot_trace(
    detectors: dict[str, Any],
    reference: pd.DataFrame,
    control: pd.DataFrame,
    output_dir: Path,
    interval_seconds: float,
) -> None:
    stream, truth, onset, _ = _make_episode(
        control, reference, "light_step", seed=17, onset_fraction=0.35
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    for method, detector in detectors.items():
        scored = _score(detector, stream)
        threshold = scored["threshold"].to_numpy(dtype=float)
        normalized = scored["anomaly_score"].to_numpy(dtype=float) / np.maximum(threshold, 1e-12)
        ax.plot(np.arange(len(stream)), normalized, label=method, linewidth=1.3)
    ax.axhline(1.0, linestyle="--", linewidth=1.0, label="calibrated threshold")
    ax.axvline(onset, linestyle=":", linewidth=1.2, label="synthetic onset")
    ax.fill_between(np.arange(len(stream)), 0, 1, where=truth, transform=ax.get_xaxis_transform(), alpha=0.12)
    ax.set_title("Detection-score trace for a synthetic S2-light step")
    ax.set_xlabel(f"Observation index (median interval ≈ {interval_seconds:.1f} s)")
    ax.set_ylabel("Anomaly score / calibrated threshold")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "light_step_score_trace.png", dpi=180)
    plt.close(fig)


def run_study(
    data_path: Path,
    output_dir: Path,
    *,
    replicates: int = 10,
) -> dict[str, Any]:
    if replicates < 2:
        raise ValueError("At least two synthetic replicates are required")
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_dataset(data_path)
    splits = _chronological_splits(bundle.features, bundle.timestamps)
    reference = splits["reference"]
    calibration = splits["calibration"]
    control = splits["control_candidate"]
    natural = splits["natural_block6"]
    interval_seconds = float(bundle.timestamps.diff().dt.total_seconds().median())

    detectors = _fit_detectors(reference, calibration)
    episode_rows: list[dict[str, Any]] = []
    seed_values = [SEEDS[i % len(SEEDS)] + (i // len(SEEDS)) * 1009 for i in range(replicates)]
    onset_fractions = np.linspace(0.15, 0.65, replicates)
    trace_episode: tuple[pd.DataFrame, np.ndarray, int] | None = None

    for scenario in SCENARIOS:
        for replicate, (seed, onset_fraction) in enumerate(zip(seed_values, onset_fractions, strict=True), start=1):
            perturbed, truth, onset, affected = _make_episode(
                control, reference, scenario, seed, float(onset_fraction)
            )
            if scenario == "light_step" and replicate == 1:
                trace_episode = (perturbed, truth, onset)
            for method, detector in detectors.items():
                scored = _score(detector, perturbed)
                episode_rows.append(_episode_metrics(
                    method, scenario, replicate, seed, affected, onset,
                    truth, scored, interval_seconds,
                ))

    episodes = pd.DataFrame(episode_rows)
    summary = _summarise_episodes(episodes)
    natural_summary = _normal_stream_summary(detectors, {
        "block5_control_candidate": control,
        "block6_natural_stream": natural,
    })
    episodes.to_csv(output_dir / "synthetic_episode_metrics.csv", index=False)
    summary.to_csv(output_dir / "synthetic_method_summary.csv", index=False)
    natural_summary.to_csv(output_dir / "natural_stream_alert_summary.csv", index=False)

    invariant_global = detectors["pairwise_invariant_global"].invariant_library()
    invariant_global.insert(0, "detector", "pairwise_invariant_global")
    invariant_regime = detectors["pairwise_invariant_regime3"].invariant_library()
    invariant_regime.insert(0, "detector", "pairwise_invariant_regime3")
    pd.concat([invariant_global, invariant_regime], ignore_index=True).to_csv(
        output_dir / "learned_invariant_library.csv", index=False
    )
    calibration_rows: list[dict[str, Any]] = []
    for method, detector in detectors.items():
        if isinstance(detector, PairwiseInvariantMonitor):
            for regime_id, threshold in detector.thresholds_.items():
                calibration_rows.append({
                    "method": method,
                    "regime_id": int(regime_id),
                    "threshold_quantile": detector.threshold_quantile,
                    "threshold": float(threshold),
                    "calibration_rows_total": int(len(detector.calibration_scores_)),
                    "calibration_rows_in_regime": int(
                        (detector.calibration_scores_["regime_id"] == regime_id).sum()
                    ),
                    "calibration_scoreable_rows_in_regime": int(
                        (
                            (detector.calibration_scores_["regime_id"] == regime_id)
                            & detector.calibration_scores_["invariant_score"].notna()
                        ).sum()
                    ),
                    "invariant_count": int(len(detector.regime_invariants_[regime_id])),
                    "used_global_library_fallback": bool(detector.regime_fallbacks_[regime_id]),
                })
        else:
            calibration_rows.append({
                "method": method,
                "regime_id": 0,
                "threshold_quantile": detector.threshold_quantile,
                "threshold": float(detector.threshold_),
                "calibration_rows": int(len(calibration)),
                "calibration_scoreable_rows": int(len(calibration)),
                "invariant_count": 0,
                "used_global_library_fallback": False,
            })
    pd.DataFrame(calibration_rows).to_csv(
        output_dir / "calibration_diagnostics.csv", index=False
    )

    # Compare threshold sensitivity for every method on the same held-out
    # synthetic episodes. This avoids tuning only the proposed detector.
    sensitivity_rows: list[dict[str, Any]] = []
    for quantile in (0.90, 0.95, 0.99):
        sensitivity_detectors: dict[str, Any] = {
            "robust_z": RobustZScoreDetector(threshold_quantile=quantile),
            "isolation_forest": IsolationForestDetector(
                threshold_quantile=quantile, n_estimators=300, random_state=42
            ),
            "pca_reconstruction": PCAReconstructionDetector(
                threshold_quantile=quantile, retained_variance=0.90
            ),
            "pairwise_invariant_global": PairwiseInvariantMonitor(
                min_abs_correlation=0.35, max_invariants=32, max_pairs_per_feature=4,
                threshold_quantile=quantile, regime_count=1,
            ),
            "pairwise_invariant_regime3": PairwiseInvariantMonitor(
                min_abs_correlation=0.35, max_invariants=32, max_pairs_per_feature=4,
                threshold_quantile=quantile, regime_count=3, min_regime_rows=80,
                min_calibration_rows=25, random_state=42,
            ),
        }
        for detector in sensitivity_detectors.values():
            detector.fit(reference, calibration)
        for method, detector in sensitivity_detectors.items():
            for replicate, (seed, onset_fraction) in enumerate(
                zip(seed_values, onset_fractions, strict=True), start=1
            ):
                perturbed, truth, onset, affected = _make_episode(
                    control, reference, "light_step", seed, float(onset_fraction)
                )
                scored = _score(detector, perturbed)
                metrics = _episode_metrics(
                    method, "light_step", replicate, seed, affected, onset,
                    truth, scored, interval_seconds,
                )
                metrics["threshold_quantile"] = quantile
                sensitivity_rows.append(metrics)
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(output_dir / "threshold_sensitivity.csv", index=False)
    # Keep the quantile in the grouping so the output is a threshold-response table.
    sensitivity_summary_rows: list[dict[str, Any]] = []
    for (method, quantile), group in sensitivity.groupby(["method", "threshold_quantile"]):
        row: dict[str, Any] = {
            "method": method, "threshold_quantile": float(quantile),
            "replicates": int(len(group)),
            "episode_overlap_rate": float(group["any_alert_intersects_intervention"].mean()),
        }
        for metric in (
            "average_precision",
            "precision",
            "recall",
            "f1",
            "alert_rate",
            "score_alert_rate",
            "missingness_alert_rate",
            "pre_onset_alert_rate",
            "pre_onset_score_alert_rate",
            "pre_onset_missingness_alert_rate",
            "score_coverage_rate",
            "first_overlap_delay_seconds",
        ):
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_median"] = float(values.median()) if not values.empty else None
            row[f"{metric}_q25"] = float(values.quantile(0.25)) if not values.empty else None
            row[f"{metric}_q75"] = float(values.quantile(0.75)) if not values.empty else None
        sensitivity_summary_rows.append(row)
    pd.DataFrame(sensitivity_summary_rows).to_csv(
        output_dir / "threshold_sensitivity_summary.csv", index=False
    )

    # A concrete, traceable explanation example accompanies the aggregate metrics.
    explanation_rows: list[dict[str, Any]] = []
    if trace_episode is not None:
        trace_stream, trace_truth, trace_onset = trace_episode
        for method in ("pairwise_invariant_global", "pairwise_invariant_regime3"):
            detector = detectors[method]
            scored = _score(detector, trace_stream)
            post_onset = np.arange(trace_onset, len(trace_stream))
            post_alerts = post_onset[scored["is_anomaly"].to_numpy()[post_onset]]
            selected_position = int(post_alerts[0]) if post_alerts.size else int(
                post_onset[np.argmax(scored["anomaly_score"].to_numpy()[post_onset])]
            )
            explanation = detector.explain_row(trace_stream.iloc[selected_position], top_k=10)
            for rank, explanation_row in explanation.iterrows():
                explanation_rows.append({
                    "method": method,
                    "scenario": "light_step",
                    "replicate": 1,
                    "selected_row_position": selected_position,
                    "synthetic_onset_position": trace_onset,
                    "selected_row_flagged": bool(scored.iloc[selected_position]["is_anomaly"]),
                    "row_anomaly_score": float(scored.iloc[selected_position]["anomaly_score"]),
                    "row_threshold": float(scored.iloc[selected_position]["threshold"]),
                    "rank": int(rank + 1),
                    **explanation_row.to_dict(),
                })
    pd.DataFrame(explanation_rows).to_csv(
        output_dir / "incident_explanation_example.csv", index=False
    )

    _plot_summary(summary, output_dir)
    _plot_trace(detectors, reference, control, output_dir, interval_seconds)

    audit = {
        "study_title": "Interpretable anomaly detection in multivariate occupancy sensor streams",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset_source": "UCI Room Occupancy Estimation, DOI 10.24432/C5P605",
        "dataset_sha256": _sha256(data_path),
        "rows": int(len(bundle.features)),
        "sensor_features": list(SENSOR_FEATURES),
        "target_policy": "Occupancy labels are never passed to detectors or used for fitting or threshold calibration.",
        "timestamp_policy": "Date/Time are used only to establish chronological blocks and reporting intervals.",
        "split_protocol": {
            "block_definition": "new block when adjacent timestamp gap is strictly greater than 120 seconds",
            "reference_blocks": [1, 2, 3],
            "reference_rows": int(len(reference)),
            "calibration_block": 5,
            "calibration_fraction": 0.70,
            "calibration_rows": int(len(calibration)),
            "control_candidate_rows": int(len(control)),
            "natural_block6_rows": int(len(natural)),
            "control_status": "not verified fault-free",
            "block6_status": "fault ground truth unknown",
        },
        "methods": list(detectors.keys()),
        "primary_threshold_quantile": 0.99,
        "threshold_sensitivity_quantiles": [0.90, 0.95, 0.99],
        "method_settings": {
            "robust_z": {"score": "maximum absolute robust z-score"},
            "isolation_forest": {"n_estimators": 300, "random_state": 42},
            "pca_reconstruction": {"retained_variance": 0.90},
            "pairwise_invariant_global": {
                "min_abs_spearman": 0.35, "max_invariants": 32,
                "max_pairs_per_feature": 4, "regimes": 1,
            },
            "pairwise_invariant_regime3": {
                "min_abs_spearman": 0.35, "max_invariants": 32,
                "max_pairs_per_feature": 4, "regimes": 3,
                "min_regime_rows": 80, "min_calibration_rows": 25,
            },
        },
        "missingness_policy": (
            "A shared detector-agnostic binary rule flags any row with at least one "
            "missing sensor cell. This rule is kept separate from each method's native "
            "continuous anomaly score. Continuous ranking metrics exclude rows with "
            "missing sensor inputs or non-finite native scores; binary precision, recall "
            "and F1 include the shared missingness alert. The burst-dropout scenario "
            "therefore evaluates the common missingness rule rather than discriminating "
            "among the five underlying continuous anomaly scorers."
        ),
        "synthetic_scenarios": list(SCENARIOS),
        "synthetic_replicates_per_scenario": int(replicates),
        "synthetic_seed_values": seed_values,
        "synthetic_truth_policy": "Fault masks are generated by intervention code and used only for post-hoc metrics.",
        "uncertainty_policy": "Report medians and interquartile ranges across synthetic intervention replicates; do not interpret these as independent field samples or population confidence intervals.",
        "limitations": [
            "One room and one public dataset; no cross-room or cross-building generalisation.",
            "No physical sensor-fault labels; synthetic interventions are not observed hardware failures.",
            "The unmodified block-5 suffix is not verified healthy and block 6 has unknown fault truth.",
            "The later block 8 was inspected in earlier exploratory work and is not an untouched benchmark.",
            "A pairwise affine invariant is an interpretable baseline, not a reproduction of SYRAN or DEAN.",
            "Regime assignments are unsupervised clusters, not known occupancy states or causal explanations.",
            "Threshold quantiles over temporally dependent observations are empirical calibration, not formal false-alarm guarantees.",
        ],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results-interpretable-anomaly-v1"))
    parser.add_argument("--replicates", type=int, default=10)
    args = parser.parse_args()
    manifest = run_study(args.data, args.output_dir, replicates=args.replicates)
    print(f"Rows: {manifest['rows']}")
    print(f"SHA-256: {manifest['dataset_sha256']}")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
