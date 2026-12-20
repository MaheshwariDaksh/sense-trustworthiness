"""Dataset loading, schema validation, and descriptive quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DATE_COLUMN = "Date"
TIME_COLUMN = "Time"
TARGET_COLUMN = "Room_Occupancy_Count"
DERIVED_COLUMNS = ("S5_CO2_Slope",)

SENSOR_FEATURES = (
    "S1_Temp",
    "S2_Temp",
    "S3_Temp",
    "S4_Temp",
    "S1_Light",
    "S2_Light",
    "S3_Light",
    "S4_Light",
    "S1_Sound",
    "S2_Sound",
    "S3_Sound",
    "S4_Sound",
    "S5_CO2",
    "S6_PIR",
    "S7_PIR",
)

REQUIRED_COLUMNS = (DATE_COLUMN, TIME_COLUMN, *SENSOR_FEATURES, TARGET_COLUMN)


@dataclass(frozen=True)
class DatasetBundle:
    """Validated, timestamp-sorted dataset views."""

    frame: pd.DataFrame
    features: pd.DataFrame
    target: pd.Series
    timestamps: pd.Series


def load_dataset(path: str | Path) -> DatasetBundle:
    """Load the UCI CSV while excluding the unverified derived CO2 slope.

    Date and Time are used only to establish temporal order, never as model inputs.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    frame = frame.copy()
    timestamp_text = frame[DATE_COLUMN].astype(str).str.strip() + " " + frame[TIME_COLUMN].astype(str).str.strip()
    timestamps = pd.to_datetime(timestamp_text, format="%Y/%m/%d %H:%M:%S", errors="coerce")
    if timestamps.isna().any():
        bad_rows = timestamps[timestamps.isna()].index[:5].tolist()
        raise ValueError(f"Could not parse Date/Time for rows: {bad_rows}")

    for column in (*SENSOR_FEATURES, TARGET_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame[list(SENSOR_FEATURES)].isna().all(axis=1).any():
        raise ValueError("At least one row has no observed sensor features")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing or non-numeric values")

    target_values = set(frame[TARGET_COLUMN].astype(int).unique().tolist())
    if not target_values.issubset({0, 1, 2, 3}):
        raise ValueError(f"Unexpected occupancy labels: {sorted(target_values)}")
    if not (frame[TARGET_COLUMN] == frame[TARGET_COLUMN].round()).all():
        raise ValueError("Occupancy target must contain integer class labels")

    frame["_timestamp"] = timestamps
    frame = frame.sort_values("_timestamp", kind="stable").reset_index(drop=True)
    sorted_timestamps = frame["_timestamp"].rename("timestamp")
    features = frame.loc[:, SENSOR_FEATURES].astype(float)
    target = frame[TARGET_COLUMN].astype(int).rename(TARGET_COLUMN)

    return DatasetBundle(
        frame=frame,
        features=features,
        target=target,
        timestamps=sorted_timestamps,
    )


def summarize_recording_sessions(
    timestamps: pd.Series,
    target: pd.Series,
    gap_threshold_seconds: float = 120.0,
) -> list[dict[str, Any]]:
    """Summarize contiguous recording blocks separated by large timestamp gaps.

    A new session starts only when the interval between adjacent observations is
    strictly greater than ``gap_threshold_seconds``. These are analytical blocks,
    not ground-truth deployment sessions.
    """
    if len(timestamps) != len(target):
        raise ValueError("timestamps and target must have equal lengths")
    if gap_threshold_seconds < 0:
        raise ValueError("gap_threshold_seconds must be non-negative")

    time_series = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    target_series = pd.Series(target).reset_index(drop=True)
    if time_series.isna().any():
        raise ValueError("timestamps must not contain missing values")
    if not time_series.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")
    if time_series.empty:
        return []

    new_session = time_series.diff().dt.total_seconds().gt(gap_threshold_seconds)
    session_ids = new_session.cumsum().astype(int)
    sessions: list[dict[str, Any]] = []

    for session_id, positions in session_ids.groupby(session_ids).groups.items():
        indices = list(positions)
        session_times = time_series.iloc[indices]
        session_target = target_series.iloc[indices]
        sessions.append({
            "session_id": int(session_id) + 1,
            "rows": int(len(indices)),
            "start_timestamp": session_times.iloc[0].isoformat(),
            "end_timestamp": session_times.iloc[-1].isoformat(),
            "recording_dates": sorted(session_times.dt.strftime("%Y-%m-%d").unique().tolist()),
            "target_counts": {
                str(int(label)): int(count)
                for label, count in session_target.value_counts().sort_index().items()
            },
        })

    return sessions


def audit_dataset(bundle: DatasetBundle, gap_threshold_seconds: float = 120.0) -> dict[str, Any]:
    """Produce a compact, reproducible quality and temporal-structure summary."""
    frame = bundle.frame
    deltas = bundle.timestamps.diff().dt.total_seconds().dropna()
    counts = bundle.target.value_counts().sort_index()
    total = int(len(bundle.target))

    date_labels = bundle.timestamps.dt.strftime("%Y-%m-%d")
    per_date: dict[str, Any] = {}
    for date_label, date_indices in date_labels.groupby(date_labels).groups.items():
        date_target = bundle.target.iloc[list(date_indices)]
        per_date[str(date_label)] = {
            "rows": int(len(date_indices)),
            "target_counts": {
                str(int(key)): int(value)
                for key, value in date_target.value_counts().sort_index().items()
            },
            "first_timestamp": bundle.timestamps.iloc[list(date_indices)].min().isoformat(),
            "last_timestamp": bundle.timestamps.iloc[list(date_indices)].max().isoformat(),
        }

    per_session_summary = summarize_recording_sessions(
        bundle.timestamps, bundle.target, gap_threshold_seconds=gap_threshold_seconds
    )
    recording_sessions = len(per_session_summary)
    feature_summary = {
        column: {
            "min": float(bundle.features[column].min()),
            "p01": float(bundle.features[column].quantile(0.01)),
            "median": float(bundle.features[column].median()),
            "p99": float(bundle.features[column].quantile(0.99)),
            "max": float(bundle.features[column].max()),
            "mean": float(bundle.features[column].mean()),
            "std": float(bundle.features[column].std(ddof=1)),
            "unique_values": int(bundle.features[column].nunique()),
        }
        for column in bundle.features.columns
    }
    pir_nonbinary_counts = {
        column: int((~bundle.features[column].isin([0, 1])).sum())
        for column in ("S6_PIR", "S7_PIR")
    }
    nonnegative_sensor_counts = {
        column: int((bundle.features[column] < 0).sum())
        for column in (
            "S1_Light", "S2_Light", "S3_Light", "S4_Light",
            "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound", "S5_CO2",
        )
    }
    return {
        "rows": total,
        "sensor_feature_count": int(bundle.features.shape[1]),
        "sensor_features": list(bundle.features.columns),
        "target": TARGET_COLUMN,
        "target_classes": [int(value) for value in sorted(bundle.target.unique())],
        "target_counts": {str(int(key)): int(value) for key, value in counts.items()},
        "target_proportions": {str(int(key)): float(value / total) for key, value in counts.items()},
        "feature_summary": feature_summary,
        "pir_nonbinary_counts": pir_nonbinary_counts,
        "negative_counts_in_nonnegative_channels": nonnegative_sensor_counts,
        "missing_sensor_cells": int(bundle.features.isna().sum().sum()),
        "missing_sensor_cell_rate": float(bundle.features.isna().to_numpy().mean()),
        "missing_rows_any_sensor": int(bundle.features.isna().any(axis=1).sum()),
        "duplicate_timestamps": int(bundle.timestamps.duplicated().sum()),
        "recording_dates": sorted(date_labels.unique().tolist()),
        "recording_date_count": int(date_labels.nunique()),
        "per_date_summary": per_date,
        "per_session_summary": per_session_summary,
        "first_timestamp": bundle.timestamps.min().isoformat(),
        "last_timestamp": bundle.timestamps.max().isoformat(),
        "median_interval_seconds": float(deltas.median()) if not deltas.empty else None,
        "p95_interval_seconds": float(deltas.quantile(0.95)) if not deltas.empty else None,
        "max_interval_seconds": float(deltas.max()) if not deltas.empty else None,
        "gaps_over_threshold": int((deltas > gap_threshold_seconds).sum()),
        "recording_sessions_at_gap_threshold": int(recording_sessions),
        "gap_threshold_seconds": float(gap_threshold_seconds),
        "excluded_columns": [column for column in DERIVED_COLUMNS if column in frame.columns],
        "note": (
            "Date/Time are used for ordering only. S5_CO2_Slope is excluded because its "
            "temporal alignment must be independently verified before use. Session counts "
            "depend on the declared time-gap threshold and are not ground-truth session labels."
        ),
    }
