"""Leakage-conscious chronological splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    train_X: pd.DataFrame
    validation_X: pd.DataFrame
    test_X: pd.DataFrame
    train_y: pd.Series
    validation_y: pd.Series
    test_y: pd.Series
    train_time: pd.Series
    validation_time: pd.Series
    test_time: pd.Series


@dataclass(frozen=True)
class RecordingBlockSplit:
    """Train/validation/final-test split with a separate diagnostic block."""

    train_X: pd.DataFrame
    validation_X: pd.DataFrame
    diagnostic_X: pd.DataFrame
    test_X: pd.DataFrame
    train_y: pd.Series
    validation_y: pd.Series
    diagnostic_y: pd.Series
    test_y: pd.Series
    train_time: pd.Series
    validation_time: pd.Series
    diagnostic_time: pd.Series
    test_time: pd.Series
    train_session_ids: tuple[int, ...]
    validation_session_ids: tuple[int, ...]
    diagnostic_session_ids: tuple[int, ...]
    test_session_ids: tuple[int, ...]


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    gap: int = 0,
) -> ChronologicalSplit:
    """Split ordered observations into train/validation/test with optional purge gaps.

    The input order must already be chronological. Rows in the purge gaps are not
    used in any partition. This is a row-based gap, not a claim of statistical
    independence between observations.
    """
    n_rows = len(X)
    if len(y) != n_rows or len(timestamps) != n_rows:
        raise ValueError("X, y, and timestamps must have equal lengths")
    if n_rows < 10:
        raise ValueError("At least 10 rows are required for chronological splitting")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    if gap < 0:
        raise ValueError("gap must be non-negative")

    time_series = pd.Series(timestamps).reset_index(drop=True)
    if not time_series.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")

    train_end = int(n_rows * train_fraction)
    validation_end = int(n_rows * (train_fraction + validation_fraction))
    # Keep observations recorded at the same timestamp in one partition. A
    # row-position boundary can otherwise split a duplicate timestamp group,
    # weakening the chronological information boundary for this splitter.
    train_end = _move_boundary_before_duplicate_timestamp(train_end, time_series)
    validation_end = _move_boundary_before_duplicate_timestamp(validation_end, time_series)
    validation_start = train_end + gap
    test_start = validation_end + gap

    if train_end < 2 or validation_start >= validation_end or test_start >= n_rows:
        raise ValueError("Split fractions and gap leave an empty partition")

    return ChronologicalSplit(
        train_X=X.iloc[:train_end].copy(),
        validation_X=X.iloc[validation_start:validation_end].copy(),
        test_X=X.iloc[test_start:].copy(),
        train_y=y.iloc[:train_end].copy(),
        validation_y=y.iloc[validation_start:validation_end].copy(),
        test_y=y.iloc[test_start:].copy(),
        train_time=time_series.iloc[:train_end].copy(),
        validation_time=time_series.iloc[validation_start:validation_end].copy(),
        test_time=time_series.iloc[test_start:].copy(),
    )


def _move_boundary_before_duplicate_timestamp(
    boundary: int,
    timestamps: pd.Series,
) -> int:
    """Move a partition boundary before an equal-timestamp group.

    ``boundary`` is an insertion position in ``timestamps``. If the row at
    that position has the same timestamp as the preceding row, return the
    first position of that timestamp group so adjacent partitions cannot share
    a timestamp value. Boundaries at either end are already safe.
    """
    if boundary <= 0 or boundary >= len(timestamps):
        return boundary
    timestamp = timestamps.iloc[boundary]
    while boundary > 0 and timestamps.iloc[boundary - 1] == timestamp:
        boundary -= 1
    return boundary


def chronological_split_by_day(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    validation_days: int = 1,
    test_days: int = 1,
) -> ChronologicalSplit:
    """Hold out complete, latest calendar days for validation and final testing.

    This avoids placing adjacent 30-second observations from the same recording
    day into different partitions. The earliest dates form training data, the
    immediately following date block forms validation data, and the latest date
    block is the untouched test set.
    """
    n_rows = len(X)
    if len(y) != n_rows or len(timestamps) != n_rows:
        raise ValueError("X, y, and timestamps must have equal lengths")
    time_series = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    if not time_series.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")
    if validation_days < 1 or test_days < 1:
        raise ValueError("validation_days and test_days must both be at least 1")

    dates = time_series.dt.normalize()
    unique_days = pd.Index(dates.unique()).sort_values()
    required_days = validation_days + test_days + 1
    if len(unique_days) < required_days:
        raise ValueError(
            f"At least {required_days} distinct recording dates are required; found {len(unique_days)}"
        )

    train_days = unique_days[: -(validation_days + test_days)]
    validation_day_values = unique_days[-(validation_days + test_days) : -test_days]
    test_day_values = unique_days[-test_days:]

    train_mask = dates.isin(train_days)
    validation_mask = dates.isin(validation_day_values)
    test_mask = dates.isin(test_day_values)

    train_positions = train_mask.to_numpy().nonzero()[0]
    validation_positions = validation_mask.to_numpy().nonzero()[0]
    test_positions = test_mask.to_numpy().nonzero()[0]

    return ChronologicalSplit(
        train_X=X.iloc[train_positions].copy(),
        validation_X=X.iloc[validation_positions].copy(),
        test_X=X.iloc[test_positions].copy(),
        train_y=y.iloc[train_positions].copy(),
        validation_y=y.iloc[validation_positions].copy(),
        test_y=y.iloc[test_positions].copy(),
        train_time=time_series.iloc[train_positions].copy(),
        validation_time=time_series.iloc[validation_positions].copy(),
        test_time=time_series.iloc[test_positions].copy(),
    )


def chronological_split_by_recording_blocks(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    *,
    train_session_ids: tuple[int, ...],
    validation_session_ids: tuple[int, ...],
    diagnostic_session_ids: tuple[int, ...],
    test_session_ids: tuple[int, ...],
    gap_threshold_seconds: float = 120.0,
) -> RecordingBlockSplit:
    """Split complete time-gap-defined recording blocks into chronological partitions.

    Block IDs are one-based and assigned whenever the gap between adjacent rows is
    strictly greater than ``gap_threshold_seconds``. They are analytical blocks,
    not ground-truth session identifiers. Every detected block must be assigned
    exactly once to train, validation, diagnostic, or final test.
    """
    if len(X) != len(y) or len(X) != len(timestamps):
        raise ValueError("X, y, and timestamps must have equal lengths")
    if len(X) == 0:
        raise ValueError("At least one row is required for recording-block splitting")
    if gap_threshold_seconds < 0:
        raise ValueError("gap_threshold_seconds must be non-negative")

    time_series = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    if time_series.isna().any():
        raise ValueError("timestamps must not contain missing values")
    if not time_series.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")

    groups = {
        "train": tuple(train_session_ids),
        "validation": tuple(validation_session_ids),
        "diagnostic": tuple(diagnostic_session_ids),
        "test": tuple(test_session_ids),
    }
    for name, session_group in groups.items():
        if any(not isinstance(value, int) or value < 1 for value in session_group):
            raise ValueError(f"{name} session IDs must be positive integers")
        if len(set(session_group)) != len(session_group):
            raise ValueError(f"{name} session IDs must not contain duplicates")

    assigned_ids = [value for values in groups.values() for value in values]
    if len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("A recording block cannot belong to more than one partition")

    starts_new_block = time_series.diff().dt.total_seconds().gt(gap_threshold_seconds)
    block_ids = (starts_new_block.fillna(False).cumsum() + 1).astype(int)
    detected_ids = set(block_ids.unique().tolist())
    if set(assigned_ids) != detected_ids:
        missing = sorted(detected_ids - set(assigned_ids))
        unknown = sorted(set(assigned_ids) - detected_ids)
        raise ValueError(
            "Session assignments must assign every detected recording block exactly once; "
            f"unassigned={missing}, unknown={unknown}"
        )

    ordered_groups = [values for values in groups.values() if values]
    for previous, following in zip(ordered_groups, ordered_groups[1:], strict=False):
        if max(previous) >= min(following):
            raise ValueError("Partition session IDs must follow chronological order")

    def select(session_group: tuple[int, ...]):
        mask = block_ids.isin(session_group)
        positions = mask.to_numpy().nonzero()[0]
        return (
            X.iloc[positions].copy(),
            y.iloc[positions].copy(),
            time_series.iloc[positions].copy(),
        )

    train_X, train_y, train_time = select(groups["train"])
    validation_X, validation_y, validation_time = select(groups["validation"])
    diagnostic_X, diagnostic_y, diagnostic_time = select(groups["diagnostic"])
    test_X, test_y, test_time = select(groups["test"])

    return RecordingBlockSplit(
        train_X=train_X,
        validation_X=validation_X,
        diagnostic_X=diagnostic_X,
        test_X=test_X,
        train_y=train_y,
        validation_y=validation_y,
        diagnostic_y=diagnostic_y,
        test_y=test_y,
        train_time=train_time,
        validation_time=validation_time,
        diagnostic_time=diagnostic_time,
        test_time=test_time,
        train_session_ids=groups["train"],
        validation_session_ids=groups["validation"],
        diagnostic_session_ids=groups["diagnostic"],
        test_session_ids=groups["test"],
    )
