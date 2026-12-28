"""Deterministic interventions for synthetic sensor perturbation studies.

These transformations are fault-like stress interventions, not verified physical
sensor faults or field fault labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        raise KeyError(f"Unknown sensor column: {column}")


def inject_cell_missingness(
    frame: pd.DataFrame,
    rate: float,
    seed: int,
    columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Mask cells independently at a requested rate without mutating the input."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be between 0 and 1")
    selected_columns = list(columns) if columns is not None else list(frame.columns)
    if not selected_columns:
        raise ValueError("At least one column must be selected")
    missing_columns = [column for column in selected_columns if column not in frame.columns]
    if missing_columns:
        raise KeyError(f"Unknown sensor columns: {missing_columns}")

    result = frame.copy(deep=True)
    rng = np.random.default_rng(seed)
    mask = rng.random((len(result), len(selected_columns))) < rate
    selected = result.loc[:, selected_columns].astype(float).copy().mask(mask)
    for column in selected_columns:
        result[column] = selected[column]
    return result


def inject_burst_dropout(
    frame: pd.DataFrame,
    column: str,
    start: int,
    length: int,
) -> pd.DataFrame:
    """Mask one sensor channel for one contiguous positional interval."""
    _validate_column(frame, column)
    if length <= 0:
        raise ValueError("length must be positive")
    if start < 0 or start >= len(frame) or start + length > len(frame):
        raise ValueError("dropout interval must fit entirely inside the frame")

    result = frame.copy(deep=True)
    result.loc[result.index[start : start + length], column] = np.nan
    return result


def inject_ramp_drift(
    frame: pd.DataFrame,
    column: str,
    start: int,
    max_shift: float,
    *,
    lower_bound: float | None = None,
    ramp_end: int | None = None,
) -> pd.DataFrame:
    """Add a linear offset drift from start through the final row.

    max_shift is expressed in the feature's native units. For comparability across
    channels, callers should derive it from a training-only standard deviation.
    When supplied, lower_bound clips the perturbed values to a physical minimum.
    When ramp_end is supplied, the ramp reaches max_shift at that position and
    holds the same offset for all subsequent rows.
    """
    _validate_column(frame, column)
    if start < 0 or start >= len(frame):
        raise ValueError("start must identify a row inside the frame")
    if not np.isfinite(max_shift):
        raise ValueError("max_shift must be finite")
    if lower_bound is not None and not np.isfinite(lower_bound):
        raise ValueError("lower_bound must be finite when supplied")
    if ramp_end is not None and not start < ramp_end < len(frame):
        raise ValueError("ramp_end must be after start and inside the frame")

    result = frame.copy(deep=True)
    ramp_length = (ramp_end - start + 1) if ramp_end is not None else (len(frame) - start)
    ramp_offsets = np.linspace(0.0, max_shift, ramp_length)
    if ramp_end is not None and ramp_end < len(frame) - 1:
        offsets = np.concatenate([
            ramp_offsets,
            np.full(len(frame) - ramp_end - 1, max_shift, dtype=float),
        ])
    else:
        offsets = ramp_offsets
    values = (
        pd.to_numeric(result.loc[result.index[start:], column], errors="coerce").to_numpy()
        + offsets
    )
    if lower_bound is not None:
        values = np.maximum(values, lower_bound)
    result.loc[result.index[start:], column] = values
    return result
