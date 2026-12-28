"""Label-blind, rolling distribution-shift monitoring for sensor streams.

The monitor accepts only sensor feature frames. It never accepts occupancy labels,
model predictions, or downstream outcomes. Scores are univariate Wasserstein
 distances normalized by a reference-only feature scale; a global maximum score
is compared with a threshold calibrated on a separate chronological calibration
stream. Alerts require a configurable number of consecutive threshold crossings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


_KNOWN_TARGET_COLUMN_NAMES = {
    "roomoccupancycount",
    "occupancy",
    "occupancycount",
    "target",
    "label",
    "y",
}


def _normalise_column_name(column: object) -> str:
    """Normalize a column name for the label-blind input contract."""
    return "".join(character for character in str(column).casefold() if character.isalnum())


def _validate_numeric_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if frame.empty:
        raise ValueError(f"{name} must not be empty")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} must not contain duplicate feature names")
    target_like = [
        column for column in frame.columns
        if _normalise_column_name(column) in _KNOWN_TARGET_COLUMN_NAMES
    ]
    if target_like:
        raise ValueError(
            f"{name} must contain sensor features only; target/label columns are not allowed: "
            f"{target_like}"
        )
    non_numeric = [column for column in frame if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise TypeError(f"{name} contains non-numeric features: {non_numeric}")


def sustained_alert_mask(
    raw_alerts: list[bool] | tuple[bool, ...] | np.ndarray | pd.Series,
    consecutive_windows: int = 2,
) -> np.ndarray:
    """Return alerts after each consecutive-crossing streak is completed.

    The output becomes true on the window that completes the configured streak
    and remains true while raw alerts continue. A false raw alert resets the
    streak and the output returns to false until a new streak completes.
    """
    if consecutive_windows < 1:
        raise ValueError("consecutive_windows must be positive")
    output = np.zeros(len(raw_alerts), dtype=bool)
    streak = 0
    for index, alert in enumerate(raw_alerts):
        streak = streak + 1 if bool(alert) else 0
        output[index] = streak >= consecutive_windows
    return output


def _window_starts(n_rows: int, window_size: int, step_size: int) -> list[int]:
    """Return stride-aligned starts plus an end-aligned final window when needed."""
    if n_rows < window_size:
        return []
    starts = list(range(0, n_rows - window_size + 1, step_size))
    final_start = n_rows - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def derive_recording_block_ids(
    timestamps: pd.Series | pd.Index | np.ndarray,
    *,
    gap_threshold_seconds: float = 120.0,
) -> pd.Series:
    """Derive chronological block IDs from timestamps only; no labels are accepted."""
    if gap_threshold_seconds < 0:
        raise ValueError("gap_threshold_seconds must be non-negative")
    time_values = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    if time_values.empty:
        raise ValueError("timestamps must not be empty")
    if time_values.isna().any():
        raise ValueError("timestamps must not contain missing values")
    if not time_values.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")
    starts_new_block = time_values.diff().dt.total_seconds().gt(gap_threshold_seconds)
    return (starts_new_block.fillna(False).cumsum() + 1).astype(int)


@dataclass
class LabelBlindDistributionMonitor:
    """Monitor per-sensor distribution changes without access to target labels.

    Parameters
    ----------
    window_size:
        Number of consecutive observations in each monitoring window.
    step_size:
        Number of observations between successive window starts.
    threshold_quantile:
        Calibration quantile used for each feature threshold and the family-wise
        global maximum-score threshold.
    consecutive_windows:
        Number of successive global threshold crossings needed for a sustained
        alert. Set to 1 to alert on the first crossing.
    min_observed_fraction:
        Minimum finite fraction required in a feature/window before scoring it.
    """

    window_size: int = 60
    step_size: int = 15
    threshold_quantile: float = 0.95
    consecutive_windows: int = 2
    min_observed_fraction: float = 0.8
    reference_distributions_: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    feature_scales_: dict[str, float] = field(default_factory=dict, init=False)
    feature_thresholds_: dict[str, float] = field(default_factory=dict, init=False)
    global_threshold_: float = field(default=np.nan, init=False)
    calibration_scores_: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)
    feature_names_: tuple[str, ...] = field(default_factory=tuple, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.window_size < 2:
            raise ValueError("window_size must be at least 2")
        if self.step_size < 1:
            raise ValueError("step_size must be positive")
        if not 0.5 < self.threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be between 0.5 and 1.0")
        if self.consecutive_windows < 1:
            raise ValueError("consecutive_windows must be positive")
        if not 0 < self.min_observed_fraction <= 1:
            raise ValueError("min_observed_fraction must be in (0, 1]")

    def _window_feature_scores(
        self,
        window: pd.DataFrame,
        reference_distributions: dict[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        """Score a window against the fitted or an explicitly supplied reference."""
        references = reference_distributions or self.reference_distributions_
        scores: dict[str, float] = {}
        for feature in self.feature_names_:
            values = pd.to_numeric(window[feature], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            required = int(np.ceil(self.window_size * self.min_observed_fraction))
            if values.size < required:
                scores[feature] = np.nan
                continue
            distance = wasserstein_distance(references[feature], values)
            scores[feature] = float(distance / self.feature_scales_[feature])
        return scores

    def fit(
        self,
        reference_X: pd.DataFrame,
        calibration_X: pd.DataFrame,
    ) -> LabelBlindDistributionMonitor:
        """Fit reference sensor distributions and calibrate thresholds.

        The two inputs must be chronological sensor-only frames from disjoint
        reference and calibration periods. Labels are deliberately not accepted.
        """
        _validate_numeric_frame(reference_X, "reference_X")
        _validate_numeric_frame(calibration_X, "calibration_X")
        if list(reference_X.columns) != list(calibration_X.columns):
            raise ValueError(
                "reference_X and calibration_X must have identical feature columns "
                "in identical order"
            )
        if len(calibration_X) < self.window_size:
            raise ValueError("calibration_X must contain at least one full window")

        self.feature_names_ = tuple(str(column) for column in reference_X.columns)
        self.reference_distributions_.clear()
        self.feature_scales_.clear()
        self.feature_thresholds_.clear()

        for feature in self.feature_names_:
            values = pd.to_numeric(reference_X[feature], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size < self.window_size:
                raise ValueError(
                    f"reference_X feature {feature!r} has fewer than window_size "
                    "finite observations"
                )
            scale = float(np.std(values, ddof=0))
            if not np.isfinite(scale) or scale <= 0:
                q25, q75 = np.quantile(values, [0.25, 0.75])
                scale = float((q75 - q25) / 1.349)
            if not np.isfinite(scale) or scale <= 0:
                scale = 1.0
            self.reference_distributions_[feature] = values.copy()
            self.feature_scales_[feature] = scale

        calibration_rows: list[dict[str, Any]] = []
        for start in _window_starts(len(calibration_X), self.window_size, self.step_size):
            window = calibration_X.iloc[start : start + self.window_size]
            scores = self._window_feature_scores(window)
            finite_scores = [value for value in scores.values() if np.isfinite(value)]
            if not finite_scores:
                continue
            calibration_rows.append({
                "window_start_position": int(start),
                "window_end_position": int(start + self.window_size - 1),
                **{f"score__{feature}": score for feature, score in scores.items()},
                "global_score": float(max(finite_scores)),
            })

        if len(calibration_rows) < 10:
            raise ValueError(
                "Calibration stream must produce at least 10 scoreable windows; "
                f"found {len(calibration_rows)}"
            )
        self.calibration_scores_ = pd.DataFrame(calibration_rows)
        for feature in self.feature_names_:
            values = self.calibration_scores_[f"score__{feature}"].dropna().to_numpy(dtype=float)
            if values.size < 10:
                raise ValueError(
                    f"Calibration stream produced fewer than 10 scoreable windows for {feature!r}"
                )
            self.feature_thresholds_[feature] = float(
                np.quantile(values, self.threshold_quantile, method="higher")
            )
        self.global_threshold_ = float(np.quantile(
            self.calibration_scores_["global_score"].to_numpy(dtype=float),
            self.threshold_quantile,
            method="higher",
        ))
        self.is_fitted_ = True
        return self

    def score(
        self,
        stream_X: pd.DataFrame,
        *,
        timestamps: pd.Series | pd.Index | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Score sequential sensor windows and flag sustained distribution shifts.

        Windows are positioned by row count, not split at timestamp gaps. Pass one
        contiguous recording block per call; callers must segment larger streams
        before scoring so no window spans a recording gap.
        """
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before score()")
        _validate_numeric_frame(stream_X, "stream_X")
        if list(stream_X.columns) != list(self.feature_names_):
            raise ValueError("stream_X must have the fitted feature columns in identical order")
        if len(stream_X) < self.window_size:
            raise ValueError("stream_X must contain at least one full window")

        time_values: pd.Series | None = None
        if timestamps is not None:
            if len(timestamps) != len(stream_X):
                raise ValueError("timestamps and stream_X must have the same length")
            time_values = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
            if time_values.isna().any():
                raise ValueError("timestamps must not contain missing values")
            if not time_values.is_monotonic_increasing:
                raise ValueError("timestamps must be sorted in ascending order")

        window_starts = _window_starts(len(stream_X), self.window_size, self.step_size)
        raw_alert_values: list[bool] = []
        prepared_rows: list[dict[str, Any]] = []
        for window_index, start in enumerate(window_starts):
            end = start + self.window_size - 1
            scores = self._window_feature_scores(stream_X.iloc[start : end + 1])
            finite_scores = [value for value in scores.values() if np.isfinite(value)]
            global_score = float(max(finite_scores)) if finite_scores else np.nan
            raw_alert = bool(np.isfinite(global_score) and global_score > self.global_threshold_)
            raw_alert_values.append(raw_alert)
            row: dict[str, Any] = {
                "window_index": int(window_index),
                "window_start_position": int(start),
                "window_end_position": int(end),
                "global_score": global_score,
                "global_threshold": self.global_threshold_,
                "raw_global_alert": raw_alert,
            }
            if time_values is not None:
                row["window_start_timestamp"] = time_values.iloc[start].isoformat()
                row["window_end_timestamp"] = time_values.iloc[end].isoformat()
            for feature, score in scores.items():
                row[f"score__{feature}"] = score
                row[f"channel_alert__{feature}"] = bool(
                    np.isfinite(score) and score > self.feature_thresholds_[feature]
                )
            prepared_rows.append(row)
        sustained_values = sustained_alert_mask(raw_alert_values, self.consecutive_windows)
        for row, sustained in zip(prepared_rows, sustained_values, strict=True):
            row["sustained_global_alert"] = bool(sustained)
        return pd.DataFrame(prepared_rows)

    def score_adaptive(
        self,
        stream_X: pd.DataFrame,
        *,
        timestamps: pd.Series | pd.Index | np.ndarray | None = None,
        adaptation_rate: float = 0.05,
        update_gate_fraction: float = 0.75,
        update_policy: str = "guarded",
    ) -> pd.DataFrame:
        """Score sequential windows while maintaining a local adaptive reference.

        Scores and alerts are computed *before* each reference update. The first
        update may use the first complete window; subsequent updates consume only
        observations that arrived after the previous window ended, so overlapping
        windows never cause the same observation to be incorporated repeatedly.
        A rejected feature/chunk is discarded, not queued for a later passing gate.
        Windowing is row-position based: pass one contiguous recording block per
        call, because timestamp gaps do not automatically split scoring windows.

        ``guarded`` updates an individual feature only when its pre-update score
        is at or below ``update_gate_fraction * feature_threshold``. ``unguarded``
        updates every sufficiently observed feature and is intended as a
        contamination-risk negative control, not a recommended deployment policy.

        The fitted reference and calibrated thresholds are never mutated. Updated
        references exist only for this call, making each scored stream independent.
        No labels or model predictions are accepted by this interface.

        ``step_size`` controls adaptation granularity. With ``step_size=1``,
        every window after the initial one may update from the single newly
        arrived observation when it satisfies the finite-observation and gate
        rules. This is intentional configurable online behavior, not a claim
        that one observation is a statistically stable reference update; callers
        needing more stable updates should use a larger step or a stricter
        stream-level policy.
        """
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before score_adaptive()")
        _validate_numeric_frame(stream_X, "stream_X")
        if list(stream_X.columns) != list(self.feature_names_):
            raise ValueError("stream_X must have the fitted feature columns in identical order")
        if len(stream_X) < self.window_size:
            raise ValueError("stream_X must contain at least one full window")
        if not 0.0 < adaptation_rate <= 1.0:
            raise ValueError("adaptation_rate must be in (0, 1]")
        if not 0.0 < update_gate_fraction < 1.0:
            raise ValueError("update_gate_fraction must be in (0, 1)")
        if update_policy not in {"guarded", "unguarded"}:
            raise ValueError("update_policy must be 'guarded' or 'unguarded'")

        time_values: pd.Series | None = None
        if timestamps is not None:
            if len(timestamps) != len(stream_X):
                raise ValueError("timestamps and stream_X must have the same length")
            time_values = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
            if time_values.isna().any():
                raise ValueError("timestamps must not contain missing values")
            if not time_values.is_monotonic_increasing:
                raise ValueError("timestamps must be sorted in ascending order")

        references = {
            feature: values.copy() for feature, values in self.reference_distributions_.items()
        }
        initial_references = {
            feature: values.copy() for feature, values in references.items()
        }
        starts = _window_starts(len(stream_X), self.window_size, self.step_size)
        prepared_rows: list[dict[str, Any]] = []
        raw_alert_values: list[bool] = []
        previous_end = -1

        for window_index, start in enumerate(starts):
            end = start + self.window_size - 1
            window = stream_X.iloc[start : end + 1]
            scores = self._window_feature_scores(window, references)
            finite_scores = [value for value in scores.values() if np.isfinite(value)]
            global_score = float(max(finite_scores)) if finite_scores else np.nan
            raw_alert = bool(np.isfinite(global_score) and global_score > self.global_threshold_)
            raw_alert_values.append(raw_alert)
            row: dict[str, Any] = {
                "window_index": int(window_index),
                "window_start_position": int(start),
                "window_end_position": int(end),
                "global_score": global_score,
                "global_threshold": self.global_threshold_,
                "raw_global_alert": raw_alert,
            }
            if time_values is not None:
                row["window_start_timestamp"] = time_values.iloc[start].isoformat()
                row["window_end_timestamp"] = time_values.iloc[end].isoformat()
            for feature, score in scores.items():
                row[f"score__{feature}"] = score
                row[f"channel_alert__{feature}"] = bool(
                    np.isfinite(score) and score > self.feature_thresholds_[feature]
                )

            # Only observations not previously included in an adaptation update
            # are consumed. The initial chunk is one full window.
            new_start = 0 if window_index == 0 else previous_end + 1
            new_chunk = stream_X.iloc[new_start : end + 1]
            required_new = int(np.ceil(len(new_chunk) * self.min_observed_fraction))
            updated_features: list[str] = []
            movement_by_feature = {feature: 0.0 for feature in self.feature_names_}
            for feature in self.feature_names_:
                values = pd.to_numeric(new_chunk[feature], errors="coerce").to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                if values.size < required_new:
                    continue
                if update_policy == "guarded":
                    feature_score = scores[feature]
                    gate = update_gate_fraction * self.feature_thresholds_[feature]
                    if not np.isfinite(feature_score) or feature_score > gate:
                        continue

                old_reference = references[feature]
                # Blend matching quantiles rather than appending an ever-growing
                # history. This preserves a bounded empirical distribution.
                quantile_count = min(201, max(21, len(old_reference)))
                quantiles = np.linspace(0.0, 1.0, quantile_count)
                old_quantiles = np.quantile(old_reference, quantiles)
                new_quantiles = np.quantile(values, quantiles)
                new_reference = (
                    (1.0 - adaptation_rate) * old_quantiles
                    + adaptation_rate * new_quantiles
                )
                movement_by_feature[feature] = float(
                    wasserstein_distance(old_reference, new_reference)
                    / self.feature_scales_[feature]
                )
                references[feature] = new_reference
                updated_features.append(feature)

            # Incremental movement is the change caused by this window's accepted
            # update and is exactly zero for a feature/window with no accepted update.
            # Cumulative displacement is measured separately from the initial
            # reference and therefore remains nonzero between update events.
            reference_movements = [movement_by_feature[feature] for feature in self.feature_names_]
            reference_displacements = [
                float(
                    wasserstein_distance(
                        initial_references[feature], references[feature]
                    ) / self.feature_scales_[feature]
                )
                for feature in self.feature_names_
            ]
            # The chunk cursor advances even when a feature fails its gate. Thus
            # rejected observations are discarded, never retained for a later
            # passing window. Expose the exact chunk boundary for auditability.
            row["update_chunk_start_position"] = int(new_start)
            row["update_chunk_end_position"] = int(end)
            row["reference_updated_features"] = ",".join(updated_features)
            row["reference_updated_feature_count"] = int(len(updated_features))
            row["new_observations_used"] = int(len(new_chunk))
            row["max_reference_movement_training_sd"] = float(max(reference_movements))
            row["max_reference_displacement_from_initial_training_sd"] = float(
                max(reference_displacements)
            )
            prepared_rows.append(row)
            previous_end = end

        sustained_values = sustained_alert_mask(raw_alert_values, self.consecutive_windows)
        for row, sustained in zip(prepared_rows, sustained_values, strict=True):
            row["sustained_global_alert"] = bool(sustained)
        return pd.DataFrame(prepared_rows)

    def thresholds_frame(self) -> pd.DataFrame:
        """Return per-feature calibration thresholds and the global family-wise threshold."""
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before thresholds_frame()")
        rows = [
            {
                "feature": feature,
                "reference_scale": self.feature_scales_[feature],
                "feature_threshold": self.feature_thresholds_[feature],
                "global_threshold": self.global_threshold_,
                "threshold_quantile": self.threshold_quantile,
                "window_size": self.window_size,
                "step_size": self.step_size,
                "consecutive_windows": self.consecutive_windows,
            }
            for feature in self.feature_names_
        ]
        return pd.DataFrame(rows)
