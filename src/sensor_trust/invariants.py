"""Interpretable, label-blind anomaly monitoring from cross-sensor invariants.

The detector learns compact affine relationships between correlated sensor
channels on a reference stream. Its anomaly score is the largest robustly
standardised residual from those relationships. Optional unsupervised regimes
allow different normal relationships in different parts of the reference stream.

This is an independent, deliberately lightweight invariant baseline. It is not
an implementation or reproduction of SYRAN or DEAN.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor


@dataclass(frozen=True)
class LinearInvariant:
    """A readable affine relationship learned from a reference regime."""

    invariant_id: str
    feature_x: str
    feature_y: str
    slope: float
    intercept: float
    residual_center: float
    residual_scale: float
    spearman_rho: float
    equation: str


class PairwiseInvariantMonitor:
    """Label-blind anomaly monitor based on interpretable sensor relationships.

    Parameters
    ----------
    min_abs_correlation:
        Minimum absolute Spearman correlation for a pair to be considered.
    max_invariants:
        Maximum number of pairwise equations retained per regime.
    max_pairs_per_feature:
        Maximum number of selected equations in which any feature may appear.
    threshold_quantile:
        Quantile of calibration-stream maximum residual scores used for the alert
        threshold. Calibration labels are never accepted or used.
    regime_count:
        Number of unsupervised reference regimes. One disables regime clustering.
    min_regime_rows:
        Minimum reference rows needed to fit a regime-specific equation library.
    min_calibration_rows:
        Minimum calibration rows in a regime before its threshold is calibrated
        separately; smaller regimes use the global calibration threshold.
    random_state:
        Reproducible KMeans seed for regime discovery.
    """

    def __init__(
        self,
        *,
        min_abs_correlation: float = 0.45,
        max_invariants: int = 24,
        max_pairs_per_feature: int = 4,
        threshold_quantile: float = 0.99,
        regime_count: int = 1,
        min_regime_rows: int = 80,
        min_calibration_rows: int = 25,
        random_state: int = 42,
    ) -> None:
        if not 0.0 < min_abs_correlation < 1.0:
            raise ValueError("min_abs_correlation must be in (0, 1)")
        if max_invariants < 1 or max_pairs_per_feature < 1:
            raise ValueError("invariant and per-feature limits must be positive")
        if not 0.5 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be between 0.5 and 1.0")
        if regime_count < 1:
            raise ValueError("regime_count must be at least 1")
        if min_regime_rows < 30 or min_calibration_rows < 5:
            raise ValueError("regime and calibration minimums are too small")

        self.min_abs_correlation = float(min_abs_correlation)
        self.max_invariants = int(max_invariants)
        self.max_pairs_per_feature = int(max_pairs_per_feature)
        self.threshold_quantile = float(threshold_quantile)
        self.requested_regime_count = int(regime_count)
        self.min_regime_rows = int(min_regime_rows)
        self.min_calibration_rows = int(min_calibration_rows)
        self.random_state = int(random_state)

        self.feature_names_: tuple[str, ...] = ()
        self.reference_medians_: pd.Series | None = None
        self.reference_scales_: pd.Series | None = None
        self.cluster_model_: KMeans | None = None
        self.regime_count_: int = 1
        self.regime_invariants_: dict[int, tuple[LinearInvariant, ...]] = {}
        self.regime_fallbacks_: dict[int, bool] = {}
        self.thresholds_: dict[int, float] = {}
        self.global_threshold_: float = float("nan")
        self.missing_fraction_threshold_: float = 0.0
        self.calibration_scores_: pd.DataFrame = pd.DataFrame()
        self.is_fitted_: bool = False

    @staticmethod
    def _validate_frame(
        frame: pd.DataFrame,
        name: str,
        *,
        allow_missing: bool = False,
    ) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{name} must not be empty")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} must not contain duplicate feature names")
        non_numeric = [col for col in frame if not pd.api.types.is_numeric_dtype(frame[col])]
        if non_numeric:
            raise TypeError(f"{name} contains non-numeric features: {non_numeric}")
        values = frame.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"{name} must not contain infinite values")
        if not allow_missing and not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite sensor values")
        if allow_missing and np.isnan(values).all(axis=1).any():
            raise ValueError(f"{name} contains a row with no observed sensor values")

    @staticmethod
    def _robust_location_scale(values: np.ndarray) -> tuple[float, float]:
        median = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = float((q75 - q25) / 1.349)
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = float(np.std(values, ddof=0))
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
        return median, scale

    def _fit_invariant_library(self, frame: pd.DataFrame, regime_id: int) -> tuple[LinearInvariant, ...]:
        candidates: list[tuple[float, str, str, float, float, float, float]] = []
        columns = list(self.feature_names_)

        for feature_x, feature_y in combinations(columns, 2):
            x = frame[feature_x].to_numpy(dtype=float)
            y = frame[feature_y].to_numpy(dtype=float)
            rho_result = spearmanr(x, y)
            rho = float(rho_result.statistic)
            if not np.isfinite(rho) or abs(rho) < self.min_abs_correlation:
                continue
            x_median, x_scale = self._robust_location_scale(x)
            y_median, y_scale = self._robust_location_scale(y)
            x_scaled = (x - x_median) / x_scale
            y_scaled = (y - y_median) / y_scale

            estimator = HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=300, tol=1e-6)
            try:
                estimator.fit(x_scaled.reshape(-1, 1), y_scaled)
            except (ValueError, FloatingPointError):
                continue

            slope = float(estimator.coef_[0] * y_scale / x_scale)
            intercept = float(y_median + y_scale * estimator.intercept_ - slope * x_median)
            if not np.isfinite(slope) or not np.isfinite(intercept):
                continue
            residuals = y - (intercept + slope * x)
            residual_center = float(np.median(residuals))
            residual_mad = float(1.4826 * np.median(np.abs(residuals - residual_center)))
            residual_iqr = float(np.subtract(*np.quantile(residuals, [0.75, 0.25])) / 1.349)
            floor = 1e-6 * max(1.0, abs(y_median))
            residual_scale = max(residual_mad, residual_iqr, floor)
            candidates.append((abs(rho), feature_x, feature_y, slope, intercept,
                               residual_center, residual_scale))

        candidates.sort(key=lambda item: item[0], reverse=True)
        feature_usage = dict.fromkeys(columns, 0)
        selected: list[LinearInvariant] = []
        for _, feature_x, feature_y, slope, intercept, residual_center, residual_scale in candidates:
            if (feature_usage[feature_x] >= self.max_pairs_per_feature
                    or feature_usage[feature_y] >= self.max_pairs_per_feature):
                continue
            rho = float(spearmanr(frame[feature_x], frame[feature_y]).statistic)
            equation = f"{feature_y} ≈ {slope:.6g} × {feature_x} {intercept:+.6g}"
            selected.append(LinearInvariant(
                invariant_id=f"r{regime_id:02d}_i{len(selected) + 1:02d}",
                feature_x=feature_x,
                feature_y=feature_y,
                slope=slope,
                intercept=intercept,
                residual_center=residual_center,
                residual_scale=residual_scale,
                spearman_rho=rho,
                equation=equation,
            ))
            feature_usage[feature_x] += 1
            feature_usage[feature_y] += 1
            if len(selected) >= self.max_invariants:
                break

        if not selected:
            raise ValueError(
                f"No sensor relationships met min_abs_correlation={self.min_abs_correlation:.3f}"
            )
        return tuple(selected)

    def _assign_regimes(self, frame: pd.DataFrame) -> np.ndarray:
        if self.cluster_model_ is None:
            return np.zeros(len(frame), dtype=int)
        assert self.reference_medians_ is not None
        assert self.reference_scales_ is not None
        values = frame.to_numpy(dtype=float)
        imputed = np.where(np.isfinite(values), values, self.reference_medians_.to_numpy())
        scaled = (imputed - self.reference_medians_.to_numpy()) / self.reference_scales_.to_numpy()
        return self.cluster_model_.predict(scaled).astype(int)

    def _raw_scores(
        self,
        frame: pd.DataFrame,
        regimes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = frame.to_numpy(dtype=float)
        scores = np.full(len(frame), np.nan, dtype=float)
        top_indices = np.full(len(frame), -1, dtype=int)
        valid_counts = np.zeros(len(frame), dtype=int)

        for regime_id in np.unique(regimes):
            row_indices = np.flatnonzero(regimes == regime_id)
            invariants = self.regime_invariants_[int(regime_id)]
            if not invariants:
                continue
            local_scores = np.full((len(row_indices), len(invariants)), np.nan, dtype=float)
            for invariant_index, invariant in enumerate(invariants):
                x_index = self.feature_names_.index(invariant.feature_x)
                y_index = self.feature_names_.index(invariant.feature_y)
                x = values[row_indices, x_index]
                y = values[row_indices, y_index]
                valid = np.isfinite(x) & np.isfinite(y)
                residual = y[valid] - (invariant.intercept + invariant.slope * x[valid])
                local_scores[valid, invariant_index] = (
                    np.abs(residual - invariant.residual_center) / invariant.residual_scale
                )
            valid_counts[row_indices] = np.isfinite(local_scores).sum(axis=1)
            local_max = np.full(len(row_indices), np.nan, dtype=float)
            local_top = np.full(len(row_indices), -1, dtype=int)
            for i in range(len(row_indices)):
                finite = np.flatnonzero(np.isfinite(local_scores[i]))
                if finite.size:
                    best = finite[int(np.argmax(local_scores[i, finite]))]
                    local_max[i] = local_scores[i, best]
                    local_top[i] = best
            scores[row_indices] = local_max
            top_indices[row_indices] = local_top
        return scores, top_indices, valid_counts

    def fit(self, reference_X: pd.DataFrame, calibration_X: pd.DataFrame) -> PairwiseInvariantMonitor:
        """Learn sensor relationships and calibrate a label-blind alert threshold."""
        self._validate_frame(reference_X, "reference_X")
        self._validate_frame(calibration_X, "calibration_X", allow_missing=True)
        if list(reference_X.columns) != list(calibration_X.columns):
            raise ValueError("reference_X and calibration_X must have identical feature columns in order")
        if reference_X.shape[1] < 2:
            raise ValueError("At least two sensor features are required")
        if len(reference_X) < self.min_regime_rows:
            raise ValueError(f"reference_X must contain at least {self.min_regime_rows} rows")
        if len(calibration_X) < self.min_calibration_rows:
            raise ValueError(f"calibration_X must contain at least {self.min_calibration_rows} rows")

        self.feature_names_ = tuple(str(c) for c in reference_X.columns)
        values = reference_X.to_numpy(dtype=float)
        medians = np.median(values, axis=0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        scales = (q75 - q25) / 1.349
        stds = np.std(values, axis=0)
        scales = np.where(np.isfinite(scales) & (scales > 1e-12), scales, stds)
        scales = np.where(np.isfinite(scales) & (scales > 1e-12), scales, 1.0)
        self.reference_medians_ = pd.Series(medians, index=self.feature_names_)
        self.reference_scales_ = pd.Series(scales, index=self.feature_names_)

        max_clusters = max(1, len(reference_X) // self.min_regime_rows)
        actual_regimes = min(self.requested_regime_count, max_clusters)
        if actual_regimes > 1:
            scaled = (values - medians) / scales
            self.cluster_model_ = KMeans(
                n_clusters=actual_regimes,
                n_init=10,
                random_state=self.random_state,
            ).fit(scaled)
            ref_regimes = self.cluster_model_.labels_.astype(int)
        else:
            self.cluster_model_ = None
            ref_regimes = np.zeros(len(reference_X), dtype=int)
        self.regime_count_ = int(len(np.unique(ref_regimes)))

        global_library = self._fit_invariant_library(reference_X, regime_id=-1)
        self.regime_invariants_ = {}
        self.regime_fallbacks_ = {}
        for regime_id in range(self.regime_count_):
            local_reference = reference_X.iloc[np.flatnonzero(ref_regimes == regime_id)]
            try:
                if len(local_reference) < self.min_regime_rows:
                    raise ValueError("too few reference rows for a regime-specific library")
                library = self._fit_invariant_library(local_reference, regime_id=regime_id)
                if len(library) < 1:
                    raise ValueError("no stable invariants for a regime-specific library")
                self.regime_invariants_[regime_id] = library
                self.regime_fallbacks_[regime_id] = False
            except ValueError:
                self.regime_invariants_[regime_id] = global_library
                self.regime_fallbacks_[regime_id] = True

        calibration_regimes = self._assign_regimes(calibration_X)
        calibration_raw, _, _ = self._raw_scores(calibration_X, calibration_regimes)
        missing_fraction = calibration_X.isna().mean(axis=1).to_numpy(dtype=float)
        finite_calibration = np.isfinite(calibration_raw)
        if finite_calibration.sum() < self.min_calibration_rows:
            raise ValueError("Calibration stream has too few rows with scoreable invariants")
        self.global_threshold_ = float(np.quantile(
            calibration_raw[finite_calibration], self.threshold_quantile, method="higher"
        ))
        self.thresholds_ = {}
        for regime_id in range(self.regime_count_):
            mask = (calibration_regimes == regime_id) & np.isfinite(calibration_raw)
            if mask.sum() >= self.min_calibration_rows:
                self.thresholds_[regime_id] = float(np.quantile(
                    calibration_raw[mask], self.threshold_quantile, method="higher"
                ))
            else:
                self.thresholds_[regime_id] = self.global_threshold_
        self.missing_fraction_threshold_ = float(
            np.quantile(missing_fraction, self.threshold_quantile, method="higher")
        )
        self.calibration_scores_ = pd.DataFrame({
            "regime_id": calibration_regimes,
            "invariant_score": calibration_raw,
            "missing_sensor_fraction": missing_fraction,
        }, index=calibration_X.index)
        self.is_fitted_ = True
        return self

    def score_samples(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return anomaly scores and the most responsible readable invariant.

        A row with missing sensor values is explicitly flagged when its missing
        fraction exceeds the calibration-stream missingness threshold. Missing
        values are not silently imputed for invariant scoring; only regime
        assignment uses reference medians to select the closest known regime.
        """
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before score_samples()")
        self._validate_frame(X, "X", allow_missing=True)
        if list(X.columns) != list(self.feature_names_):
            raise ValueError("X must have the fitted sensor feature columns in identical order")
        regimes = self._assign_regimes(X)
        raw_scores, top_indices, valid_counts = self._raw_scores(X, regimes)
        missing_fraction = X.isna().mean(axis=1).to_numpy(dtype=float)
        thresholds = np.asarray([self.thresholds_[int(r)] for r in regimes], dtype=float)
        missing_alert = missing_fraction > self.missing_fraction_threshold_
        invariant_alert = np.isfinite(raw_scores) & (raw_scores > thresholds)
        is_anomaly = missing_alert | invariant_alert

        top_ids: list[str] = []
        top_equations: list[str] = []
        top_pairs: list[str] = []
        for regime_id, top_index in zip(regimes, top_indices, strict=True):
            library = self.regime_invariants_[int(regime_id)]
            if top_index < 0:
                top_ids.append("")
                top_equations.append("")
                top_pairs.append("")
            else:
                invariant = library[int(top_index)]
                top_ids.append(invariant.invariant_id)
                top_equations.append(invariant.equation)
                top_pairs.append(f"{invariant.feature_x} / {invariant.feature_y}")

        reasons = np.where(
            missing_alert & invariant_alert,
            "missingness_and_invariant_violation",
            np.where(
                missing_alert,
                "missing_sensor_values",
                np.where(invariant_alert, "cross_sensor_invariant_violation", "none"),
            ),
        )
        return pd.DataFrame({
            "regime_id": regimes,
            "anomaly_score": raw_scores,
            "threshold": thresholds,
            "is_anomaly": is_anomaly,
            "invariant_alert": invariant_alert,
            "missingness_alert": missing_alert,
            "missing_sensor_fraction": missing_fraction,
            "valid_invariant_count": valid_counts,
            "top_invariant_id": top_ids,
            "top_invariant_pair": top_pairs,
            "top_invariant_equation": top_equations,
            "alert_reason": reasons,
        }, index=X.index)

    def invariant_library(self) -> pd.DataFrame:
        """Return the human-readable equations used by each regime."""
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before invariant_library()")
        rows: list[dict[str, Any]] = []
        for regime_id, library in sorted(self.regime_invariants_.items()):
            for invariant in library:
                rows.append({
                    "regime_id": regime_id,
                    "regime_library_fallback": self.regime_fallbacks_[regime_id],
                    **asdict(invariant),
                })
        return pd.DataFrame(rows)

    def explain_row(self, row: pd.Series | pd.DataFrame, *, top_k: int = 5) -> pd.DataFrame:
        """Rank the invariant residuals for a single row without using labels."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if isinstance(row, pd.Series):
            frame = row.to_frame().T
        else:
            frame = row
        if len(frame) != 1:
            raise ValueError("explain_row expects exactly one observation")
        scores = self.score_samples(frame).iloc[0]
        regime_id = int(scores["regime_id"])
        library = self.regime_invariants_[regime_id]
        values = frame.iloc[0]
        explanations = []
        for invariant in library:
            x = float(values[invariant.feature_x]) if pd.notna(values[invariant.feature_x]) else np.nan
            y = float(values[invariant.feature_y]) if pd.notna(values[invariant.feature_y]) else np.nan
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            expected_y = invariant.intercept + invariant.slope * x
            residual = y - expected_y
            standardized = abs(residual - invariant.residual_center) / invariant.residual_scale
            explanations.append({
                "invariant_id": invariant.invariant_id,
                "feature_x": invariant.feature_x,
                "feature_y": invariant.feature_y,
                "feature_pair": f"{invariant.feature_x} / {invariant.feature_y}",
                "equation": invariant.equation,
                "observed_feature_x": x,
                "observed_feature_y": y,
                "expected_feature_y": float(expected_y),
                "observed_residual": float(residual),
                "standardized_residual": float(standardized),
                "spearman_rho": invariant.spearman_rho,
            })
        return pd.DataFrame(explanations).sort_values(
            "standardized_residual", ascending=False
        ).head(top_k).reset_index(drop=True)
