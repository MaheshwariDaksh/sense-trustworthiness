"""Calibrated unsupervised baselines for multivariate sensor anomaly scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class CalibratedAnomalyDetector(ABC):
    """Fit on a reference stream and calibrate a threshold on a disjoint stream."""

    def __init__(self, *, threshold_quantile: float = 0.99) -> None:
        if not 0.5 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be between 0.5 and 1.0")
        self.threshold_quantile = float(threshold_quantile)
        self.feature_names_: tuple[str, ...] = ()
        self.reference_medians_: pd.Series | None = None
        self.threshold_: float = float("nan")
        self.missing_fraction_threshold_: float = 0.0
        self.is_fitted_: bool = False

    @staticmethod
    def _validate(frame: pd.DataFrame, name: str, *, allow_missing: bool = False) -> None:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{name} must be a non-empty pandas DataFrame")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} must not contain duplicate feature names")
        bad = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
        if bad:
            raise TypeError(f"{name} contains non-numeric features: {bad}")
        values = frame.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"{name} must not contain infinite values")
        if not allow_missing and not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
        if allow_missing and np.isnan(values).all(axis=1).any():
            raise ValueError(f"{name} has a row with no observed features")

    def _impute(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.reference_medians_ is not None
        values = frame.to_numpy(dtype=float)
        return np.where(np.isfinite(values), values, self.reference_medians_.to_numpy())

    @abstractmethod
    def _fit_model(self, reference_values: np.ndarray) -> None:
        """Fit the method-specific unsupervised model."""

    @abstractmethod
    def _raw_score(self, values: np.ndarray) -> np.ndarray:
        """Return larger-is-more-anomalous raw scores."""

    def fit(self, reference_X: pd.DataFrame, calibration_X: pd.DataFrame):
        self._validate(reference_X, "reference_X")
        self._validate(calibration_X, "calibration_X", allow_missing=True)
        if list(reference_X.columns) != list(calibration_X.columns):
            raise ValueError("reference_X and calibration_X must have identical feature columns")
        if len(reference_X) < 30 or len(calibration_X) < 20:
            raise ValueError("reference and calibration streams are too short")
        self.feature_names_ = tuple(str(c) for c in reference_X.columns)
        self.reference_medians_ = reference_X.median(axis=0)
        self._fit_model(reference_X.to_numpy(dtype=float))
        calibration_values = self._impute(calibration_X)
        calibration_scores = self._raw_score(calibration_values)
        finite = np.isfinite(calibration_scores)
        if finite.sum() < 20:
            raise ValueError("Calibration stream produced fewer than 20 finite scores")
        self.threshold_ = float(np.quantile(
            calibration_scores[finite], self.threshold_quantile, method="higher"
        ))
        missing_fraction = calibration_X.isna().mean(axis=1).to_numpy(dtype=float)
        self.missing_fraction_threshold_ = float(np.quantile(
            missing_fraction, self.threshold_quantile, method="higher"
        ))
        self.is_fitted_ = True
        return self

    def score_samples(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("Detector must be fitted before score_samples()")
        self._validate(X, "X", allow_missing=True)
        if list(X.columns) != list(self.feature_names_):
            raise ValueError("X must have the fitted feature columns in identical order")
        scores = self._raw_score(self._impute(X))
        missing_fraction = X.isna().mean(axis=1).to_numpy(dtype=float)
        missing_alert = missing_fraction > self.missing_fraction_threshold_
        score_alert = scores > self.threshold_
        return pd.DataFrame({
            "anomaly_score": scores,
            "threshold": self.threshold_,
            "is_anomaly": score_alert | missing_alert,
            "score_alert": score_alert,
            "missingness_alert": missing_alert,
            "missing_sensor_fraction": missing_fraction,
        }, index=X.index)


class RobustZScoreDetector(CalibratedAnomalyDetector):
    """Maximum per-feature robust deviation from a reference median."""

    def __init__(self, *, threshold_quantile: float = 0.99) -> None:
        super().__init__(threshold_quantile=threshold_quantile)
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _fit_model(self, reference_values: np.ndarray) -> None:
        self.center_ = np.median(reference_values, axis=0)
        q25, q75 = np.quantile(reference_values, [0.25, 0.75], axis=0)
        scale = (q75 - q25) / 1.349
        std = np.std(reference_values, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, std)
        self.scale_ = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)

    def _raw_score(self, values: np.ndarray) -> np.ndarray:
        assert self.center_ is not None and self.scale_ is not None
        return np.max(np.abs((values - self.center_) / self.scale_), axis=1)


class IsolationForestDetector(CalibratedAnomalyDetector):
    """Isolation Forest with a threshold calibrated on a separate normal stream."""

    def __init__(
        self,
        *,
        threshold_quantile: float = 0.99,
        n_estimators: int = 300,
        random_state: int = 42,
    ) -> None:
        super().__init__(threshold_quantile=threshold_quantile)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.model_: IsolationForest | None = None

    def _fit_model(self, reference_values: np.ndarray) -> None:
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(reference_values)

    def _raw_score(self, values: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return -self.model_.score_samples(values)


class PCAReconstructionDetector(CalibratedAnomalyDetector):
    """PCA reconstruction-error detector with reference-only scaling."""

    def __init__(
        self,
        *,
        threshold_quantile: float = 0.99,
        retained_variance: float = 0.90,
    ) -> None:
        super().__init__(threshold_quantile=threshold_quantile)
        if not 0.0 < retained_variance < 1.0:
            raise ValueError("retained_variance must be between 0 and 1")
        self.retained_variance = float(retained_variance)
        self.scaler_: StandardScaler | None = None
        self.model_: PCA | None = None

    def _fit_model(self, reference_values: np.ndarray) -> None:
        self.scaler_ = StandardScaler().fit(reference_values)
        scaled = self.scaler_.transform(reference_values)
        n_components: float | int = self.retained_variance
        if scaled.shape[1] < 2:
            n_components = 1
        self.model_ = PCA(n_components=n_components, svd_solver="full", random_state=42).fit(scaled)

    def _raw_score(self, values: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.model_ is not None
        scaled = self.scaler_.transform(values)
        reconstruction = self.model_.inverse_transform(self.model_.transform(scaled))
        residual = scaled - reconstruction
        return np.mean(np.square(residual), axis=1)
