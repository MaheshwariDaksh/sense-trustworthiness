"""Reference-only finite-state transition diagnostics for sensor windows.

The monitor learns a small set of recurring window-level regimes from
label-free sensor data, records transitions observed within each reference
sequence, and calibrates an out-of-support distance threshold on a separate
chronological stream. It never updates the reference model while scoring.

This is a transparent finite-state baseline, not a reproduction of STAD or
another state-transition-aware anomaly detection system.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


class StateTransitionMonitor:
    """Summarise sensor windows and triage known, unseen and unsupported states.

    A *known transition* is a state-to-state edge observed in the reference
    sequences. An *unseen transition* is an edge absent from those sequences;
    it is shown for review but is not an anomaly alert by itself. An
    *unmatched persistent state candidate* is a run of windows whose
    summaries lie outside the calibration-distance threshold. These names
    describe statistical evidence only; they do not diagnose physical faults
    or prove that a new state is legitimate.

    Scoring is retrospective at the window level: a short unsupported run is
    called a transient excursion only after a return to its preceding state is
    observed. The fitted centroids and transition counts are never adapted.
    """

    def __init__(
        self,
        *,
        window_size: int = 60,
        n_states: int = 3,
        novelty_quantile: float = 0.99,
        min_transition_count: int = 1,
        persistence_windows: int = 3,
        random_state: int = 42,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        if n_states < 2:
            raise ValueError("n_states must be at least 2")
        if not 0.5 < novelty_quantile < 1.0:
            raise ValueError("novelty_quantile must be between 0.5 and 1.0")
        if min_transition_count < 1:
            raise ValueError("min_transition_count must be positive")
        if persistence_windows < 2:
            raise ValueError("persistence_windows must be at least 2")

        self.window_size = int(window_size)
        self.n_states = int(n_states)
        self.novelty_quantile = float(novelty_quantile)
        self.min_transition_count = int(min_transition_count)
        self.persistence_windows = int(persistence_windows)
        self.random_state = int(random_state)

        self.feature_names_: tuple[str, ...] = ()
        self.summary_columns_: tuple[str, ...] = ()
        self.summary_center_: np.ndarray | None = None
        self.summary_scale_: np.ndarray | None = None
        self.cluster_model_: KMeans | None = None
        self.state_centers_: np.ndarray | None = None
        self.reference_transition_counts_: np.ndarray | None = None
        self.transition_probabilities_: np.ndarray | None = None
        self.reference_state_counts_: np.ndarray | None = None
        self.novelty_threshold_: float = float("nan")
        self.calibration_distances_: np.ndarray = np.array([], dtype=float)
        self.is_fitted_ = False

    @staticmethod
    def _validate_frame(frame: pd.DataFrame, name: str) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{name} must not be empty")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} must not contain duplicate sensor columns")
        non_numeric = [column for column in frame if not pd.api.types.is_numeric_dtype(frame[column])]
        if non_numeric:
            raise TypeError(f"{name} contains non-numeric sensor columns: {non_numeric}")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite sensor values")

    def _window_summaries(self, frame: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        self._validate_frame(frame, name)
        if len(frame) < self.window_size:
            raise ValueError(
                f"{name} must contain at least one complete window of {self.window_size} rows"
            )

        rows: list[dict[str, float]] = []
        positions: list[dict[str, int]] = []
        for start in range(0, len(frame) - self.window_size + 1, self.window_size):
            end = start + self.window_size
            window = frame.iloc[start:end]
            medians = window.median(axis=0)
            q25 = window.quantile(0.25, axis=0)
            q75 = window.quantile(0.75, axis=0)
            summary: dict[str, float] = {}
            for feature in self.feature_names_ or tuple(frame.columns):
                summary[f"{feature}__median"] = float(medians[feature])
                summary[f"{feature}__iqr"] = float(q75[feature] - q25[feature])
            rows.append(summary)
            positions.append({"window_start": start, "window_end": end})

        summary_frame = pd.DataFrame(rows)
        position_frame = pd.DataFrame(positions)
        return summary_frame, position_frame

    @staticmethod
    def _robust_location_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        center = np.median(values, axis=0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        scale = (q75 - q25) / 1.349
        standard_deviation = np.std(values, axis=0, ddof=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, standard_deviation)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        return center.astype(float), scale.astype(float)

    def _transform_summary(self, summary: pd.DataFrame) -> np.ndarray:
        assert self.summary_center_ is not None
        assert self.summary_scale_ is not None
        return (summary.loc[:, self.summary_columns_].to_numpy(dtype=float) - self.summary_center_) / self.summary_scale_

    def _distances(self, scaled_values: np.ndarray, labels: np.ndarray) -> np.ndarray:
        assert self.state_centers_ is not None
        return np.linalg.norm(scaled_values - self.state_centers_[labels], axis=1)

    def fit(
        self,
        reference_sequences: Sequence[pd.DataFrame],
        calibration_X: pd.DataFrame,
    ) -> StateTransitionMonitor:
        """Fit regimes and observed transition counts on reference-only streams."""
        if not isinstance(reference_sequences, Sequence) or not reference_sequences:
            raise ValueError("reference_sequences must contain at least one DataFrame")
        self._validate_frame(calibration_X, "calibration_X")
        self.feature_names_ = tuple(str(column) for column in calibration_X.columns)
        if len(self.feature_names_) < 1:
            raise ValueError("at least one sensor feature is required")

        reference_summaries: list[pd.DataFrame] = []
        sequence_lengths: list[int] = []
        for sequence_index, sequence in enumerate(reference_sequences):
            self._validate_frame(sequence, f"reference_sequences[{sequence_index}]")
            if tuple(str(column) for column in sequence.columns) != self.feature_names_:
                raise ValueError("all reference and calibration streams must have identical sensor columns")
            summary, _ = self._window_summaries(sequence, f"reference_sequences[{sequence_index}]")
            reference_summaries.append(summary)
            sequence_lengths.append(len(summary))

        combined_reference = pd.concat(reference_summaries, ignore_index=True)
        if len(combined_reference) < 2:
            raise ValueError("reference data must contain at least two complete windows")
        self.summary_columns_ = tuple(combined_reference.columns)
        reference_values = combined_reference.to_numpy(dtype=float)
        self.summary_center_, self.summary_scale_ = self._robust_location_scale(reference_values)
        scaled_reference = (reference_values - self.summary_center_) / self.summary_scale_
        unique_windows = np.unique(np.round(scaled_reference, decimals=10), axis=0)
        cluster_count = min(self.n_states, len(unique_windows), len(scaled_reference))
        if cluster_count < 2:
            raise ValueError("reference windows must contain at least two distinct sensor states")

        self.cluster_model_ = KMeans(
            n_clusters=cluster_count,
            n_init=20,
            random_state=self.random_state,
        ).fit(scaled_reference)
        self.state_centers_ = self.cluster_model_.cluster_centers_.copy()
        reference_labels = self.cluster_model_.labels_.astype(int)
        self.reference_state_counts_ = np.bincount(reference_labels, minlength=cluster_count)

        # Count transitions within each chronological reference sequence only.
        # Never join the last window of one timestamp block to the next block.
        transition_counts = np.zeros((cluster_count, cluster_count), dtype=int)
        cursor = 0
        for length in sequence_lengths:
            labels = reference_labels[cursor:cursor + length]
            for previous, current in zip(labels[:-1], labels[1:], strict=True):
                transition_counts[int(previous), int(current)] += 1
            cursor += length
        self.reference_transition_counts_ = transition_counts
        smoothed = transition_counts.astype(float) + 1.0
        self.transition_probabilities_ = smoothed / smoothed.sum(axis=1, keepdims=True)

        calibration_summary, _ = self._window_summaries(calibration_X, "calibration_X")
        if len(calibration_summary) < 2:
            raise ValueError("calibration_X must contain at least two complete windows")
        scaled_calibration = self._transform_summary(calibration_summary)
        calibration_labels = self.cluster_model_.predict(scaled_calibration).astype(int)
        self.calibration_distances_ = self._distances(scaled_calibration, calibration_labels)
        self.novelty_threshold_ = float(
            np.quantile(self.calibration_distances_, self.novelty_quantile, method="higher")
        )
        self.is_fitted_ = True
        return self

    def score_samples(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return retrospective window-level state and transition diagnostics."""
        if not self.is_fitted_:
            raise RuntimeError("Monitor must be fitted before score_samples()")
        self._validate_frame(X, "X")
        if tuple(str(column) for column in X.columns) != self.feature_names_:
            raise ValueError("X must have the fitted sensor columns in identical order")

        summary, positions = self._window_summaries(X, "X")
        scaled = self._transform_summary(summary)
        assert self.cluster_model_ is not None
        assert self.reference_transition_counts_ is not None
        assert self.transition_probabilities_ is not None
        labels = self.cluster_model_.predict(scaled).astype(int)
        distances = self._distances(scaled, labels)
        novelty = distances > self.novelty_threshold_

        transition_from = np.full(len(labels), -1, dtype=int)
        transition_count = np.zeros(len(labels), dtype=int)
        transition_probability = np.full(len(labels), np.nan, dtype=float)
        transition_observed = np.zeros(len(labels), dtype=bool)
        for index in range(1, len(labels)):
            previous = int(labels[index - 1])
            current = int(labels[index])
            transition_from[index] = previous
            transition_count[index] = int(self.reference_transition_counts_[previous, current])
            transition_probability[index] = float(self.transition_probabilities_[previous, current])
            transition_observed[index] = transition_count[index] >= self.min_transition_count

        decisions = np.full(len(labels), "in_state", dtype=object)
        # Group adjacent unsupported windows. A return to the pre-event state
        # is only known retrospectively, which is disclosed in the class docs.
        novelty_positions = np.flatnonzero(novelty)
        if novelty_positions.size:
            run_start = int(novelty_positions[0])
            run_end = run_start
            runs: list[tuple[int, int]] = []
            for position in novelty_positions[1:]:
                position = int(position)
                if position == run_end + 1:
                    run_end = position
                else:
                    runs.append((run_start, run_end))
                    run_start = position
                    run_end = position
            runs.append((run_start, run_end))

            for start, end in runs:
                run_length = end - start + 1
                before_state = int(labels[start - 1]) if start > 0 else None
                after_state = int(labels[end + 1]) if end + 1 < len(labels) else None
                if run_length >= self.persistence_windows:
                    decision = "unmatched_persistent_state_candidate"
                elif before_state is not None and after_state == before_state:
                    decision = "transient_excursion_candidate"
                else:
                    decision = "short_unmatched_state_candidate"
                decisions[start:end + 1] = decision

        for index in range(1, len(labels)):
            if novelty[index] or labels[index] == labels[index - 1]:
                continue
            if transition_observed[index]:
                decisions[index] = "known_state_transition"
            else:
                decisions[index] = "unseen_state_transition_candidate"

        result = positions.copy()
        result["state_id"] = labels
        result["state_distance"] = distances
        result["novelty_threshold"] = self.novelty_threshold_
        result["novelty"] = novelty
        result["transition_from"] = transition_from
        result["transition_to"] = labels
        result["transition_count"] = transition_count
        result["transition_probability"] = transition_probability
        result["transition_observed"] = transition_observed
        result["decision"] = decisions
        result["candidate_alert"] = np.isin(
            decisions,
            [
                "transient_excursion_candidate",
                "short_unmatched_state_candidate",
                "unmatched_persistent_state_candidate",
            ],
        )
        result["transition_review"] = decisions == "unseen_state_transition_candidate"
        return result
