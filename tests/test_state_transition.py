import numpy as np
import pandas as pd
import pytest

from sensor_trust.state_transition import StateTransitionMonitor


def _window(level: float, *, rows: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(level, 0.05, size=(rows, 2))
    return pd.DataFrame(values, columns=["sensor_a", "sensor_b"])


def _sequence(levels: list[float], *, seed: int = 0) -> pd.DataFrame:
    return pd.concat(
        [_window(level, seed=seed + index) for index, level in enumerate(levels)],
        ignore_index=True,
    )


def _reference_sequences() -> list[pd.DataFrame]:
    return [
        _sequence([0, 0, 0, 10, 10, 10, 0, 0, 10, 10], seed=10),
        _sequence([0, 10, 10, 0, 0, 10], seed=30),
    ]


def _fitted_monitor(*, reference_sequences=None) -> StateTransitionMonitor:
    if reference_sequences is None:
        reference_sequences = _reference_sequences()
    calibration = _sequence([0, 0, 10, 10, 0, 0, 10, 10], seed=80)
    return StateTransitionMonitor(
        window_size=10,
        n_states=2,
        novelty_quantile=0.99,
        persistence_windows=3,
        random_state=7,
    ).fit(reference_sequences, calibration)


def test_observed_reference_transition_is_reported_as_a_known_state_transition():
    references = _reference_sequences()
    monitor = _fitted_monitor(reference_sequences=references)
    # Reuse two actual reference windows so support novelty cannot confound
    # the distinct transition-observation assertion.
    stream = pd.concat(
        [references[0].iloc[:10], references[0].iloc[30:40]], ignore_index=True
    )
    scored = monitor.score_samples(stream)

    assert scored.loc[1, "decision"] == "known_state_transition"
    assert bool(scored.loc[1, "transition_observed"])
    assert scored.loc[1, "transition_probability"] > 0.0


def test_one_window_out_of_support_excursion_that_returns_is_transient():
    monitor = _fitted_monitor()
    scored = monitor.score_samples(_sequence([0, 0, 30, 0, 0], seed=120))

    assert scored.loc[2, "decision"] == "transient_excursion_candidate"
    assert scored.loc[2, "novelty"]
    assert not scored.loc[3, "novelty"]


def test_persistent_unmatched_state_is_flagged_without_adapting_reference():
    monitor = _fitted_monitor()
    centers_before = monitor.state_centers_.copy()
    scored = monitor.score_samples(_sequence([0, 0, 30, 30, 30, 30], seed=140))

    assert scored.loc[2:5, "decision"].eq("unmatched_persistent_state_candidate").all()
    assert scored.loc[2:5, "novelty"].all()
    np.testing.assert_array_equal(monitor.state_centers_, centers_before)


def test_reference_sequence_boundaries_do_not_create_transitions():
    references = [
        _sequence([0, 0, 0, 0], seed=160),
        _sequence([10, 10, 10, 10], seed=180),
    ]
    monitor = _fitted_monitor(reference_sequences=references)
    stream = pd.concat(
        [references[0].iloc[:10], references[1].iloc[:10]], ignore_index=True
    )
    scored = monitor.score_samples(stream)

    assert scored.loc[1, "decision"] == "unseen_state_transition_candidate"
    assert not bool(scored.loc[1, "transition_observed"])
    assert bool(scored.loc[1, "transition_review"])
    assert not bool(scored.loc[1, "candidate_alert"])


def test_invalid_configuration_and_incomplete_sensor_windows_are_rejected():
    with pytest.raises(ValueError, match="window_size"):
        StateTransitionMonitor(window_size=0)

    monitor = _fitted_monitor()
    with pytest.raises(ValueError, match="at least one complete window"):
        monitor.score_samples(_window(0, rows=9))

    invalid = _sequence([0, 0], seed=220)
    invalid.loc[0, "sensor_a"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        monitor.score_samples(invalid)
