import numpy as np
import pandas as pd
import pytest

from sensor_trust.drift import LabelBlindDistributionMonitor


def _fitted_monitor():
    rng = np.random.default_rng(20261221)
    reference = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 300),
        "co2": rng.normal(450.0, 20.0, 300),
    })
    calibration = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 240),
        "co2": rng.normal(450.0, 20.0, 240),
    })
    return LabelBlindDistributionMonitor(
        window_size=20,
        step_size=10,
        threshold_quantile=0.95,
        consecutive_windows=2,
    ).fit(reference, calibration), reference


def test_guarded_adaptation_updates_safe_channels_without_mutating_fitted_baseline():
    monitor, _ = _fitted_monitor()
    original = {name: values.copy() for name, values in monitor.reference_distributions_.items()}
    rng = np.random.default_rng(7)
    stream = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 80),
        "co2": rng.normal(450.0, 20.0, 80),
    })

    scored = monitor.score_adaptive(stream, adaptation_rate=0.05, update_gate_fraction=0.75)

    assert scored["reference_updated_feature_count"].gt(0).any()
    assert scored["reference_updated_features"].str.len().gt(0).any()
    for feature, values in original.items():
        np.testing.assert_array_equal(monitor.reference_distributions_[feature], values)


def test_adaptive_update_uses_only_new_rows_after_first_overlapping_window():
    monitor, _ = _fitted_monitor()
    rng = np.random.default_rng(8)
    stream = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 50),
        "co2": rng.normal(450.0, 20.0, 50),
    })

    scored = monitor.score_adaptive(stream)

    assert scored["new_observations_used"].tolist() == [20, 10, 10, 10]


def test_guarded_adaptation_freezes_a_feature_that_exceeds_its_update_gate():
    monitor, _ = _fitted_monitor()
    rng = np.random.default_rng(9)
    stream = pd.DataFrame({
        "light": np.concatenate([rng.normal(100.0, 5.0, 20), np.full(60, 170.0)]),
        "co2": rng.normal(450.0, 20.0, 80),
    })

    scored = monitor.score_adaptive(stream, update_gate_fraction=0.75, update_policy="guarded")
    suspicious = scored.loc[scored["score__light"] > 0.75 * monitor.feature_thresholds_["light"]]

    assert not suspicious.empty
    assert suspicious["reference_updated_features"].map(
        lambda value: "light" not in value.split(",")
    ).all()


def test_unguarded_adaptation_updates_a_feature_even_when_it_is_suspicious():
    monitor, _ = _fitted_monitor()
    rng = np.random.default_rng(9)
    stream = pd.DataFrame({
        "light": np.concatenate([rng.normal(100.0, 5.0, 20), np.full(60, 170.0)]),
        "co2": rng.normal(450.0, 20.0, 80),
    })

    scored = monitor.score_adaptive(stream, update_policy="unguarded")
    suspicious = scored.loc[scored["score__light"] > monitor.feature_thresholds_["light"]]

    assert not suspicious.empty
    assert suspicious["reference_updated_features"].map(
        lambda value: "light" in value.split(",")
    ).all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"adaptation_rate": 0.0}, "adaptation_rate"),
        ({"adaptation_rate": 1.1}, "adaptation_rate"),
        ({"update_gate_fraction": 0.0}, "update_gate_fraction"),
        ({"update_gate_fraction": 1.0}, "update_gate_fraction"),
        ({"update_policy": "automatic"}, "update_policy"),
    ],
)
def test_adaptive_scoring_validates_adaptation_configuration(kwargs, message):
    monitor, _ = _fitted_monitor()
    stream = pd.DataFrame({"light": np.ones(30) * 100, "co2": np.ones(30) * 450})

    with pytest.raises(ValueError, match=message):
        monitor.score_adaptive(stream, **kwargs)
