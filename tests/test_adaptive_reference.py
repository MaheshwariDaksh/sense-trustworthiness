import numpy as np
import pandas as pd
import pytest

from scipy.stats import wasserstein_distance

from sensor_trust.drift import LabelBlindDistributionMonitor, _window_starts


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


def test_adaptive_step_size_one_is_explicit_single_observation_update_policy():
    monitor, _ = _fitted_monitor()
    monitor.step_size = 1
    stream = pd.DataFrame({
        "light": np.full(25, 100.0),
        "co2": np.full(25, 450.0),
    })

    scored = monitor.score_adaptive(stream, update_policy="unguarded")

    assert scored["new_observations_used"].iloc[0] == 20
    assert scored["new_observations_used"].iloc[1:].tolist() == [1] * (len(scored) - 1)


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



def test_rejected_adaptive_chunk_is_discarded_not_retried_in_later_update():
    rng = np.random.default_rng(10)
    reference = pd.DataFrame({"light": rng.normal(100.0, 5.0, 300)})
    calibration = pd.DataFrame({"light": rng.normal(100.0, 5.0, 240)})
    monitor = LabelBlindDistributionMonitor(
        window_size=20,
        step_size=10,
        threshold_quantile=0.95,
        consecutive_windows=2,
    ).fit(reference, calibration)
    stream = pd.DataFrame({
        "light": np.concatenate([np.full(20, 250.0), rng.normal(100.0, 5.0, 40)]),
    })
    initial_reference = monitor.reference_distributions_["light"].copy()
    feature_scale = monitor.feature_scales_["light"]

    scored = monitor.score_adaptive(
        stream,
        adaptation_rate=0.05,
        update_gate_fraction=0.99,
        update_policy="guarded",
    )
    gate = 0.99 * monitor.feature_thresholds_["light"]

    assert scored.iloc[0]["score__light"] > gate
    assert scored.iloc[1]["score__light"] > gate
    assert scored.iloc[2]["score__light"] <= gate
    assert scored.iloc[:2]["reference_updated_features"].eq("").all()
    assert scored.iloc[2]["reference_updated_features"] == "light"
    assert scored.iloc[:2]["max_reference_movement_training_sd"].eq(0.0).all()

    # The third update must contain only rows 30–39. If either rejected chunk
    # is retried, this independently computed empirical-Wasserstein movement
    # will differ from the value reported by the production scorer.
    quantile_count = min(201, max(21, len(initial_reference)))
    quantiles = np.linspace(0.0, 1.0, quantile_count)
    expected_reference = (
        0.95 * np.quantile(initial_reference, quantiles)
        + 0.05 * np.quantile(stream["light"].iloc[30:40], quantiles)
    )
    expected_movement = (
        wasserstein_distance(initial_reference, expected_reference) / feature_scale
    )
    assert scored.iloc[2]["max_reference_movement_training_sd"] == pytest.approx(
        expected_movement
    )
    assert scored["update_chunk_start_position"].tolist() == [0, 20, 30, 40, 50]
    assert scored["update_chunk_end_position"].tolist() == [19, 29, 39, 49, 59]
    assert scored["new_observations_used"].tolist() == [20, 10, 10, 10, 10]


def test_adaptive_reference_movement_is_zero_when_no_feature_is_updated():
    monitor, _ = _fitted_monitor()
    stream = pd.DataFrame({
        "light": np.full(40, np.nan),
        "co2": np.full(40, np.nan),
    })

    scored = monitor.score_adaptive(stream, update_policy="unguarded")

    assert scored["reference_updated_feature_count"].eq(0).all()
    assert scored["max_reference_movement_training_sd"].eq(0.0).all()


def test_adaptive_incremental_movement_is_zero_without_a_new_update_after_prior_adaptation():
    monitor, _ = _fitted_monitor()
    rng = np.random.default_rng(12)
    stream = pd.DataFrame({
        "light": np.concatenate([rng.normal(120.0, 5.0, 40), np.full(10, np.nan)]),
        "co2": np.concatenate([rng.normal(480.0, 20.0, 40), np.full(10, np.nan)]),
    })

    scored = monitor.score_adaptive(stream, update_policy="unguarded")
    final = scored.iloc[-1]

    assert scored["reference_updated_feature_count"].iloc[:-1].gt(0).any()
    assert final["reference_updated_feature_count"] == 0
    assert final["max_reference_movement_training_sd"] == 0.0
    assert final["max_reference_displacement_from_initial_training_sd"] > 0.0


def test_adaptive_end_aligned_final_window_consumes_only_remaining_seven_rows():
    rng = np.random.default_rng(11)
    reference = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 300),
        "co2": rng.normal(450.0, 20.0, 300),
    })
    calibration = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 240),
        "co2": rng.normal(450.0, 20.0, 240),
    })
    monitor = LabelBlindDistributionMonitor(
        window_size=60,
        step_size=15,
        threshold_quantile=0.95,
        consecutive_windows=2,
    ).fit(reference, calibration)
    stream = pd.DataFrame({
        "light": rng.normal(100.0, 5.0, 1702),
        "co2": rng.normal(450.0, 20.0, 1702),
    })

    scored = monitor.score_adaptive(stream, update_policy="unguarded")
    final = scored.iloc[-1]

    assert len(scored) == 111
    assert final["window_start_position"] == 1642
    assert final["window_end_position"] == 1701
    assert final["update_chunk_start_position"] == 1695
    assert final["update_chunk_end_position"] == 1701
    assert final["new_observations_used"] == 7
    assert scored["new_observations_used"].sum() == len(stream)


def test_window_starts_include_one_end_aligned_window_for_calibration_size():
    starts = _window_starts(1702, window_size=60, step_size=15)

    assert len(starts) == 111
    assert starts[-2:] == [1635, 1642]
    assert starts[-1] - starts[-2] == 7
    assert 60 - (starts[-1] - starts[-2]) == 53
