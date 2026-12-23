import numpy as np
import pandas as pd
import pytest

from sensor_trust.invariants import PairwiseInvariantMonitor


def _related_frames(seed=7, n_reference=800, n_calibration=240):
    rng = np.random.default_rng(seed)
    x_ref = rng.normal(100.0, 8.0, n_reference)
    z_ref = rng.normal(20.0, 2.0, n_reference)
    reference = pd.DataFrame({
        "light_a": x_ref,
        "light_b": 1.8 * x_ref + rng.normal(0.0, 1.4, n_reference),
        "temperature": 24.0 + 0.15 * z_ref + rng.normal(0.0, 0.05, n_reference),
        "noise": rng.normal(0.0, 1.0, n_reference),
    })
    x_cal = rng.normal(100.0, 8.0, n_calibration)
    z_cal = rng.normal(20.0, 2.0, n_calibration)
    calibration = pd.DataFrame({
        "light_a": x_cal,
        "light_b": 1.8 * x_cal + rng.normal(0.0, 1.4, n_calibration),
        "temperature": 24.0 + 0.15 * z_cal + rng.normal(0.0, 0.05, n_calibration),
        "noise": rng.normal(0.0, 1.0, n_calibration),
    })
    return reference, calibration


def test_learns_readable_pairwise_equations_without_labels():
    reference, calibration = _related_frames()
    monitor = PairwiseInvariantMonitor(
        min_abs_correlation=0.55,
        max_invariants=8,
        threshold_quantile=0.99,
    ).fit(reference, calibration)

    library = monitor.invariant_library()

    assert not library.empty
    assert library["equation"].str.contains("≈").all()
    assert {"feature_x", "feature_y", "slope", "intercept", "spearman_rho"}.issubset(library.columns)
    assert all("target" not in name.lower() and "label" not in name.lower() for name in monitor.feature_names_)


def test_detects_sensor_relationship_break_and_explains_responsible_equation():
    reference, calibration = _related_frames()
    monitor = PairwiseInvariantMonitor(
        min_abs_correlation=0.55,
        max_invariants=8,
        threshold_quantile=0.99,
    ).fit(reference, calibration)

    normal = calibration.iloc[:50].copy().reset_index(drop=True)
    corrupted = normal.copy()
    corrupted.loc[30:, "light_b"] += 35.0
    scored = monitor.score_samples(corrupted)

    assert scored.loc[30:, "is_anomaly"].mean() > scored.loc[:29, "is_anomaly"].mean()
    assert scored.loc[30:, "invariant_alert"].any()
    assert scored.loc[30:, "top_invariant_equation"].str.contains("light_b").any()
    explanation = monitor.explain_row(corrupted.iloc[35], top_k=3)
    assert not explanation.empty
    assert explanation.iloc[0]["standardized_residual"] >= explanation.iloc[-1]["standardized_residual"]


def test_missing_sensor_values_are_reported_as_a_distinct_alert_reason():
    reference, calibration = _related_frames()
    monitor = PairwiseInvariantMonitor(max_invariants=8).fit(reference, calibration)
    stream = calibration.iloc[:40].copy().reset_index(drop=True)
    stream.loc[10:20, "light_a"] = np.nan

    scored = monitor.score_samples(stream)

    assert scored.loc[10:20, "missingness_alert"].all()
    assert scored.loc[10:20, "is_anomaly"].all()
    assert scored.loc[10:20, "alert_reason"].eq("missing_sensor_values").all()


def test_regime_conditioned_invariants_reduce_scores_on_two_known_normal_relations():
    rng = np.random.default_rng(11)
    n = 1200
    regime = rng.integers(0, 2, size=n)
    x = np.where(regime == 0, rng.normal(-5.0, 0.55, n), rng.normal(5.0, 0.55, n))
    y = np.where(regime == 0, 2.0 * x, 3.0 * x + 8.0) + rng.normal(0, 0.12, n)
    z = rng.normal(50.0, 0.4, n)
    reference = pd.DataFrame({"x": x, "y": y, "z": z})

    regime_cal = rng.integers(0, 2, size=360)
    x_cal = np.where(regime_cal == 0, rng.normal(-5.0, 0.55, 360), rng.normal(5.0, 0.55, 360))
    y_cal = np.where(regime_cal == 0, 2.0 * x_cal, 3.0 * x_cal + 8.0) + rng.normal(0, 0.12, 360)
    calibration = pd.DataFrame({"x": x_cal, "y": y_cal, "z": rng.normal(50.0, 0.4, 360)})

    stream_regime = np.tile([0, 1], 150)
    x_stream = np.where(stream_regime == 0, rng.normal(-5.0, 0.55, 300), rng.normal(5.0, 0.55, 300))
    y_stream = np.where(stream_regime == 0, 2.0 * x_stream, 3.0 * x_stream + 8.0) + rng.normal(0, 0.12, 300)
    stream = pd.DataFrame({"x": x_stream, "y": y_stream, "z": rng.normal(50.0, 0.4, 300)})

    global_monitor = PairwiseInvariantMonitor(
        min_abs_correlation=0.4, max_invariants=4, threshold_quantile=0.99, regime_count=1
    ).fit(reference, calibration)
    regime_monitor = PairwiseInvariantMonitor(
        min_abs_correlation=0.4,
        max_invariants=4,
        threshold_quantile=0.99,
        regime_count=2,
        min_regime_rows=80,
        random_state=11,
    ).fit(reference, calibration)

    global_scores = global_monitor.score_samples(stream)["anomaly_score"].mean()
    regime_scores = regime_monitor.score_samples(stream)["anomaly_score"].mean()

    assert regime_monitor.regime_count_ == 2
    assert regime_monitor.regime_fallbacks_ == {0: False, 1: False}
    assert regime_scores < global_scores


def test_requires_same_feature_schema_and_complete_reference_data():
    reference, calibration = _related_frames()
    monitor = PairwiseInvariantMonitor(max_invariants=8)

    with pytest.raises(ValueError, match="identical feature columns"):
        monitor.fit(reference, calibration.rename(columns={"noise": "other"}))

    corrupted_reference = reference.copy()
    corrupted_reference.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="only finite"):
        monitor.fit(corrupted_reference, calibration)


def test_rejects_non_numeric_and_duplicate_feature_columns():
    reference, calibration = _related_frames()
    bad = reference.copy()
    bad["text"] = "x"
    with pytest.raises(TypeError, match="non-numeric"):
        PairwiseInvariantMonitor().fit(bad, bad)

    duplicate = pd.DataFrame(np.ones((100, 2)), columns=["x", "x"])
    with pytest.raises(ValueError, match="duplicate"):
        PairwiseInvariantMonitor().fit(duplicate, duplicate)


def test_scoring_requires_fit_and_known_feature_schema():
    reference, calibration = _related_frames()
    monitor = PairwiseInvariantMonitor(max_invariants=8)
    with pytest.raises(RuntimeError, match="fitted"):
        monitor.score_samples(calibration)
    monitor.fit(reference, calibration)
    with pytest.raises(ValueError, match="fitted sensor feature columns"):
        monitor.score_samples(calibration.rename(columns={"noise": "other"}))
