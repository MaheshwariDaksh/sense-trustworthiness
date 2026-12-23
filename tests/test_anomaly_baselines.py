import numpy as np
import pandas as pd
import pytest

from sensor_trust.anomaly_baselines import (
    IsolationForestDetector,
    PCAReconstructionDetector,
    RobustZScoreDetector,
)


def _frames(seed=13):
    rng = np.random.default_rng(seed)
    reference = pd.DataFrame(rng.normal(size=(500, 5)), columns=list("abcde"))
    calibration = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
    return reference, calibration


@pytest.mark.parametrize("detector", [RobustZScoreDetector, IsolationForestDetector, PCAReconstructionDetector])
def test_unsupervised_baselines_calibrate_without_labels_and_detect_large_deviations(detector):
    reference, calibration = _frames()
    model = detector(threshold_quantile=0.99).fit(reference, calibration)
    stream = calibration.iloc[:40].copy().reset_index(drop=True)
    stream.loc[20:, "a"] += 10.0
    scores = model.score_samples(stream)

    assert scores.loc[20:, "anomaly_score"].mean() > scores.loc[:19, "anomaly_score"].mean()
    assert scores.loc[20:, "is_anomaly"].any()


def test_baselines_flag_missing_sensor_values_separately():
    reference, calibration = _frames()
    model = RobustZScoreDetector().fit(reference, calibration)
    stream = calibration.iloc[:30].copy().reset_index(drop=True)
    stream.loc[5:10, "a"] = np.nan
    scores = model.score_samples(stream)

    assert scores.loc[5:10, "missingness_alert"].all()
    assert scores.loc[5:10, "is_anomaly"].all()


def test_baseline_validates_schema_and_requires_fit():
    reference, calibration = _frames()
    model = PCAReconstructionDetector()
    with pytest.raises(RuntimeError, match="fitted"):
        model.score_samples(calibration)
    model.fit(reference, calibration)
    with pytest.raises(ValueError, match="identical order"):
        model.score_samples(calibration.rename(columns={"a": "z"}))
