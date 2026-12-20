from pathlib import Path

import pandas as pd
import pytest

from sensor_trust.data import (
    SENSOR_FEATURES,
    TARGET_COLUMN,
    audit_dataset,
    load_dataset,
)


FIXTURE = Path(__file__).parent / "fixtures" / "mini_occupancy.csv"


def test_load_dataset_returns_sorted_sensor_features_and_target():
    bundle = load_dataset(FIXTURE)

    assert len(bundle.features) == 8
    assert list(bundle.features.columns) == list(SENSOR_FEATURES)
    assert bundle.target.name == TARGET_COLUMN
    assert bundle.timestamps.is_monotonic_increasing
    assert "S5_CO2_Slope" not in bundle.features.columns
    assert bundle.target.min() == 0
    assert bundle.target.max() == 3


def test_load_dataset_rejects_missing_required_columns(tmp_path):
    bad = pd.DataFrame({"Date": ["2017/12/22"], "Time": ["10:00:00"]})
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_dataset(path)


def test_audit_reports_quality_and_recording_dates():
    bundle = load_dataset(FIXTURE)
    audit = audit_dataset(bundle)

    assert audit["rows"] == 8
    assert audit["sensor_feature_count"] == 15
    assert audit["recording_date_count"] == 1
    assert audit["missing_sensor_cells"] == 0
    assert audit["target_counts"] == {"0": 3, "1": 2, "2": 2, "3": 1}
    assert "S5_CO2" in audit["feature_summary"]
    assert audit["pir_nonbinary_counts"]["S6_PIR"] == 0
