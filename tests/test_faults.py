import numpy as np
import pandas as pd
import pytest

from sensor_trust.faults import (
    inject_cell_missingness,
    inject_burst_dropout,
    inject_ramp_drift,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "S1_Temp": np.arange(10, dtype=float),
        "S5_CO2": np.arange(100, 110, dtype=float),
        "S6_PIR": [0, 1] * 5,
    })


def test_cell_missingness_is_deterministic_and_does_not_mutate_input():
    original = _frame()
    result_a = inject_cell_missingness(original, rate=0.2, seed=7)
    result_b = inject_cell_missingness(original, rate=0.2, seed=7)

    pd.testing.assert_frame_equal(result_a, result_b)
    pd.testing.assert_frame_equal(original, _frame())
    assert result_a.isna().sum().sum() > 0
    assert result_a.shape == original.shape


def test_cell_missingness_rejects_invalid_rate():
    with pytest.raises(ValueError):
        inject_cell_missingness(_frame(), rate=1.1, seed=1)


def test_burst_dropout_only_masks_requested_contiguous_rows():
    original = _frame()
    result = inject_burst_dropout(original, column="S5_CO2", start=3, length=4)

    assert result["S5_CO2"].iloc[3:7].isna().all()
    assert result["S5_CO2"].iloc[[0, 1, 2, 7, 8, 9]].notna().all()
    assert result["S1_Temp"].equals(original["S1_Temp"])
    assert original["S5_CO2"].notna().all()


def test_ramp_drift_changes_only_rows_at_or_after_start():
    original = _frame()
    result = inject_ramp_drift(original, column="S1_Temp", start=5, max_shift=2.0)

    np.testing.assert_allclose(result["S1_Temp"].iloc[:5], original["S1_Temp"].iloc[:5])
    assert result["S1_Temp"].iloc[5] == pytest.approx(original["S1_Temp"].iloc[5])
    assert result["S1_Temp"].iloc[-1] == pytest.approx(original["S1_Temp"].iloc[-1] + 2.0)
    assert original["S1_Temp"].equals(_frame()["S1_Temp"])


def test_ramp_drift_supports_a_physical_lower_bound_without_mutating_input():
    original = pd.DataFrame({"light": [3.0, 2.0, 1.0, 0.5]})

    result = inject_ramp_drift(
        original,
        column="light",
        start=1,
        max_shift=-1.5,
        lower_bound=0.0,
    )

    assert result["light"].tolist() == pytest.approx([3.0, 2.0, 0.25, 0.0])
    assert result["light"].ge(0.0).all()
    pd.testing.assert_frame_equal(original, pd.DataFrame({"light": [3.0, 2.0, 1.0, 0.5]}))


def test_ramp_drift_can_reach_target_by_ramp_end_and_hold_constant_afterward():
    original = pd.DataFrame({"light": [10.0] * 5})

    result = inject_ramp_drift(
        original,
        column="light",
        start=1,
        max_shift=-4.0,
        ramp_end=3,
        lower_bound=0.0,
    )

    assert result["light"].tolist() == pytest.approx([10.0, 10.0, 8.0, 6.0, 6.0])
