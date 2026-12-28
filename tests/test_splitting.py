import numpy as np
import pandas as pd

from sensor_trust.splitting import chronological_split


def test_chronological_split_preserves_order_and_has_no_overlap():
    X = pd.DataFrame({"x": np.arange(100)})
    y = pd.Series(np.arange(100) % 4, name="target")
    times = pd.date_range("2020-01-01", periods=100, freq="min")

    split = chronological_split(X, y, times, train_fraction=0.6, validation_fraction=0.2, gap=2)

    assert split.train_X.index.max() < split.validation_X.index.min()
    assert split.validation_X.index.max() < split.test_X.index.min()
    assert len(split.train_X) + len(split.validation_X) + len(split.test_X) == 96
    assert split.train_time.max() < split.validation_time.min()
    assert split.validation_time.max() < split.test_time.min()


def test_chronological_split_uses_all_rows_when_gap_is_zero():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(np.arange(20) % 4)
    times = pd.date_range("2020-01-01", periods=20, freq="min")

    split = chronological_split(X, y, times, train_fraction=0.6, validation_fraction=0.2, gap=0)

    assert len(split.train_X) + len(split.validation_X) + len(split.test_X) == 20


def test_chronological_split_keeps_duplicate_timestamps_in_one_partition():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(np.arange(20) % 4)
    times = pd.Series(pd.date_range("2020-01-01", periods=20, freq="min"))
    duplicate = pd.Timestamp("2020-01-01 00:09:00")
    times.iloc[9:12] = duplicate

    split = chronological_split(X, y, times, train_fraction=0.50, validation_fraction=0.25)

    train_timestamps = set(split.train_time)
    validation_timestamps = set(split.validation_time)
    test_timestamps = set(split.test_time)
    assert train_timestamps.isdisjoint(validation_timestamps)
    assert validation_timestamps.isdisjoint(test_timestamps)
    duplicate_membership = sum(
        duplicate in timestamps for timestamps in (train_timestamps, validation_timestamps, test_timestamps)
    )
    assert duplicate_membership == 1


def test_duplicate_groups_at_training_and_validation_boundaries_stay_whole():
    X = pd.DataFrame({"x": np.arange(30)})
    y = pd.Series(np.arange(30) % 4)
    times = pd.Series(pd.date_range("2020-01-01", periods=30, freq="min"))
    times.iloc[17:20] = times.iloc[17]
    times.iloc[23:26] = times.iloc[23]

    split = chronological_split(X, y, times, train_fraction=0.60, validation_fraction=0.20)

    partitions = [set(split.train_time), set(split.validation_time), set(split.test_time)]
    assert all(left.isdisjoint(right) for index, left in enumerate(partitions) for right in partitions[index + 1 :])
    assert times.iloc[17] in partitions[1]
    assert times.iloc[23] in partitions[2]


def test_duplicate_groups_remain_isolated_when_purge_gaps_are_present():
    X = pd.DataFrame({"x": np.arange(40)})
    y = pd.Series(np.arange(40) % 4)
    times = pd.Series(pd.date_range("2020-01-01", periods=40, freq="min"))
    times.iloc[23:26] = times.iloc[23]
    times.iloc[31:34] = times.iloc[31]

    split = chronological_split(X, y, times, train_fraction=0.60, validation_fraction=0.20, gap=2)

    partitions = [set(split.train_time), set(split.validation_time), set(split.test_time)]
    assert all(left.isdisjoint(right) for index, left in enumerate(partitions) for right in partitions[index + 1 :])
    assert len(split.train_X) + len(split.validation_X) + len(split.test_X) == 36


def test_duplicate_boundary_movement_that_empties_partition_is_rejected():
    import pytest

    X = pd.DataFrame({"x": np.arange(10)})
    y = pd.Series(np.arange(10))
    times = pd.Series([pd.Timestamp("2020-01-01")] * 8 + list(pd.date_range("2020-01-02", periods=2)))

    with pytest.raises(ValueError, match="empty partition"):
        chronological_split(X, y, times, train_fraction=0.60, validation_fraction=0.20)


def test_normal_unique_timestamps_keep_expected_fraction_boundaries():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series(np.arange(20))
    times = pd.Series(pd.date_range("2020-01-01", periods=20, freq="min"))

    split = chronological_split(X, y, times, train_fraction=0.60, validation_fraction=0.20)

    assert [len(split.train_X), len(split.validation_X), len(split.test_X)] == [12, 4, 4]


def test_chronological_split_by_day_keeps_whole_days_separate():
    X = pd.DataFrame({"x": np.arange(60)}, index=np.arange(100, 160))
    y = pd.Series(np.arange(60) % 4, index=np.arange(200, 260), name="target")
    times = pd.Series([
        pd.Timestamp("2020-01-01") + pd.Timedelta(days=day, seconds=second * 30)
        for day in range(5)
        for second in range(12)
    ])

    from sensor_trust.splitting import chronological_split_by_day

    split = chronological_split_by_day(X, y, times)

    assert split.train_time.dt.date.nunique() == 3
    assert split.validation_time.dt.date.nunique() == 1
    assert split.test_time.dt.date.nunique() == 1
    assert split.train_time.max() < split.validation_time.min()
    assert split.validation_time.max() < split.test_time.min()
    assert len(split.train_X) == 36
    assert len(split.validation_X) == 12
    assert len(split.test_X) == 12
    assert split.train_X.iloc[0, 0] == 0
    assert split.test_X.iloc[-1, 0] == 59
    assert split.test_y.iloc[-1] == 3


def test_recording_block_split_uses_configured_gap_defined_sessions_without_leakage():
    from sensor_trust.splitting import chronological_split_by_recording_blocks

    timestamps = []
    labels = []
    for session_id in range(1, 9):
        start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=session_id - 1)
        timestamps.extend(start + pd.Timedelta(seconds=30 * offset) for offset in range(4))
        labels.extend([session_id] * 4)

    X = pd.DataFrame({"x": np.arange(len(timestamps))})
    y = pd.Series(labels)
    times = pd.Series(timestamps)

    split = chronological_split_by_recording_blocks(
        X,
        y,
        times,
        train_session_ids=(1, 2, 3, 4, 5),
        validation_session_ids=(6,),
        diagnostic_session_ids=(7,),
        test_session_ids=(8,),
        gap_threshold_seconds=120,
    )

    assert split.train_y.unique().tolist() == [1, 2, 3, 4, 5]
    assert split.validation_y.unique().tolist() == [6]
    assert split.diagnostic_y.unique().tolist() == [7]
    assert split.test_y.unique().tolist() == [8]
    assert split.train_time.max() < split.validation_time.min()
    assert split.validation_time.max() < split.diagnostic_time.min()
    assert split.diagnostic_time.max() < split.test_time.min()
    assert sum(map(len, (split.train_X, split.validation_X, split.diagnostic_X, split.test_X))) == len(X)


def test_recording_block_split_rejects_unassigned_sessions():
    import pytest

    from sensor_trust.splitting import chronological_split_by_recording_blocks

    timestamps = pd.Series([
        pd.Timestamp("2020-01-01 00:00:00"),
        pd.Timestamp("2020-01-01 00:00:30"),
        pd.Timestamp("2020-01-01 00:05:00"),
        pd.Timestamp("2020-01-01 00:05:30"),
        pd.Timestamp("2020-01-01 00:10:00"),
        pd.Timestamp("2020-01-01 00:10:30"),
        pd.Timestamp("2020-01-01 00:15:00"),
        pd.Timestamp("2020-01-01 00:15:30"),
    ])
    X = pd.DataFrame({"x": range(8)})
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    with pytest.raises(ValueError, match="must assign every detected recording block"):
        chronological_split_by_recording_blocks(
            X,
            y,
            timestamps,
            train_session_ids=(1,),
            validation_session_ids=(2,),
            diagnostic_session_ids=(),
            test_session_ids=(3,),
            gap_threshold_seconds=120,
        )
