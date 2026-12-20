import pandas as pd

from sensor_trust.data import summarize_recording_sessions


def test_summarize_recording_sessions_splits_at_large_time_gaps():
    timestamps = pd.Series(pd.to_datetime([
        "2020-01-01 09:00:00",
        "2020-01-01 09:00:30",
        "2020-01-01 09:01:00",
        "2020-01-01 10:00:00",
        "2020-01-01 10:00:30",
    ]))
    target = pd.Series([0, 1, 1, 0, 2])

    sessions = summarize_recording_sessions(timestamps, target, gap_threshold_seconds=120)

    assert len(sessions) == 2
    assert sessions[0]["rows"] == 3
    assert sessions[0]["target_counts"] == {"0": 1, "1": 2}
    assert sessions[1]["rows"] == 2
    assert sessions[1]["target_counts"] == {"0": 1, "2": 1}
    assert sessions[0]["end_timestamp"] < sessions[1]["start_timestamp"]


def test_summarize_recording_sessions_keeps_exact_threshold_gap_together():
    timestamps = pd.Series(pd.to_datetime([
        "2020-01-01 09:00:00",
        "2020-01-01 09:02:00",
    ]))
    target = pd.Series([0, 1])

    sessions = summarize_recording_sessions(timestamps, target, gap_threshold_seconds=120)

    assert len(sessions) == 1
    assert sessions[0]["rows"] == 2
