"""
Original author: Zachary Clement
"""

import numpy as np
import pandas as pd

from forest.constants import CALLS_COLS, TEXTS_COLS, Frequency
from forest.willow.log_stats import (comm_logs_summaries, get_call_reciprocity,
    get_mean_responsiveness, log_stats_main)


STAMP_START = 1453837206
STAMP_END = 1454634000
TZ_STR = "America/New_York"
OPTION = Frequency.DAILY


def test_comm_log_summaries_with_empty_data():
    text_data = pd.DataFrame.from_dict({})
    call_data = pd.DataFrame.from_dict({})
    stats_frame = comm_logs_summaries(text_data, call_data, STAMP_START, STAMP_END, TZ_STR, OPTION)
    assert isinstance(stats_frame, pd.DataFrame)


def test_comm_log_summaries_with_empty_data_hourly():
    text_data = pd.DataFrame.from_dict({})
    call_data = pd.DataFrame.from_dict({})
    stats_frame = comm_logs_summaries(
        text_data, call_data, STAMP_START, STAMP_END, TZ_STR, Frequency.HOURLY
    )
    assert isinstance(stats_frame, pd.DataFrame)


def test_comm_log_summaries_with_empty_text_data():
    text_data = pd.DataFrame.from_dict({})
    call_data = pd.DataFrame.from_dict(
        {
            "timestamp": {0: 1454428647649},
            "UTC time": {0: "2016-02-02T15:57:27.649"},
            "hashed phone number": {0: "ZlGtb-SRRIgOcHLBD02d2_F049naF0YZbCx_CeP7jss="},
            "call type": {0: "Missed Call"},
            "duration in seconds": {0: 0},
        }
    )
    stats_frame = comm_logs_summaries(text_data, call_data, STAMP_START, STAMP_END, TZ_STR, OPTION)
    assert isinstance(stats_frame, pd.DataFrame)


def test_get_call_reciprocity():
    full_reciprocity = get_call_reciprocity(
        {"incoming": ["a", "a", "b", "c"], "outgoing": ["a", "a", "b", "c"]}
    )
    assert np.abs(full_reciprocity - 1) < 1e-10
    
    half_reciprocity = get_call_reciprocity({"incoming": ["a", "a", "a"], "outgoing": ["a"]})
    assert np.abs(half_reciprocity - 0.5) < 1e-10
    
    no_reciprocity = get_call_reciprocity({"incoming": ["a", "a", "b", "c"], "outgoing": []})
    assert np.abs(no_reciprocity - 0) < 1e-10


def test_no_data_returns_na():
    df = pd.DataFrame(columns=["hashed phone number", "timestamp", "direction"])
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert pd.isna(result)


def test_no_sent_messages_returns_na():
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A"],
            "timestamp": [1000, 2000],
            "direction": ["received", "received"],
        }
    )
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert pd.isna(result)


def test_no_received_messages_returns_na():
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A"],
            "timestamp": [1000, 2000],
            "direction": ["sent", "sent"],
        }
    )
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert pd.isna(result)


def test_simple_case():
    # One received and one sent for same number
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A"],
            "timestamp": [1000, 160000],  # 1000 ms and 160000 ms
            "direction": ["received", "sent"],
        }
    )
    # Expected diff: (160000 - 1000) = 159000 ms = 2.65 minutes
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert np.isclose(result, 2.65, atol=0.01)


def test_multiple_received_and_sent():
    # Received at 1000 and 2000 ms; sent at 2500 and 3000 ms
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A", "A", "A"],
            "timestamp": [1000, 3000, 2000, 4000],
            "direction": ["received", "received", "sent", "sent"],
        }
    )
    
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    # Each sent message is 1000 ms after a received message, so the result should be 1 second
    assert np.isclose(result, 1 / 60, atol=0.001)


def test_multiple_phone_numbers():
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A", "B", "B"],
            "timestamp": [1000, 2000, 1000, 3000],
            "direction": ["received", "sent", "received", "sent"],
        }
    )
    # For A: diff = (2000 - 1000) = 1000 ms = 1/60 min
    # For B: diff = (3000 - 1000) = 2000 ms = 2/60 min
    expected_mean = (1 / 60 + 2 / 60) / 2
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert np.isclose(result, expected_mean, atol=0.001)


def test_sent_before_received_filtered_out():
    df = pd.DataFrame(
        {
            "hashed phone number": ["A", "A"],
            "timestamp": [2000, 1000],
            "direction": ["received", "sent"],
        }
    )
    # sent timestamp is before received timestamp, should be filtered out,
    # no pairs left
    result = get_mean_responsiveness(df, "direction", ["received"], ["sent"])
    assert pd.isna(result)


def write_comm_logs(participant_folder):
    calls = {
        "2024-03-05 15_00_00.csv": [[1709651400000, "-", "AAA", "Incoming Call", 120]],
        "2024-03-06 18_00_00.csv": [[1709748600000, "-", "BBB", "Outgoing Call", 300]],
    }
    texts = {
        "2024-03-05 16_00_00.csv": [[1709654400000, "-", "AAA", "received SMS", 20, 1709654400000]],
        "2024-03-06 20_00_00.csv": [[1709755200000, "-", "BBB", "sent SMS", 12, 1709755200000]],
    }
    for stream, files, columns in [("calls", calls, CALLS_COLS), ("texts", texts, TEXTS_COLS)]:
        folder = participant_folder / stream
        folder.mkdir(parents=True)
        for name, rows in files.items():
            pd.DataFrame(rows, columns=columns).to_csv(folder / name, index=False)


def test_log_stats_main_hourly_and_daily(tmp_path):
    study_folder = tmp_path / "study"
    write_comm_logs(study_folder / "user_1")
    for frequency in [Frequency.HOURLY, Frequency.DAILY, Frequency.HOURLY_AND_DAILY]:
        log_stats_main(str(study_folder), str(tmp_path / frequency.name), TZ_STR, frequency)

    for name in ["hourly", "daily"]:
        both = tmp_path / "HOURLY_AND_DAILY" / name / "user_1.csv"
        assert both.exists()
        alone = tmp_path / name.upper() / name / "user_1.csv"
        pd.testing.assert_frame_equal(pd.read_csv(both), pd.read_csv(alone))
