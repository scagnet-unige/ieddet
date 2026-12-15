"""Tests of the event table schemas of ieddet.utils.schemas."""
import numpy as np

from ieddet.utils.schemas import EventFrame


def test_event_frame_bids_column_order() -> None:
    """Checks that onset and duration come first, in schema order."""
    df = EventFrame.build([{"channel": "A1-A2", "onset": 1.0, "duration": 0.1}])
    assert list(df.columns[:2]) == ["onset", "duration"]
    assert list(df.columns) == list(EventFrame.SCHEMA)


def test_event_frame_empty_keeps_schema() -> None:
    """Checks that an empty event table keeps the schema columns."""
    df = EventFrame.build([])
    assert df.empty
    assert list(df.columns) == list(EventFrame.SCHEMA)


def test_event_frame_fills_missing_and_drops_extra() -> None:
    """Checks that missing columns get defaults and extra columns are dropped."""
    df = EventFrame.build([{"channel": "A1-A2", "onset": 2.5, "prob": 0.9}])
    assert "prob" not in df.columns
    assert np.isnan(df.loc[0, "duration"])
    assert not df.loc[0, "is_IED"] and not df.loc[0, "is_HFO"]


def test_event_frame_enforces_types() -> None:
    """Checks that the schema types are enforced."""
    df = EventFrame.build([{"channel": "A1-A2", "onset": 1, "duration": 0, "is_IED": 1}])
    assert df["onset"].dtype == "float64"
    assert df["duration"].dtype == "float64"
    assert df["is_IED"].dtype == "bool"
