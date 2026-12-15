"""Tests of the writers and readers of the pipeline outputs (ieddet.utils.io), including their atomicity."""
import json
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from ieddet.utils.io import (
    create_epochs_sidecar_json, create_events_sidecar_json, epoch_scores_to_npz, events_to_json, events_to_tsv,
    load_epoch_scores_npz, load_scored_events, scored_events_to_parquet, window_probs_to_npz
)
from ieddet.utils.schemas import EventFrame, ScoredEventFrame
from ieddet.utils.scores import EpochScores

EVENTS = [
    {"channel": "B1-B2", "onset": 3.25, "duration": 0.05, "is_IED": True},
    {"channel": "A1-A2", "onset": 1.5, "duration": 0.1, "is_IED": True},
    {"channel": "A1-A2", "onset": 0.75, "duration": float("nan"), "is_IED": True},
]


def test_tsv_round_trip(tmp_path: Path) -> None:
    """Checks that the events TSV starts with onset and duration and writes n/a for missing values."""
    out = tmp_path / "x_events.tsv"
    events_to_tsv(EventFrame.build(EVENTS), out)
    df = pd.read_csv(out, sep="\t")
    assert list(df.columns[:2]) == ["onset", "duration"]
    assert len(df) == len(EVENTS)
    assert "n/a" in out.read_text()


def test_empty_tsv_has_header_only(tmp_path: Path) -> None:
    """Checks that an empty events TSV holds only the header."""
    out = tmp_path / "x_events.tsv"
    events_to_tsv(EventFrame.build([]), out)
    assert out.read_text().strip().split("\t") == list(EventFrame.SCHEMA)


def test_detections_json_groups_by_channel(tmp_path: Path) -> None:
    """Checks that the detections JSON groups events by channel with the expected keys."""
    out = tmp_path / "x_detections.json"
    events_to_json(EventFrame.build(EVENTS), out)
    data = json.loads(out.read_text())
    assert set(data) == {"A1-A2", "B1-B2"}
    assert len(data["A1-A2"]) == 2
    assert set(data["B1-B2"][0]) == {"Onset_S", "duration_s", "is_IED", "is_HFO"}


def test_empty_detections_json_is_empty_object(tmp_path: Path) -> None:
    """Checks that an empty detections JSON is an empty object."""
    out = tmp_path / "x_detections.json"
    events_to_json(EventFrame.build([]), out)
    assert json.loads(out.read_text()) == {}


def test_sidecar_describes_every_tsv_column(tmp_path: Path) -> None:
    """Checks that the events sidecar describes every TSV column."""
    out = tmp_path / "x_events.json"
    create_events_sidecar_json(out)
    sidecar = json.loads(out.read_text())
    assert set(sidecar) == set(EventFrame.SCHEMA)
    assert all("Description" in entry for entry in sidecar.values())


def test_scored_events_parquet_round_trip(tmp_path: Path) -> None:
    """Checks the Parquet round trip of scored events, sorted by channel and onset."""
    out = tmp_path / "x_scores.parquet"
    scored = ScoredEventFrame.build([{**e, "prob": p} for e, p in zip(EVENTS, (0.9, 0.3, 0.6))])
    scored_events_to_parquet(scored, out)
    back = load_scored_events(out)
    assert list(back.columns) == list(ScoredEventFrame.SCHEMA)
    assert back["channel"].tolist() == ["A1-A2", "A1-A2", "B1-B2"]
    assert back["onset"].tolist() == [0.75, 1.5, 3.25]
    assert back["prob"].tolist() == [0.6, 0.3, 0.9]


def test_empty_scored_events_parquet(tmp_path: Path) -> None:
    """Checks that empty scored events round-trip."""
    out = tmp_path / "x_scores.parquet"
    scored_events_to_parquet(ScoredEventFrame.build([]), out)
    assert load_scored_events(out).empty


def test_epochs_npz_round_trip_and_sidecar(tmp_path: Path) -> None:
    """Checks the epoch scores NPZ round trip and the content of its sidecar."""
    score = np.array([[0.1, np.nan, 0.9], [0.0, 0.5, 0.2]], dtype=np.float32)
    peak_time = np.array([[0.1, np.nan, 0.6], [np.nan, 0.3, 0.7]])
    epochs = EpochScores(channels=["A1-A2", "B1-B2"], epoch_s=0.25, duration_s=0.7, score=score, peak_time=peak_time)
    out = tmp_path / "x_epochs.npz"
    epoch_scores_to_npz(epochs, out)
    back = load_epoch_scores_npz(out)
    assert back.channels == ["A1-A2", "B1-B2"] and back.epoch_s == 0.25 and back.duration_s == 0.7
    assert np.array_equal(back.score, score, equal_nan=True)
    assert np.array_equal(back.peak_time, peak_time, equal_nan=True)
    assert back.score_name == "probability"

    sidecar_path = tmp_path / "x_epochs.json"
    create_epochs_sidecar_json(sidecar_path, epochs, {"detector": "X", "score_kind": "window", "threshold": 0.8})
    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["EpochGrid"]["n_epochs"] == 3
    assert set(sidecar["Arrays"]) == {"channels", "score", "peak_time", "epoch_s", "duration_s", "score_name"}
    assert isinstance(sidecar["Pooling"], str) and sidecar["Run"]["threshold"] == 0.8


def _write_epochs_sidecar(out: Path) -> None:
    """Writes the sidecar of a small epoch scores object.

    Args:
        out: Destination path.
    """
    epochs = EpochScores(channels=["A1-A2"], epoch_s=0.25, duration_s=0.5, score=np.zeros((1, 2), np.float32), peak_time=np.zeros((1, 2)))
    create_epochs_sidecar_json(out, epochs, {"score_kind": "window"})


def _write_epochs_npz(out: Path) -> None:
    """Writes a small epoch scores NPZ.

    Args:
        out: Destination path.
    """
    epochs = EpochScores(channels=["A1-A2"], epoch_s=0.25, duration_s=0.5, score=np.zeros((1, 2), np.float32), peak_time=np.zeros((1, 2)))
    epoch_scores_to_npz(epochs, out)


FAILING_WRITERS = [
    pytest.param(lambda out: events_to_tsv(EventFrame.build(EVENTS), out), (pd.DataFrame, "to_csv"), id="events_tsv"),
    pytest.param(lambda out: events_to_json(EventFrame.build(EVENTS), out), (json, "dump"), id="detections_json"),
    pytest.param(create_events_sidecar_json, (json, "dump"), id="events_sidecar"),
    pytest.param(_write_epochs_sidecar, (json, "dump"), id="epochs_sidecar"),
    pytest.param(
        lambda out: scored_events_to_parquet(ScoredEventFrame.build([{**EVENTS[0], "prob": 0.9}]), out),
        (pd.DataFrame, "to_parquet"), id="scores_parquet",
    ),
    pytest.param(_write_epochs_npz, (np, "savez_compressed"), id="epochs_npz"),
    pytest.param(
        lambda out: window_probs_to_npz({"A1-A2": pd.DataFrame({"center_sec": [0.1], "prob": [0.5]})}, out),
        (np, "savez_compressed"), id="windows_npz",
    ),
]


@pytest.mark.parametrize("write, target", FAILING_WRITERS)
def test_writers_leave_no_partial_file_on_error(write, target, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a failing writer leaves neither a partial file nor a temporary one, and keeps a previous file.
    """
    def failing(*args, **kwargs):
        """Raises a disk-full error in place of the patched writer.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            OSError: Always.
        """
        raise OSError("disk full")

    monkeypatch.setattr(*target, failing)
    out = tmp_path / "x_output"
    with pytest.raises(OSError):
        write(out)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []

    out.write_text("previous complete content")
    with pytest.raises(OSError):
        write(out)
    assert out.read_text() == "previous complete content"
    assert [p.name for p in tmp_path.iterdir()] == ["x_output"]


def test_writers_replace_existing_file(tmp_path: Path) -> None:
    """Checks that a writer replaces an existing file without leftovers."""
    out = tmp_path / "x_events.json"
    out.write_text("{}")
    events_to_json(EventFrame.build(EVENTS), out)
    assert set(json.loads(out.read_text())) == {"A1-A2", "B1-B2"}
    assert [p.name for p in tmp_path.iterdir()] == ["x_events.json"]
