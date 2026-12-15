"""Tests of the loading of event files, scored runs and inventories (ieddet.evaluation.loading)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation.loading import discover_models, load_models, scoring_params
from ieddet.utils.bids import recording_key, validate_raters
from ieddet.utils.io import scores_files
from ieddet.utils.io import load_events_json
from ieddet.evaluation.metrics import count_table
from ieddet.utils.io import scored_events_to_parquet
from ieddet.utils.schemas import ScoredEventFrame


def test_recording_key_aligns_ground_truth_and_detections() -> None:
    """Checks that recording keys align annotations and detections and keep the identifying entities."""
    assert recording_key("sub-01_task-sleep_events.json") == recording_key("sub-01_task-sleep_desc-bipolar_detections.json")
    assert recording_key("sub-02_ses-1_task-rest_run-2_desc-x_scores.parquet") == "sub-02_ses-1_task-rest_run-2"


def test_load_events_json_accepts_both_onset_keys_and_drops_hfo(tmp_path: Path) -> None:
    """Checks that both onset keys are read, missing scores are NaN and HFO events are dropped on request."""
    path = tmp_path / "sub-03_task-sleep_detections.json"
    path.write_text(json.dumps({
        "A1-A2": [{"Onset_S": 2.0, "duration_s": 0.05, "is_IED": True, "is_HFO": False, "prob": 0.7}],
        "B1-B2": [{"onset": 1.0, "is_HFO": True}, {"onset": 0.5}],
    }))
    df = load_events_json(path, "M")
    assert df["onset"].tolist() == [2.0, 0.5]
    assert df["subject"].unique().tolist() == ["sub-03"]
    assert df["prob"].iloc[0] == 0.7 and np.isnan(df["prob"].iloc[1])
    assert len(load_events_json(path, "M", exclude_hfo=False)) == 3


def test_discover_models(tmp_path: Path) -> None:
    """Checks the discovery of model runs and their parameter columns."""
    for k in (3.0, 4.0):
        model_dir = tmp_path / f"Env_k-{k}"
        model_dir.mkdir()
        params = {"detector": "EnvelopeDetector", "model_name": model_dir.name, "k_val": k, "band_low": 10.0}
        (model_dir / "params.json").write_text(json.dumps(params))
        (model_dir / "sub-01_task-sleep_detections.json").write_text("{}")
    models = discover_models(tmp_path)
    assert set(models["model"]) == {"Env_k-3.0", "Env_k-4.0"}
    assert models["n_detections"].tolist() == [1, 1]
    assert models["k_val"].tolist() == [3.0, 4.0]


def test_scored_parquet_and_scoring_block(tmp_path: Path) -> None:
    """Checks that the scored Parquet files are loaded and the scoring block is reported."""
    model_dir = tmp_path / "Env"
    model_dir.mkdir()
    scoring = {"score_name": "envelope_ratio", "score_kind": "peak", "threshold": 3.0, "score_floor": 2.0, "event_merge_s": 0.12, "epoch_s": 0.25}
    params = {"detector": "EnvelopeDetector", "model_name": "Env", "k_val": 3.0, "scoring": scoring}
    (model_dir / "params.json").write_text(json.dumps(params))
    scored_events_to_parquet(
        ScoredEventFrame.build([{"channel": "A1-A2", "onset": 1.0, "duration": 0.05, "is_IED": True, "prob": 4.2}]),
        model_dir / "sub-01_task-sleep_desc-bipolar_scores.parquet"
    )

    assert [p.suffix for p in scores_files(model_dir)] == [".parquet"]
    scored = load_models(tmp_path, scored=True)
    assert scored[["rater", "recording", "onset", "prob"]].values.tolist() == [["Env", "sub-01_task-sleep", 1.0, 4.2]]
    models = discover_models(tmp_path)
    assert models.loc[0, "event_merge_s"] == 0.12 and models.loc[0, "score_name"] == "envelope_ratio"
    assert scoring_params(model_dir) == scoring


def test_scoring_params_without_block(tmp_path: Path) -> None:
    """Checks that a run without a scoring block reports none (the evaluation then refuses it)."""
    (tmp_path / "params.json").write_text(json.dumps({"detector": "LGBMDetector", "prob_threshold": 0.8, "score_floor": 0.05}))
    assert scoring_params(tmp_path) == {}


def phantom_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds events on an unknown channel and an unknown recording, with an inventory.

    Returns:
        The event table and the inventory.
    """
    inventory = pd.DataFrame([{"recording": "sub-01_task-x", "subject": "sub-01", "duration_s": 60.0, "channels": ["a", "b"]}])
    events = pd.DataFrame({
        "rater": "GT", "recording": ["sub-01_task-x", "sub-01_task-x", "sub-02_task-x"],
        "subject": ["sub-01", "sub-01", "sub-02"], "channel": ["a", "A ", "a"], "onset": [1.0, 2.0, 3.0],
    })
    return events, inventory


def test_validate_raters_lists_unknown_channels_and_recordings() -> None:
    """Checks that validate_raters lists unknown channels and recordings."""
    events, inventory = phantom_events()
    issues = validate_raters(events, inventory)
    assert issues["channel"].tolist() == ["A ", "a"]
    assert issues["issue"].tolist() == ["unknown_channel", "unknown_recording"]
    assert validate_raters(events.iloc[[0]], inventory).empty


def test_count_table_strict_raises_on_phantom_channel() -> None:
    """Checks that strict counting refuses phantom channels and excludes uninventoried recordings."""
    events, inventory = phantom_events()
    with pytest.raises(ValueError, match="absent from the inventory"):
        count_table(events, events.iloc[[0]].assign(rater="M"), inventory)
    # Events of a recording outside the inventory are excluded, not rejected
    counts = count_table(events.iloc[[0, 2]], events.iloc[[0]].assign(rater="M"), inventory)
    assert counts["recording"].unique().tolist() == ["sub-01_task-x"]


