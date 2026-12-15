"""Tests of the argument parsing and inputs of ieddet-train, ieddet-select and ieddet-package."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ieddet.cli.package import parse_member, parse_source
from ieddet.cli.select import parse_ensemble, select
from ieddet.cli.train import read_envelope_config
from ieddet.evaluation.loading import ground_truth_from_bids, load_ground_truth
from ieddet.utils.io import manual_annotations_to_json


def test_parse_ensemble() -> None:
    """Checks the parsing of NAME=fusion:member,member and the refusal of malformed specifications."""
    assert parse_ensemble("ENS=min:Envelope,LGBM_z,CNN_z") == ("ENS", "min", ["Envelope", "LGBM_z", "CNN_z"])
    for text in ("ENS=min:Envelope", "ENS:min:a,b", "=min:a,b", "ENS=:a,b", "ENS=min"):
        with pytest.raises(ValueError, match="expected NAME=fusion"):
            parse_ensemble(text)


def test_parse_member_and_source() -> None:
    """Checks the parsing of <package>=<run> members and label=path sources."""
    assert parse_member("pretrained/envelope=out/detections/Envelope") == (Path("pretrained/envelope"), Path("out/detections/Envelope"))
    assert parse_source("selection=out/selection.json") == ("selection", Path("out/selection.json"))
    with pytest.raises(ValueError, match="PACKAGE|package"):
        parse_member("pretrained/envelope")
    with pytest.raises(ValueError, match="label=path"):
        parse_source("selection")


def test_read_envelope_config(tmp_path: Path) -> None:
    """Checks that configs/train_envelope.yaml reads, and that missing keys or a missing model name are refused."""
    config = read_envelope_config(Path(__file__).resolve().parents[2] / "configs" / "train_envelope.yaml")
    assert config["params"] == {"model_name": "Envelope", "apply_notch": True, "notch_hz": 50.0, "score_floor": 2.0}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"bids_root": "x", "params": {"model_name": "E"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected the keys"):
        read_envelope_config(bad)
    bad.write_text(yaml.safe_dump({"bids_root": "x", "output_root": "y", "params": {"score_floor": 2.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="model_name"):
        read_envelope_config(bad)


def test_ground_truth_from_bids(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that the annotations read from the BIDS derivatives equal those of the converted JSONs."""
    for tsv in sorted((bids_subset / "derivatives").glob("*_interpretation.tsv")):
        manual_annotations_to_json(tsv, tmp_path / tsv.name.replace("_interpretation.tsv", ".json"))
    expected = load_ground_truth(tmp_path)
    assert len(expected) > 0
    pd.testing.assert_frame_equal(ground_truth_from_bids(bids_subset), expected)
    with pytest.raises(FileNotFoundError, match="interpretation"):
        ground_truth_from_bids(tmp_path)


def test_select_refuses_empty_requests(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that ieddet-select refuses a request without runs or ensembles, and an unknown view set."""
    with pytest.raises(ValueError, match="Nothing to evaluate"):
        select(bids_subset, tmp_path, [], [])
    with pytest.raises(ValueError, match="view set"):
        select(bids_subset, tmp_path, ["Envelope"], [], views="all")
