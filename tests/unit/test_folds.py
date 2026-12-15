"""Tests of the subject folds shared by the trainers (ieddet.training.folds) and of ieddet-train folds."""
import json
from pathlib import Path

import pytest

from ieddet.cli.train import main as train_main
from ieddet.evaluation.loading import ground_truth_from_bids
from ieddet.pipelines.loso_run import read_inner_folds
from ieddet.training.folds import annotation_counts, bids_fold_file, loso_fold_file, write_fold_file

REPO_ROOT = Path(__file__).resolve().parents[2]
FOLD_FILE = REPO_ROOT / "configs" / "folds_loso_inner4.json"
# Positive windows per subject of the CNN run behind pretrained/ (results/windows.csv, n_positive),
# the strata of its inner validation subjects
CNN_POSITIVE_WINDOWS: dict[str, int] = {
    "sub-01": 158, "sub-02": 146, "sub-03": 27, "sub-04": 20, "sub-05": 156, "sub-06": 163, "sub-07": 49,
    "sub-08": 99, "sub-09": 65, "sub-10": 61, "sub-11": 113, "sub-12": 98, "sub-13": 168, "sub-14": 111,
    "sub-15": 191, "sub-16": 113, "sub-17": 33, "sub-18": 65, "sub-19": 319, "sub-20": 644, "sub-21": 370,
    "sub-22": 43, "sub-23": 140, "sub-24": 24, "sub-25": 45,
}


def test_fold_file_reproduces_the_folds_of_the_shipped_models() -> None:
    """Checks that the draw from the CNN window counts gives configs/folds_loso_inner4.json (folds and final split)."""
    shipped = json.loads(FOLD_FILE.read_text(encoding="utf-8"))
    drawn = loso_fold_file(sorted(CNN_POSITIVE_WINDOWS), CNN_POSITIVE_WINDOWS, n_inner=4, inner_seed=0, source="test")
    assert drawn["folds"] == shipped["folds"]
    assert drawn["final"] == shipped["final"]


def test_annotation_counts_are_the_channel_events_of_the_ground_truth(bids_subset: Path) -> None:
    """Checks that the annotation counts equal the channel events of the ground truth, per subject."""
    gt = ground_truth_from_bids(bids_subset)
    assert annotation_counts(bids_subset) == gt.groupby("subject").size().to_dict()


def test_bids_fold_file_is_valid(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that the fold file of the subset holds out every subject once and reads back as inner folds."""
    path = write_fold_file(bids_fold_file(bids_subset, n_inner=1, inner_seed=0), tmp_path / "folds.json")
    folds = read_inner_folds(path)
    assert folds.subjects == ["sub-01", "sub-05", "sub-17"]
    assert folds.n_inner == 1
    assert sorted(folds.final["train"] + folds.final["val"]) == folds.subjects


def test_write_fold_file_refuses_invalid_folds(tmp_path: Path) -> None:
    """Checks that a fold file whose folds overlap is refused before writing."""
    content = {"folds": [{"train": ["sub-01"], "val": ["sub-01"], "test": ["sub-02"]}], "final": {"train": ["sub-01"], "val": ["sub-02"]}}
    with pytest.raises(ValueError):
        write_fold_file(content, tmp_path / "folds.json")
    assert not (tmp_path / "folds.json").exists()


def test_train_folds_command(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that ieddet-train folds --bids-root writes the fold file of bids_fold_file."""
    out = tmp_path / "folds.json"
    train_main(["folds", "--bids-root", str(bids_subset), "--n-inner", "1", "--out", str(out)])
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(bids_fold_file(bids_subset, n_inner=1)))
