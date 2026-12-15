"""Tests of the fold file of the leave-one-subject-out schema with inner calibration subjects.

configs/folds_loso_inner4.json must hold the partition of the CNN run CNN_LOSO, so that LightGBM
and the CNN are trained and calibrated on the same subjects; read_inner_folds must refuse invalid
fold files.
"""
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ieddet.pipelines.loso_run import inner_folds_from_dict, read_inner_folds
REPO_ROOT = Path(__file__).resolve().parents[2]
FOLD_FILE = REPO_ROOT / "configs" / "folds_loso_inner4.json"
CNN_PARAMS = REPO_ROOT / "data" / "output" / "detections" / "CNN_LOSO" / "params.json"
SUBJECTS = [f"sub-{k:02d}" for k in range(1, 26)]


def _small_folds() -> dict[str, Any]:
    """Builds a valid three-subject fold file (one training and one inner subject per fold).

    Returns:
        The parsed fold file.
    """
    return {
        "folds": [
            {"train": ["sub-05"], "val": ["sub-17"], "test": ["sub-01"]},
            {"train": ["sub-17"], "val": ["sub-01"], "test": ["sub-05"]},
            {"train": ["sub-01"], "val": ["sub-05"], "test": ["sub-17"]},
        ],
        "final": {"train": ["sub-01", "sub-05"], "val": ["sub-17"]},
    }


def test_fold_file_partition() -> None:
    """Checks that every subject is held out once, with 20 training and 4 inner subjects, and the 21 + 4 deployment split."""
    folds = read_inner_folds(FOLD_FILE)
    assert folds.subjects == SUBJECTS
    assert folds.scheme == "loso25_inner4"
    for held_out, split in folds.folds.items():
        assert (len(split["train"]), len(split["val"])) == (20, 4)
        assert sorted(split["train"] + split["val"] + [held_out]) == SUBJECTS
    assert [split["fold"] for split in folds.folds.values()] == list(range(1, 26))
    assert (len(folds.final["train"]), len(folds.final["val"])) == (21, 4)
    assert sorted(folds.final["train"] + folds.final["val"]) == SUBJECTS


def test_fold_file_matches_the_cnn_run() -> None:
    """Checks that the folds equal the loso_folds of CNN_LOSO (fold numbers and inner subjects)."""
    if not CNN_PARAMS.is_file():
        pytest.skip(f"{CNN_PARAMS} absent on this machine")
    cnn = json.loads(CNN_PARAMS.read_text(encoding="utf-8"))
    assert cnn["cv_scheme"] == "loso25_inner4"
    assert read_inner_folds(FOLD_FILE).fold_params() == cnn["loso_folds"]


def test_valid_small_fold_file() -> None:
    """Checks the folds, the scheme and the loso_folds of a valid three-subject fold file."""
    folds = inner_folds_from_dict(_small_folds())
    assert folds.scheme == "loso3_inner1"
    assert folds.fold_params() == {
        "sub-01": {"fold": 1, "inner_val": ["sub-17"]},
        "sub-05": {"fold": 2, "inner_val": ["sub-01"]},
        "sub-17": {"fold": 3, "inner_val": ["sub-05"]},
    }


@pytest.mark.parametrize("edit, match", [
    (lambda raw: raw["folds"][0].update(val=["sub-05"]), "overlap"),
    (lambda raw: raw["folds"][0].update(test=["sub-01", "sub-05"]), "exactly one"),
    (lambda raw: raw["folds"][2].update(test=["sub-01"], train=["sub-17"], val=["sub-05"]), "already held out"),
    (lambda raw: raw["folds"].pop(), "never held out"),
    (lambda raw: raw["folds"][1].update(train=["sub-17", "sub-99"]), "other subjects"),
    (lambda raw: raw["final"].update(val=["sub-05"]), "disjoint"),
    (lambda raw: raw["final"].update(train=["sub-01"]), "deployment split covers"),
])
def test_invalid_fold_files_are_refused(edit: Any, match: str) -> None:
    """Checks that overlapping, incomplete or inconsistent fold files are refused."""
    raw = copy.deepcopy(_small_folds())
    edit(raw)
    with pytest.raises(ValueError, match=match):
        inner_folds_from_dict(raw)
