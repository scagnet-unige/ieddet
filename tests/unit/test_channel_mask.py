"""Tests of the channel mask of the Falach protocol.

TASMC recordings are restricted to their annotated channels
(ieddet.utils.channel_mask.load_channel_mask).
"""
from pathlib import Path

import pandas as pd
import pytest

from ieddet.utils.annotations import interpretation_path
from ieddet.utils.channel_mask import load_channel_mask
from ieddet.utils import paths
from ieddet.utils.paths import PACKAGE_ROOT, resolve_features_yaml, resolve_repo_path

REPO_ROOT = Path(__file__).resolve().parents[2]
MASK_FILE = REPO_ROOT / "data/input/channel_masks/tasmc_annotated.tsv"


def _write(table: pd.DataFrame, path: Path) -> Path:
    """Writes a table as a TSV.

    Args:
        table: Table to write.
        path: Destination path.

    Returns:
        The path.
    """
    table.to_csv(path, sep="\t", index=False)
    return path


def test_load_channel_mask_round_trip(tmp_path: Path) -> None:
    """Checks that a mask TSV loads as kept channels per recording."""
    table = pd.DataFrame({
        "recording": ["sub-01_task-sleep", "sub-01_task-sleep", "sub-02_ses-1_task-sleep_run-1"],
        "subject": ["sub-01", "sub-01", "sub-02"], "channel": ["A1-A2", "A2-A3", "B1-B2"],
        "institution": ["X", "X", "X"], "reason": ["annotated"] * 3,
    })
    mask = load_channel_mask(_write(table, tmp_path / "mask.tsv"))
    assert mask == {"sub-01_task-sleep": frozenset({"A1-A2", "A2-A3"}), "sub-02_ses-1_task-sleep_run-1": frozenset({"B1-B2"})}


def test_load_channel_mask_validates_columns_and_file(tmp_path: Path) -> None:
    """Checks that missing columns and a missing file raise."""
    table = pd.DataFrame({"recording": ["sub-01_task-sleep"], "channel": ["A1-A2"]})
    with pytest.raises(ValueError, match="lacks the columns"):
        load_channel_mask(_write(table, tmp_path / "mask.tsv"))
    with pytest.raises(FileNotFoundError):
        load_channel_mask(tmp_path / "absent.tsv")


def test_resolve_repo_path_falls_back_to_repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that relative configuration paths fall back to the checkout root of the package (paths.REPO_ROOT)."""
    monkeypatch.chdir(tmp_path)
    assert resolve_repo_path("configs/folds_loso_inner4.json") == paths.REPO_ROOT / "configs" / "folds_loso_inner4.json"
    assert resolve_features_yaml() == PACKAGE_ROOT / "features.yaml"
    assert resolve_repo_path(tmp_path / "x.tsv") == tmp_path / "x.tsv"


def test_interpretation_path_accepts_both_notations(bids_subset: Path) -> None:
    """Checks that interpretation_path accepts both subject notations and raises for unknown subjects."""
    assert interpretation_path(bids_subset, "01") == interpretation_path(bids_subset, "sub-01")
    assert interpretation_path(bids_subset, "05").name == "sub-05_task-sleep_events_interpretation.tsv"
    with pytest.raises(FileNotFoundError):
        interpretation_path(bids_subset, "99")


