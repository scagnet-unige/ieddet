"""Fixtures shared by the integration tests."""
import shutil
from pathlib import Path

import mne
import pandas as pd
import pytest

from ieddet.detectors.base import BaseIEDDetector
from ieddet.utils.annotations import read_interpretation
from tests.data.make_golden import LGBM_BOOSTER, run_golden

# Channels and duration kept per recording by mini_bids
MINI_N_CHANNELS: int = 3
MINI_CROP_S: float = 30.0


@pytest.fixture(scope="session")
def golden_outputs(bids_subset: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Runs the golden detectors in scored mode on the subset, once per session.

    The detectors are Envelope and the stored LGBM booster. Tests must not modify the outputs.

    Returns:
        Mapping from model name to its detections folder.
    """
    if not LGBM_BOOSTER.is_file():
        pytest.fail(f"Golden LGBM booster missing at {LGBM_BOOSTER}. Run: python tests/data/make_golden.py")
    return run_golden(tmp_path_factory.mktemp("golden_run"), bids_root=bids_subset)


@pytest.fixture(scope="session")
def mini_bids(bids_subset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Builds a reduced BIDS copy of the subset, once per session.

    Each recording is restricted to the MINI_N_CHANNELS most annotated channels and the first
    MINI_CROP_S seconds, small enough for CPU inference of the CNN; annotations are restricted
    accordingly. Tests must not modify it.

    Returns:
        The root of the reduced dataset.
    """
    root = tmp_path_factory.mktemp("mini_bids")
    shutil.copy(bids_subset / "dataset_description.json", root)
    (root / "derivatives").mkdir()

    for path in BaseIEDDetector.find_recordings(bids_subset):
        subject = path.name.split("_")[0]
        tsv = next((bids_subset / "derivatives").glob(f"{subject}_*interpretation.tsv"))
        raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
        annotated = read_interpretation(tsv)
        counts = {ch: sum(t < MINI_CROP_S for t in annotated.get(ch, [])) for ch in raw.ch_names}
        picks = sorted(raw.ch_names, key=lambda ch: -counts[ch])[:MINI_N_CHANNELS - 1]
        picks += [ch for ch in raw.ch_names if ch not in picks][:1]
        raw.pick(picks).crop(tmax=MINI_CROP_S, include_tmax=False)

        dst = root / path.relative_to(bids_subset)
        dst.parent.mkdir(parents=True, exist_ok=True)
        mne.export.export_raw(dst, raw, fmt="edf", overwrite=True, verbose="ERROR")
        for sidecar in path.parent.glob("*_ieeg.json"):
            shutil.copy(sidecar, dst.parent)

        df = pd.read_csv(tsv, sep="\t")
        df["chans"] = df["chans"].map(lambda c: " ".join(ch for ch in str(c).split(" ") if ch in picks))
        df = df[(df["time_in_sec"] < MINI_CROP_S - 0.5) & (df["chans"] != "")]
        df.to_csv(root / "derivatives" / tsv.name, sep="\t", index=False)
    return root
