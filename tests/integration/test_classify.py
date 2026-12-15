"""Classification of BIDS recordings with pretrained packages.

The Envelope package reproduces the golden outputs, the LGBM package (golden booster) run by
ieddet-classify from another working directory equals a direct run of the same detector, and a
CNN package with seeded random weights produces the complete output layout. Threshold and
model-name overrides are honoured.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.cnn import CNNResNetDetector, build_resnet18_scalogram
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.io import load_scores_file
from ieddet.utils.onsets import collapse_predictions
from ieddet.pipelines.classify import classify, load_pretrained, package_model
from ieddet.utils.postprocess import threshold_scored_events
from tests.data.make_golden import GOLDEN_DIR, LGBM_BOOSTER, golden_files
from tests.integration.test_golden import COMPARATORS

REPO_ROOT = Path(__file__).resolve().parents[2]


def _outputs(output_root: Path, model_name: str, recordings: list[Path], scored: bool) -> None:
    """Asserts the complete output layout of every recording.

    Args:
        output_root: Output root of the run.
        model_name: Model name of the run.
        recordings: Classified recordings.
        scored: Whether the scored outputs are required.
    """
    detector = EnvelopeDetector(model_name=model_name)
    for recording in recordings:
        paths = detector.get_output_paths(recording, output_root)
        assert paths.all_exist(scored=scored), recording.name
    assert (output_root / "detections" / model_name / "params.json").exists()
    assert (output_root / "derivatives" / model_name / "dataset_description.json").exists()


def test_envelope_package_reproduces_golden(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that the Envelope package reproduces the golden outputs."""
    package_model(EnvelopeDetector(model_name="Env_golden", k_val=3.65), tmp_path / "envelope")
    summary = classify(tmp_path / "envelope", bids_subset, tmp_path / "out", scored=True)
    assert not summary["failed"] and len(summary["processed"]) == 3
    produced = tmp_path / "out" / "detections" / "Env_golden"
    for golden in golden_files(GOLDEN_DIR / "Env_golden"):
        suffix = next(s for s in COMPARATORS if golden.name.endswith(s))
        COMPARATORS[suffix](produced / golden.name, golden)


def test_threshold_and_name_override(mini_bids: Path, tmp_path: Path) -> None:
    """Checks that threshold and model-name overrides are honoured."""
    package_model(EnvelopeDetector(model_name="Envelope", k_val=3.0), tmp_path / "envelope")
    classify(tmp_path / "envelope", mini_bids, tmp_path / "out")
    classify(tmp_path / "envelope", mini_bids, tmp_path / "out", threshold=6.0, model_name="Envelope_k6")
    default = json.loads((tmp_path / "out" / "detections" / "Envelope" / "params.json").read_text())
    strict = json.loads((tmp_path / "out" / "detections" / "Envelope_k6" / "params.json").read_text())
    assert default["k_val"] == 3.0 and strict["k_val"] == 6.0 and strict["scoring"]["threshold"] == 6.0

    def n_events(model: str) -> int:
        """Counts the events of every detections JSON of a model.

        Args:
            model: Model name.

        Returns:
            The number of events.
        """
        return sum(len(v) for p in (tmp_path / "out" / "detections" / model).glob("*_detections.json") for v in json.loads(p.read_text()).values())
    assert n_events("Envelope_k6") <= n_events("Envelope")


def test_lgbm_package_from_another_directory(mini_bids: Path, tmp_path: Path) -> None:
    """Checks that ieddet-classify run from another working directory equals a direct run."""
    if not LGBM_BOOSTER.is_file():
        pytest.skip("Golden LGBM booster missing; run python tests/data/make_golden.py")
    package_model(LGBMDetector(model_name="LGBM", checkpoint_dir=LGBM_BOOSTER), tmp_path / "lgbm", weights=LGBM_BOOSTER, threshold=0.9)
    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    result = subprocess.run(
        [sys.executable, "-m", "ieddet.cli.classify", "--model", str(tmp_path / "lgbm"), "--bids-root", str(mini_bids),
         "--output", str(tmp_path / "out"), "--scored", "--subjects", "sub-01"],
        cwd=workdir, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    direct = LGBMDetector(model_name="LGBM", checkpoint_dir=LGBM_BOOSTER, prob_threshold=0.9)
    direct.predict_dataset(mini_bids, tmp_path / "direct", subjects=["sub-01"], scored=True)
    recordings = BaseIEDDetector.find_recordings(mini_bids, ["sub-01"])
    _outputs(tmp_path / "out", "LGBM", recordings, scored=True)
    for name in ("_scores.parquet", "_detections.json"):
        produced = next((tmp_path / "out" / "detections" / "LGBM").glob(f"*{name}"))
        expected = tmp_path / "direct" / "detections" / "LGBM" / produced.name
        if name.endswith(".parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(produced), pd.read_parquet(expected))
        else:
            assert json.loads(produced.read_text()) == json.loads(expected.read_text())


def test_cnn_package_with_random_weights(mini_bids: Path, tmp_path: Path) -> None:
    """Checks that a CNN package round-trips its parameters and weights and writes the full layout."""
    torch.manual_seed(0)
    weights = tmp_path / "model.pth"
    torch.save(build_resnet18_scalogram().state_dict(), weights)
    detector = CNNResNetDetector(model_name="CNN", checkpoint_dir=weights, device="cpu", cwt_nv=8, norm_mode="channel_minmax", overlap=0.6)
    package_model(detector, tmp_path / "cnn", weights=weights, threshold=0.5, training={"subjects": ["none"], "note": "random weights"})

    loaded = load_pretrained(tmp_path / "cnn", device="cpu")
    assert Path(loaded.weights_path) == (tmp_path / "cnn" / "model.pth").resolve()
    assert (loaded.cwt_nv, loaded.norm_mode, loaded.overlap, loaded.prob_threshold) == (8, "channel_minmax", 0.6, 0.5)
    for key, (a, b) in {k: (v, detector.get_params()[k]) for k, v in loaded.get_params().items()
                         if k not in ("checkpoint_dir", "weights_path", "prob_threshold")}.items():
        assert a == b, key
    for p_a, p_b in zip(loaded.model.parameters(), detector.model.parameters()):
        assert torch.equal(p_a.cpu(), p_b.cpu())

    summary = classify(tmp_path / "cnn", mini_bids, tmp_path / "out", subjects=["sub-01"], device="cpu")
    assert not summary["failed"]
    _outputs(tmp_path / "out", "CNN", BaseIEDDetector.find_recordings(mini_bids, ["sub-01"]), scored=False)
    params = json.loads((tmp_path / "out" / "detections" / "CNN" / "params.json").read_text())
    assert params["prob_threshold"] == 0.5 and np.isclose(params["overlap"], 0.6)


def test_onset_operating_point_writes_onsets(mini_bids: Path, tmp_path: Path) -> None:
    """Checks that an onset operating point writes onset files equal to the collapse of the scored candidates.
    """
    points = {
        "channel_f1": {"view": "channel", "level": "channel", "rule": "f1", "threshold": 4.0},
        "onset_k2_f1": {"view": "onset_k2", "level": "onset", "rule": "f1", "min_channels": 2, "merge_s": 0.1, "threshold": 2.5},
    }
    package_model(EnvelopeDetector(model_name="Envelope"), tmp_path / "envelope", operating_points=points)
    summary = classify(tmp_path / "envelope", mini_bids, tmp_path / "out", operating_point="onset_k2_f1")
    recordings = BaseIEDDetector.find_recordings(mini_bids)
    assert len(summary["onsets"]) == len(recordings) and not summary["failed"]
    _outputs(tmp_path / "out", "Envelope_onset_k2_f1", recordings, scored=True)

    detector = load_pretrained(tmp_path / "envelope", operating_point="onset_k2_f1", model_name="Envelope_onset_k2_f1")
    assert detector.k_val == 2.5
    for tsv in summary["onsets"]:
        table = pd.read_csv(tsv, sep="\t")
        assert list(table.columns) == ["onset", "duration", "prob", "n_channels", "channels"]
        assert (table["n_channels"] >= 2).all()
        sidecar = json.loads(tsv.with_suffix(".json").read_text())
        assert sidecar["MinChannels"] == 2 and sidecar["Threshold"] == 2.5
        scores = tsv.with_name(tsv.name.replace("_onsets.tsv", "_scores.parquet"))
        scored = load_scores_file(scores, "x")
        expected = collapse_predictions(threshold_scored_events(scored, 2.5, detector.event_merge_s), 0.1, 2)
        np.testing.assert_allclose(table["onset"].to_numpy(), expected["onset"].round(4).to_numpy(), atol=1e-4)
