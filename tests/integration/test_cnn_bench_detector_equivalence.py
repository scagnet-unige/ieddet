"""Equivalence of the deployment path and the benchmark.

A cnn_bench fold model loaded into CNNResNetDetector (the route of pretrained/cnn) must reproduce
the window probabilities that the benchmark predict stage wrote for its validation recordings, on
which the thresholds were calibrated.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ieddet.training.cnn.infer import PROB_FILES
from ieddet.training.cnn.run import STAGES, run
from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.cnn import CNNResNetDetector, build_resnet18_scalogram

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow


def _recording_path(bids_root: Path, recording: str) -> Path:
    """Finds the recording of a bench recording prefix.

    Args:
        bids_root: BIDS dataset.
        recording: Bench recording prefix.

    Returns:
        The recording path.
    """
    return next(p for p in BaseIEDDetector.find_recordings(bids_root) if p.name.startswith(recording))


def _run_detector(weights: Path, path: Path, output_root: Path, overlap: float) -> None:
    """Runs CNNResNetDetector with fold weights in scored mode with window probabilities.

    Args:
        weights: Fold model.pth.
        path: Recording.
        output_root: Output root of the run.
        overlap: Window overlap of the bench.
    """
    detector = CNNResNetDetector(
        model_name="fold1", checkpoint_dir=weights, tf_mode="cwt", cwt_nv=4, norm_mode="channel_minmax",
        fmin=1.0, fmax=100.0, overlap=overlap, device="cpu",
    )
    detector.predict_single_file(str(path), str(output_root), scored=True, save_windows=True)


@pytest.fixture(scope="module")
def channel_minmax_bench(mini_bids: Path, tmp_path_factory: pytest.TempPathFactory):
    """Runs the bench for the unit of config_loso.yaml with seeded random fold 1 weights.

    The split is replaced by two folds with sub-17 as test subject, so that fold 1 has validation
    recordings. The output layer is rescaled so the logits on the first validation recording are
    centred with a standard deviation of 2, and the predict stage is rerun with these weights.

    Returns:
        The resolved configuration of the run.
    """
    with open("configs/train_cnn.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    work_dir = tmp_path_factory.mktemp("bench_equivalence")
    cfg["paths"] = {"bids_root": mini_bids.as_posix(), "work_dir": work_dir.as_posix()}
    cfg["split"] = {"test_subjects": ["sub-17"], "n_folds": 2, "seed": 0}
    cfg["training"].update(epochs=1, batch_size=8, device="cpu")
    cfg["inference"].update(batch_cpu=16)
    path = work_dir / "config.yaml"
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    filters = {"tf_modes": ["cwt_nv4"], "norm_modes": ["channel_minmax"], "losses": ["bce"]}
    bench = run(path, list(STAGES), **filters)

    # Seeded random weights replace the fold 1 model (a one-epoch model on this small set
    # saturates at 1). Their output layer is then rescaled so that the logits on the first
    # validation recording are centred with a standard deviation of 2, which spreads the
    # probabilities over (0, 1) and makes the comparison informative.
    fold_dir = bench.fold_dir(bench.units()[0], 1)
    recording = str(pd.read_parquet(fold_dir / "val_probs.parquet")["recording"].iloc[0])
    torch.manual_seed(0)
    model = build_resnet18_scalogram()
    torch.save(model.state_dict(), fold_dir / "model.pth")
    probe = tmp_path_factory.mktemp("probe")
    _run_detector(fold_dir / "model.pth", _recording_path(mini_bids, recording), probe, bench.overlap)
    windows = np.load(next((probe / "detections" / "fold1").glob("*_windows.npz")))
    probs = np.clip(np.concatenate([windows[k] for k in windows.files if k.endswith("__prob")]).astype(float), 1e-7, 1 - 1e-7)
    logits = np.log(probs / (1 - probs))
    scale = 2.0 / logits.std()
    with torch.no_grad():
        model.fc.weight.mul_(scale)
        model.fc.bias.copy_(scale * (model.fc.bias - float(logits.mean())))
    torch.save(model.state_dict(), fold_dir / "model.pth")
    for name in PROB_FILES:
        (fold_dir / name).unlink()
    return run(path, ["predict"], **filters)


def test_detector_reproduces_bench_validation_probabilities(channel_minmax_bench, mini_bids: Path, tmp_path: Path) -> None:
    """Checks that the detector reproduces the bench validation probabilities of fold 1 within 2e-3."""
    cfg = channel_minmax_bench
    unit = cfg.units()[0]
    fold_dir = cfg.fold_dir(unit, 1)
    reference = pd.read_parquet(fold_dir / "val_probs.parquet")
    recording = str(reference["recording"].iloc[0])
    _run_detector(fold_dir / "model.pth", _recording_path(mini_bids, recording), tmp_path, cfg.overlap)
    windows = np.load(next((tmp_path / "detections" / "fold1").glob("*_windows.npz")))

    reference = reference[reference["recording"] == recording]
    compared = 0
    for channel, group in reference.groupby("channel", observed=True):
        ours = pd.Series(windows[f"{channel}__prob"], index=np.round(windows[f"{channel}__center_sec"], 4))
        theirs = pd.Series(group["prob"].astype(float).to_numpy(), index=group["center_s"].round(4).to_numpy())
        assert ours.index.equals(theirs.index), channel
        np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), atol=2e-3, err_msg=channel)
        compared += len(ours)
    assert compared > 0
    # The comparison is informative only when the fold model separates windows
    assert reference["prob"].astype(float).std() > 0.05
