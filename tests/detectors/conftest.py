"""Fixtures of the detector tests: trained or randomly initialized detectors of every class."""
from pathlib import Path
from typing import Callable

import pytest

import torch

from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.cnn import CNNResNetDetector, build_resnet18_scalogram
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector


@pytest.fixture(scope="session")
def cnn_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Returns a directory holding a model.pth of seeded random ResNet weights, in the cnn_bench fold layout.
    """
    checkpoint_dir = tmp_path_factory.mktemp("cnn_checkpoint")
    torch.manual_seed(0)
    torch.save(build_resnet18_scalogram().state_dict(), checkpoint_dir / "model.pth")
    return checkpoint_dir


@pytest.fixture(scope="session")
def trained_lgbm(bids_subset: Path, tmp_path_factory: pytest.TempPathFactory) -> LGBMDetector:
    """Returns a LightGBM detector trained once per session on the annotated subset."""
    checkpoint_dir = tmp_path_factory.mktemp("lgbm_checkpoint")
    detector = LGBMDetector(model_name="LGBM_test", checkpoint_dir=checkpoint_dir)
    detector.train(bids_subset)
    return detector


@pytest.fixture
def detector_factories(
    trained_lgbm: LGBMDetector, cnn_checkpoint: Path
) -> dict[str, Callable[[], BaseIEDDetector]]:
    """Provides one factory per implemented detector, configured to emit events quickly.

    The CNN loads seeded random weights from a checkpoint; a zero threshold forces the event
    extraction path to run.

    Returns:
        Mapping from detector name to a factory returning the detector.
    """
    return {
        "envelope": lambda: EnvelopeDetector(model_name="Env_test"),
        "lgbm": lambda: trained_lgbm,
        "cnn": lambda: CNNResNetDetector(
            model_name="CNN_test", device="cpu", prob_threshold=0.0, checkpoint_dir=cnn_checkpoint
        ),
        "cnn_subject_zscore": lambda: CNNResNetDetector(
            model_name="CNN_subject_test",
            device="cpu",
            prob_threshold=0.0,
            norm_mode="subject_zscore",
            checkpoint_dir=cnn_checkpoint,
        ),
    }

