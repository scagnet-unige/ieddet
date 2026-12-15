"""Tests of the CNN losses of ieddet.detectors.cnn_losses."""
import pytest
import torch

from ieddet.detectors.cnn_losses import BinaryFocalLossWithLogits, SoftSensitivityFPRLoss, TverskyLoss, build_loss

LOSSES = [BinaryFocalLossWithLogits, SoftSensitivityFPRLoss, TverskyLoss]


@pytest.mark.parametrize("loss_cls", LOSSES)
def test_loss_is_finite_scalar_with_gradient(loss_cls) -> None:
    """Checks that every loss is a finite scalar with finite gradients."""
    torch.manual_seed(0)
    logits = torch.randn(16, requires_grad=True)
    targets = torch.randint(0, 2, (16,)).float()

    loss = loss_cls()(logits, targets)
    loss.backward()

    assert loss.ndim == 0 and torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("loss_cls", LOSSES)
def test_loss_prefers_correct_predictions(loss_cls) -> None:
    """Checks that every loss is lower for correct than for inverted predictions."""
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0])
    correct = torch.tensor([6.0, 6.0, -6.0, -6.0])
    loss_fn = loss_cls()
    assert loss_fn(correct, targets) < loss_fn(-correct, targets)


@pytest.mark.parametrize("name", ["bce", "focal", "tversky", "soft_sens"])
def test_build_loss_by_name(name: str) -> None:
    """Checks that every loss name builds a working loss."""
    loss = build_loss(name)(torch.tensor([2.0, -2.0]), torch.tensor([1.0, 0.0]))
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_build_loss_defaults_and_overrides() -> None:
    """Checks the default loss parameters, their overrides and the refusal of unknown names."""
    assert build_loss("soft_sens").fnr_weight == 2.0
    assert build_loss("tversky", beta=0.9).beta == 0.9
    with pytest.raises(ValueError):
        build_loss("dice")
