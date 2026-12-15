"""Losses of the CNN detector and the CNN benchmark (loss_fn: bce, focal, tversky, soft_sens).

Every loss takes raw logits (the model has no final sigmoid) and float targets in {0, 1} of the
same shape. The set-level losses (tversky, soft_sens) compare soft counts over the whole batch,
so their value depends on the batch composition.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLossWithLogits(nn.Module):
    """Focal loss of Lin et al. 2017 on logits.

    Binary cross-entropy weighted by (1 - p_t)^gamma, where p_t is the predicted probability of the
    true class, so confidently correct windows contribute little and training concentrates on the
    hard ones.

    Attributes:
        alpha: Weight of the positive class (1 - alpha for the negative class); None disables the
            class weight.
        gamma: Focusing exponent.
        reduction: 'mean', 'sum' or 'none'.
    """
    def __init__(self, alpha: float | None = 0.5, gamma: float = 2.0, reduction: str = 'mean') -> None:
        """Initializes the loss.

        Args:
            alpha: Weight of the positive class; None disables the class weight.
            gamma: Focusing exponent.
            reduction: 'mean', 'sum' or 'none'.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the focal loss of logits against targets.

        Args:
            inputs: Logits.
            targets: Float targets in {0, 1}, same shape.

        Returns:
            The loss reduced as configured (a scalar, or one value per element for 'none').
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        probabilities = torch.sigmoid(inputs)
        pt = targets * probabilities + (1.0 - targets) * (1.0 - probabilities)
        focal_weight = (1.0 - pt) ** self.gamma
        
        if self.alpha is not None:
            alpha_weight = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
            focal_weight = alpha_weight * focal_weight
            
        final_loss = focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return final_loss.mean()
        elif self.reduction == 'sum':
            return final_loss.sum()
        return final_loss


class SoftSensitivityFPRLoss(nn.Module):
    """Soft sensitivity and false-positive-rate loss over the batch.

    The loss is fnr_weight * (1 - sensitivity) + fpr_weight * false positive rate, with the sigmoid
    probabilities counted as fractional detections so that it stays differentiable. A larger
    fnr_weight favours sensitivity.

    Attributes:
        fpr_weight: Weight of the false positive rate.
        fnr_weight: Weight of the miss rate (1 - sensitivity).
        eps: Constant added to the denominators.
    """
    def __init__(self, fpr_weight: float = 1.0, fnr_weight: float = 1.0, eps: float = 1e-7) -> None:
        """Initializes the loss.

        Args:
            fpr_weight: Weight of the false positive rate.
            fnr_weight: Weight of the miss rate (1 - sensitivity).
            eps: Constant added to the denominators.
        """
        super().__init__()
        self.fpr_weight = fpr_weight
        self.fnr_weight = fnr_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the loss of a batch.

        Args:
            logits: Logits.
            targets: Float targets in {0, 1}, same shape.

        Returns:
            Scalar loss of the batch.
        """
        probs = torch.sigmoid(logits)
        
        soft_tp = torch.sum(probs * targets)
        soft_fp = torch.sum(probs * (1.0 - targets))
        soft_fn = torch.sum((1.0 - probs) * targets)
        soft_tn = torch.sum((1.0 - probs) * (1.0 - targets))
        
        soft_sensitivity = soft_tp / (soft_tp + soft_fn + self.eps)
        soft_fpr = soft_fp / (soft_fp + soft_tn + self.eps)
        
        return self.fnr_weight * (1.0 - soft_sensitivity) + self.fpr_weight * soft_fpr


class TverskyLoss(nn.Module):
    """Tversky loss over the batch: 1 - TP / (TP + alpha FP + beta FN).

    Counts are soft counts from the sigmoid probabilities. beta > alpha penalizes missed IEDs more
    than false detections (favours sensitivity); alpha > beta the reverse; alpha = beta = 0.5 gives
    the Dice loss.

    Attributes:
        alpha: Weight of the false positives.
        beta: Weight of the false negatives.
        eps: Constant added to the denominator.
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-7) -> None:
        """Initializes the loss.

        Args:
            alpha: Weight of the false positives.
            beta: Weight of the false negatives.
            eps: Constant added to the denominator.
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the loss of a batch.

        Args:
            logits: Logits.
            targets: Float targets in {0, 1}, same shape.

        Returns:
            Scalar loss of the batch.
        """
        probs = torch.sigmoid(logits)
        
        soft_tp = torch.sum(probs * targets)
        soft_fp = torch.sum(probs * (1.0 - targets))
        soft_fn = torch.sum((1.0 - probs) * targets)
        
        tversky_index = soft_tp / (soft_tp + self.alpha * soft_fp + self.beta * soft_fn + self.eps)
        
        return 1.0 - tversky_index


LOSS_CLASSES: dict[str, type[nn.Module]] = {
    "bce": nn.BCEWithLogitsLoss,
    "focal": BinaryFocalLossWithLogits,
    "tversky": TverskyLoss,
    "soft_sens": SoftSensitivityFPRLoss,
}

DEFAULT_LOSS_PARAMS: dict[str, dict[str, float]] = {
    "bce": {},
    "focal": {"alpha": 0.5, "gamma": 2.0},
    "tversky": {"alpha": 0.3, "beta": 0.7},
    "soft_sens": {"fpr_weight": 1.0, "fnr_weight": 2.0},
}


def build_loss(name: str, **params: float) -> nn.Module:
    """Instantiates a loss by name.

    Args:
        name: One of LOSS_CLASSES ('bce', 'focal', 'tversky', 'soft_sens').
        **params: Constructor arguments overriding DEFAULT_LOSS_PARAMS, which hold the values used
            by CNNResNetDetector training.

    Returns:
        The loss module.

    Raises:
        ValueError: If name is unknown.
    """
    if name not in LOSS_CLASSES:
        raise ValueError(f"Unknown loss '{name}'. Expected one of {sorted(LOSS_CLASSES)}.")
    return LOSS_CLASSES[name](**{**DEFAULT_LOSS_PARAMS[name], **params})
