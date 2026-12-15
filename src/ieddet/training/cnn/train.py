"""Train stage of the CNN benchmark: subject-wise cross-validation of every grid unit.

The folds are subject-wise K folds (scheme 'kfold') or one fold per subject with an inner
validation split stratified by positive window counts (scheme 'loso'), both from
ieddet.training.folds.
Checkpoints are selected on validation PR-AUC, which, unlike the validation loss, is comparable
across loss functions. Completed folds (metrics.json present) are skipped. With
training.deterministic the stage uses deterministic algorithms only (configure_determinism,
build_model).
"""
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ieddet.training.cnn.cache import load_metas
from ieddet.training.cnn.config import TrainConfig, Unit
from ieddet.training.cnn.data import WindowSet, crop_batch, normalize_windows, window_samples
from ieddet.training.folds import make_folds, make_loso_folds
from ieddet.detectors.cnn_losses import build_loss
from ieddet.detectors.cnn import build_resnet18_scalogram

logger = logging.getLogger("cnn_bench")

# Workspace setting that makes cuBLAS deterministic; read when cuBLAS is first initialized
CUBLAS_WORKSPACE: str = ":4096:8"


class SpatialMean(nn.Module):
    """Global average pooling computed as the mean over height and width.

    Equal to nn.AdaptiveAvgPool2d(1) and without parameters, so state dicts are interchangeable
    with build_resnet18_scalogram; unlike AdaptiveAvgPool2d, its CUDA backward is deterministic.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Averages every feature map.

        Args:
            x: Feature maps of shape (batch, channels, height, width).

        Returns:
            Tensor of shape (batch, channels, 1, 1).
        """
        return x.mean(dim=(2, 3), keepdim=True)


def set_cublas_workspace(cfg: TrainConfig) -> None:
    """Sets the cuBLAS workspace of deterministic runs before CUDA is first used.

    Args:
        cfg: Benchmark configuration; nothing is changed unless cfg.deterministic.
    """
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)


def configure_determinism(cfg: TrainConfig, device: torch.device) -> None:
    """Selects the cuDNN and PyTorch algorithms of a training stage.

    Deterministic runs disable cuDNN autotuning, request deterministic cuDNN algorithms and
    deterministic PyTorch operations (with a warning, not an error, for an operation without a
    deterministic implementation, so the run is not lost; the warning names the operation). Other
    runs keep cuDNN autotuning on CUDA, as before.

    Args:
        cfg: Benchmark configuration.
        device: Training device.
    """
    if cfg.deterministic:
        set_cublas_workspace(cfg)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    elif device.type == "cuda":
        torch.backends.cudnn.benchmark = True


def build_model(cfg: TrainConfig) -> nn.Module:
    """Builds the network trained by the benchmark.

    Deterministic runs replace the adaptive average pooling by SpatialMean, which computes the same
    values with a deterministic backward; the state dict is unchanged.

    Args:
        cfg: Benchmark configuration.

    Returns:
        The untrained network.
    """
    model = build_resnet18_scalogram()
    if cfg.deterministic:
        model.avgpool = SpatialMean()
    return model


def resolve_device(device: str) -> torch.device:
    """Resolves the torch device of a device setting.

    Args:
        device: 'auto' (CUDA when available, else the CPU) or a torch device name.

    Returns:
        The torch device.
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def reset_gpu_peak(device: torch.device) -> None:
    """Resets the peak memory statistics of a CUDA device; does nothing on other devices.

    Args:
        device: Device of the stage.
    """
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def gpu_memory_mib(device: torch.device) -> dict[str, float | None]:
    """Returns the memory of a CUDA device since the last reset_gpu_peak, in MiB.

    Args:
        device: Device of the stage.

    Returns:
        'allocated' (tensors allocated now), 'peak' (largest allocation since the reset) and
        'reserved_peak' (largest memory held by the caching allocator since the reset); None
        values on a device other than CUDA.
    """
    if device.type != "cuda":
        return {"allocated": None, "peak": None, "reserved_peak": None}
    mib = float(2 ** 20)
    return {
        "allocated": torch.cuda.memory_allocated(device) / mib,
        "peak": torch.cuda.max_memory_allocated(device) / mib,
        "reserved_peak": torch.cuda.max_memory_reserved(device) / mib,
    }


def positive_counts(windows: WindowSet) -> dict[str, int]:
    """Counts the positive windows of every subject of a window set.

    With neg_pos_ratio 1 and one positive window per annotation, the count is the number of
    annotated events of the subject in the window set.

    Args:
        windows: Window set.

    Returns:
        Mapping from subject to its number of positive windows (subjects without windows absent).
    """
    subjects, counts = np.unique(windows.subject[windows.label > 0.5], return_counts=True)
    return {str(s): int(c) for s, c in zip(subjects, counts)}


def build_folds(cfg: TrainConfig, windows: WindowSet, subjects: list[str]) -> list[dict[str, list[str]]]:
    """Builds the folds of the configured scheme.

    Args:
        cfg: Benchmark configuration.
        windows: Window set of the (band, tf_mode).
        subjects: Subjects of the cached recordings (the held-out subjects of the 'loso' scheme).

    Returns:
        make_loso_folds for the 'loso' scheme, make_folds otherwise.
    """
    if cfg.scheme == "loso":
        return make_loso_folds(subjects, positive_counts(windows), cfg.inner_val_subjects, cfg.inner_seed)
    return make_folds(list(windows.subject), cfg.test_subjects, cfg.n_folds, cfg.seed)


def check_held_out(split: dict[str, list[str]]) -> None:
    """Checks that the held-out subjects of a fold are neither trained nor validated on.

    Args:
        split: Subjects of a fold; folds without 'test' pass.

    Raises:
        RuntimeError: If a held-out subject is among the training or validation subjects.
    """
    leaked = set(split.get("test", [])) & (set(split["train"]) | set(split["val"]))
    if leaked:
        raise RuntimeError(f"Held-out subjects {sorted(leaked)} are among the training or validation subjects of the fold.")


def window_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Computes the threshold-free window-level metrics.

    Args:
        labels: Window labels.
        probs: Window probabilities.

    Returns:
        pr_auc (average precision) and roc_auc; NaN when only one class is present.
    """
    if len(np.unique(labels)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {
        "pr_auc": float(average_precision_score(labels, probs)),
        "roc_auc": float(roc_auc_score(labels, probs)),
    }


@torch.no_grad()
def predict_windows(model: nn.Module, x: torch.Tensor, crop_len: int, batch_size: int) -> torch.Tensor:
    """Computes the logits of center-cropped windows, without gradient tracking.

    Args:
        model: Network, set to evaluation mode.
        x: Extended windows (N, F, W_ext).
        crop_len: Model input length in samples.
        batch_size: Windows per forward pass.

    Returns:
        Logits (N,).
    """
    model.eval()
    logits = [model(crop_batch(x[i:i + batch_size], crop_len, random_offset=False)).view(-1) for i in range(0, len(x), batch_size)]
    return torch.cat(logits) if logits else torch.empty(0, device=x.device)


def train_fold(
    cfg: TrainConfig,
    unit: Unit,
    fold: int,
    split: dict[str, list[str]],
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    windows: WindowSet,
    crop_len: int,
    device: torch.device,
    out_dir: Path | None = None
) -> dict[str, Any]:
    """Trains one fold and writes model.pth, history.csv and metrics.json.

    The best epoch by validation PR-AUC (negative validation loss when undefined) is kept; the
    learning rate is reduced on plateau and training stops early after early_stop_patience epochs
    without improvement. On CUDA the metrics also hold the GPU memory of the fold: the window set
    resident before training (gpu_resident_mib) and the peaks of allocated and reserved memory
    during training (gpu_train_peak_mib, gpu_train_reserved_mib, resident window set included).

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        fold: Fold number (1-based; 0 for the final stage in mode inner_val); the training seed is
            cfg.seed + fold.
        split: Training and validation subjects of the fold, and its held-out subjects under 'test'
            in the 'loso' scheme (recorded as test_subjects).
        x_all: Normalized windows of every subject, on the device.
        y_all: Labels of every window, on the device.
        windows: Window set (subjects of the windows).
        crop_len: Model input length in samples.
        device: Training device.
        out_dir: Output folder; None writes to cfg.fold_dir(unit, fold).

    Returns:
        The fold metrics (best epoch, validation metrics, timing, window counts, subjects).

    Raises:
        RuntimeError: If the training or validation set is empty, or a held-out subject is among the
            training or validation subjects (check_held_out).
    """
    check_held_out(split)
    out_dir = cfg.fold_dir(unit, fold) if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg.seed + fold
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    train_idx = torch.as_tensor(windows.indices_for_subjects(split["train"]), device=device)
    val_idx = torch.as_tensor(windows.indices_for_subjects(split["val"]), device=device)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise RuntimeError(f"{unit.id} fold {fold}: empty train or validation set.")
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    y_val_np = y_val.cpu().numpy()

    reset_gpu_peak(device)
    gpu_resident = gpu_memory_mib(device)["allocated"]
    model = build_model(cfg).to(device)
    criterion = build_loss(unit.loss, **cfg.loss_params.get(unit.loss, {}))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=cfg.lr_patience)

    history = []
    best: dict[str, Any] = {}
    epochs_without_improvement = 0
    fold_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator).to(device)]
        train_loss, n_seen = 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            batch_idx = order[i:i + cfg.batch_size]
            if len(batch_idx) < 2:
                continue
            xb = crop_batch(x_all[batch_idx], crop_len, random_offset=True, generator=generator)
            yb = y_all[batch_idx]
            optimizer.zero_grad()
            loss = criterion(model(xb).view(-1), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_idx)
            n_seen += len(batch_idx)

        val_logits = predict_windows(model, x_val, crop_len, cfg.infer_batch_size(device))
        val_loss = float(criterion(val_logits, y_val).item())
        val_probs = torch.sigmoid(val_logits).cpu().numpy()
        metrics = window_metrics(y_val_np, val_probs)
        score = metrics["pr_auc"] if np.isfinite(metrics["pr_auc"]) else -val_loss
        scheduler.step(score)

        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(n_seen, 1),
            "val_loss": val_loss,
            "val_pr_auc": metrics["pr_auc"],
            "val_roc_auc": metrics["roc_auc"],
            "val_acc": float(((val_probs >= 0.5) == (y_val_np >= 0.5)).mean()),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": time.time() - epoch_start,
        }
        history.append(row)
        logger.info(f"{unit.id} fold {fold} epoch {epoch}: train_loss {row['train_loss']:.4f} "
                    f"val_loss {val_loss:.4f} val_pr_auc {metrics['pr_auc']:.4f} ({row['epoch_time_s']:.1f} s)")

        if score > best.get("score", -np.inf):
            best = {"score": score, "best_epoch": epoch, **{k: row[k] for k in ("val_loss", "val_pr_auc", "val_roc_auc", "val_acc")}}
            torch.save(model.state_dict(), out_dir / "model.pth")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stop_patience:
                logger.info(f"{unit.id} fold {fold}: early stop at epoch {epoch}")
                break

    if "best_epoch" not in best:
        # Non-finite validation scores on every epoch: the final weights are kept
        torch.save(model.state_dict(), out_dir / "model.pth")
        best = {"best_epoch": len(history), **{k: history[-1][k] for k in ("val_loss", "val_pr_auc", "val_roc_auc", "val_acc")}}
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    best.pop("score", None)
    gpu = gpu_memory_mib(device)
    result = {
        "unit": unit.id,
        "band": unit.band.id,
        "tf_mode": unit.tf_mode,
        "norm_mode": unit.norm_mode,
        "loss": unit.loss,
        "fold": fold,
        **best,
        "epochs_run": len(history),
        "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
        "train_time_s": time.time() - fold_start,
        "n_train_windows": int(len(train_idx)),
        "n_val_windows": int(len(val_idx)),
        "train_subjects": split["train"],
        "val_subjects": split["val"],
        **({"test_subjects": split["test"]} if "test" in split else {}),
        "device": str(device),
        "deterministic": cfg.deterministic,
        "gpu_resident_mib": gpu_resident,
        "gpu_train_peak_mib": gpu["peak"],
        "gpu_train_reserved_mib": gpu["reserved_peak"],
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def run_train(cfg: TrainConfig) -> None:
    """Trains all pending (unit, fold) pairs, loading each normalized window set once.

    Args:
        cfg: Benchmark configuration.
    """
    device = resolve_device(cfg.device)
    configure_determinism(cfg, device)
    logger.info(f"Train stage on {device}: {len(cfg.units())} units x {fold_description(cfg)}"
                f"{' (deterministic)' if cfg.deterministic else ''}")

    for band in cfg.bands:
        for tf_mode in cfg.tf_modes:
            metas = load_metas(cfg, band, tf_mode)
            first = next(iter(metas.values()))
            crop_len = window_samples(cfg, first["fs"])
            windows = WindowSet.load(cfg.windows_dir(band, tf_mode) / "windows.npz")
            folds = build_folds(cfg, windows, [meta["subject"] for meta in metas.values()])
            y_all = torch.as_tensor(windows.label, device=device)

            for norm_mode in cfg.norm_modes:
                units = [Unit(band, tf_mode, norm_mode, loss) for loss in cfg.losses]
                pending = [(u, k) for u in units for k in range(1, len(folds) + 1)
                           if not (cfg.fold_dir(u, k) / "metrics.json").exists()]
                if not pending:
                    logger.info(f"{band.id}/{tf_mode}/{norm_mode}: all folds complete, skipping")
                    continue
                x_np = normalize_windows(cfg, band, tf_mode, windows, norm_mode, first["is_power"])
                x_all = torch.as_tensor(x_np, device=device)
                del x_np
                for unit, fold in pending:
                    with open(_folds_path(cfg, unit), "w", encoding="utf-8") as fh:
                        json.dump(folds, fh, indent=2)
                    train_fold(cfg, unit, fold, folds[fold - 1], x_all, y_all, windows, crop_len, device)
                del x_all
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def fold_description(cfg: TrainConfig) -> str:
    """Describes the folds of the configured scheme for the log.

    Args:
        cfg: Benchmark configuration.

    Returns:
        e.g. '5 folds' or 'one fold per subject (4 inner validation subjects)'.
    """
    if cfg.scheme == "loso":
        return f"one fold per subject ({cfg.inner_val_subjects} inner validation subjects)"
    return f"{cfg.n_folds} folds"


def _folds_path(cfg: TrainConfig, unit: Unit) -> Path:
    """Returns the folds.json path of a configuration, creating its folder.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.

    Returns:
        The path of folds.json.
    """
    path = cfg.run_dir(unit) / "folds.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_folds(cfg: TrainConfig, unit: Unit) -> list[dict[str, list[str]]]:
    """Reads the subject folds of a configuration (folds.json).

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.

    Returns:
        One {'train', 'val'} mapping per fold, with 'test' (the held-out subject) in the 'loso'
        scheme.
    """
    with open(cfg.run_dir(unit) / "folds.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_checkpoint(path: Path, device: torch.device) -> nn.Module:
    """Loads a state dict of build_resnet18_scalogram, in evaluation mode.

    Args:
        path: model.pth file.
        device: Device receiving the model.

    Returns:
        The network.
    """
    model = build_resnet18_scalogram()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def load_fold_model(cfg: TrainConfig, unit: Unit, fold: int, device: torch.device) -> nn.Module:
    """Loads the best checkpoint of one fold of a unit, in evaluation mode.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        fold: Fold number (1-based).
        device: Device receiving the model.

    Returns:
        The network.
    """
    return load_checkpoint(cfg.fold_dir(unit, fold) / "model.pth", device)
