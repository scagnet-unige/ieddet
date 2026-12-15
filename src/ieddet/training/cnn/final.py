"""Final stage of the CNN benchmark: deployment model of every unit of the (filtered) grid.

Mode 'all_subjects' (final.mode, default): the model is trained on the windows of every
subject, test subjects included, without validation, for a fixed number of epochs. The number of
epochs is final.epochs, or, with 'auto', the median best epoch of the unit's cross-validation
folds (fold_<k>/metrics.json, rounded to the nearest integer), so the train stage must have
completed for that unit. Without a validation set, the learning rate stays constant and there is
no checkpoint selection: the weights after the last epoch are kept.

Mode 'inner_val': the model is trained as a fold without held-out subject. The inner validation
subjects are drawn from every subject by the rule of the 'loso' scheme (one per stratum of
positive window counts, seed split.inner_seed), the others train, and early stopping, the
learning-rate schedule and the checkpoint follow the validation PR-AUC, as in train_fold (seed
split.seed). The model then scores the full recordings of its validation subjects, the reference
of its label-free calibration (the detection-rate transform of the local analysis), so its scores
mean what those of the leave-one-subject-out fold models mean.

Outputs, under runs/<unit>/final/: model.pth (state dict of build_resnet18_scalogram, loadable
by CNNResNetDetector through checkpoint_dir), history.csv (per epoch) and metrics.json (its
presence marks the training as complete and skipped on reruns); in mode 'inner_val' also
val_probs.parquet (format of the predict stage), written after the training.

The stage is not part of '--stage all': it runs only when requested, after the configuration
has been selected, e.g.

    ieddet-train cnn --config <yaml> --stage final --tf-modes cwt --norms channel_minmax --losses bce
"""
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ieddet.training.cnn.cache import load_metas
from ieddet.training.cnn.config import TrainConfig, Unit
from ieddet.training.cnn.data import WindowSet, crop_batch, normalize_windows, window_samples
from ieddet.training.cnn.infer import as_categories, recording_probabilities, write_parquet
from ieddet.training.folds import inner_validation_split
from ieddet.training.cnn.train import (
    build_model, configure_determinism, load_checkpoint, load_folds, positive_counts,
    resolve_device, train_fold,
)
from ieddet.detectors.cnn_losses import build_loss

logger = logging.getLogger("cnn_bench")


def final_dir(cfg: TrainConfig, unit: Unit) -> Path:
    """Returns the folder of the final model of a unit.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.

    Returns:
        runs/<unit>/final under the work directory.
    """
    return cfg.run_dir(unit) / "final"


def final_epochs(cfg: TrainConfig, unit: Unit) -> int:
    """Returns the number of training epochs of the final model of a unit (see the module docstring).

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.

    Returns:
        final.epochs, or the rounded median best epoch of the folds (at least 1) with 'auto'.

    Raises:
        FileNotFoundError: With final.epochs 'auto', when a fold of the unit has no metrics.json (or,
            in the 'loso' scheme, the unit has no folds.json).
    """
    if cfg.final_epochs != "auto":
        return int(cfg.final_epochs)
    if cfg.scheme == "loso" and not (cfg.run_dir(unit) / "folds.json").exists():
        raise FileNotFoundError(f"final.epochs is 'auto' but the folds of {unit.id} are missing; run the train stage for {unit.id} first.")
    n_folds = len(load_folds(cfg, unit)) if cfg.scheme == "loso" else cfg.n_folds
    best_epochs = []
    for fold in range(1, n_folds + 1):
        path = cfg.fold_dir(unit, fold) / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"final.epochs is 'auto' but {path} is missing; run the train stage for {unit.id} first.")
        with open(path, "r", encoding="utf-8") as fh:
            best_epochs.append(int(json.load(fh)["best_epoch"]))
    return max(1, int(np.floor(np.median(best_epochs) + 0.5)))


def train_final(
    cfg: TrainConfig,
    unit: Unit,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    windows: WindowSet,
    crop_len: int,
    device: torch.device
) -> dict[str, Any]:
    """Trains the final model of one unit on every window and writes its outputs.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        x_all: Normalized windows of every subject, on the device.
        y_all: Labels of every window, on the device.
        windows: Window set (subjects of the windows).
        crop_len: Model input length in samples.
        device: Training device.

    Returns:
        The final metrics written to metrics.json (epochs and their rule, seed, window counts,
        subjects, timing, device).
    """
    out_dir = final_dir(cfg, unit)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_epochs = final_epochs(cfg, unit)
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_idx = torch.arange(len(y_all), device=device)

    model = build_model(cfg).to(device)
    criterion = build_loss(unit.loss, **cfg.loss_params.get(unit.loss, {}))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history = []
    start = time.time()
    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator).to(device)]
        train_loss, n_seen = 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            batch_idx = order[i:i + cfg.batch_size]
            if len(batch_idx) < 2:
                continue
            xb = crop_batch(x_all[batch_idx], crop_len, random_offset=True, generator=generator)
            optimizer.zero_grad()
            loss = criterion(model(xb).view(-1), y_all[batch_idx])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_idx)
            n_seen += len(batch_idx)
        row = {"epoch": epoch, "train_loss": train_loss / max(n_seen, 1), "lr": optimizer.param_groups[0]["lr"],
               "epoch_time_s": time.time() - epoch_start}
        history.append(row)
        logger.info(f"{unit.id} final epoch {epoch}/{n_epochs}: train_loss {row['train_loss']:.4f} ({row['epoch_time_s']:.1f} s)")

    torch.save(model.state_dict(), out_dir / "model.pth")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    result = {
        "unit": unit.id, "band": unit.band.id, "tf_mode": unit.tf_mode, "norm_mode": unit.norm_mode, "loss": unit.loss,
        "epochs": n_epochs, "epochs_rule": "fixed" if cfg.final_epochs != "auto" else "median best_epoch of the folds",
        "seed": cfg.seed, "n_train_windows": int(len(train_idx)), "n_positive_windows": int(y_all.sum().item()),
        "train_subjects": sorted(set(windows.subject.tolist())), "train_time_s": time.time() - start, "device": str(device),
        "deterministic": cfg.deterministic,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def final_split(cfg: TrainConfig, windows: WindowSet, subjects: list[str]) -> dict[str, list[str]]:
    """Returns the subjects of the final model in mode 'inner_val'.

    Args:
        cfg: Benchmark configuration.
        windows: Window set of the (band, tf_mode).
        subjects: Subjects of the cached recordings.

    Returns:
        {'train', 'val'}: inner_validation_split of every subject with seed split.inner_seed.
    """
    return inner_validation_split(subjects, positive_counts(windows), cfg.inner_val_subjects, cfg.inner_seed)


def predict_final_validation(
    cfg: TrainConfig,
    unit: Unit,
    metas: dict[str, dict[str, Any]],
    val_subjects: list[str],
    device: torch.device
) -> None:
    """Writes final/val_probs.parquet: the final model on the full recordings of its validation subjects.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        metas: Metadata of the cached recordings.
        val_subjects: Validation subjects of the final model.
        device: Inference device.

    Raises:
        RuntimeError: If no cached recording belongs to the validation subjects.
    """
    out_dir = final_dir(cfg, unit)
    recordings = [rec for rec, meta in metas.items() if meta["subject"] in val_subjects]
    if not recordings:
        raise RuntimeError(f"{unit.id} final: no cached recordings of the validation subjects {val_subjects}.")
    start = time.time()
    model = load_checkpoint(out_dir / "model.pth", device)
    table = pd.concat([recording_probabilities(cfg, unit, rec, metas[rec], model, device) for rec in recordings], ignore_index=True)
    write_parquet(as_categories(table), out_dir / "val_probs.parquet")
    logger.info(f"{unit.id} final: val_probs {len(table)} windows ({len(recordings)} recordings, {time.time() - start:.1f} s)")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_final_inner_val(cfg: TrainConfig) -> None:
    """Trains and calibrates the final model of every unit in mode 'inner_val' (module docstring).

    Training is skipped when final/metrics.json exists and the prediction when
    final/val_probs.parquet exists, so an interrupted stage resumes.

    Args:
        cfg: Benchmark configuration.
    """
    device = resolve_device(cfg.device)
    configure_determinism(cfg, device)
    pending = [u for u in cfg.units()
               if not ((final_dir(cfg, u) / "metrics.json").exists() and (final_dir(cfg, u) / "val_probs.parquet").exists())]
    logger.info(f"Final stage (inner_val) on {device}: {len(pending)} of {len(cfg.units())} units pending")
    for band in cfg.bands:
        for tf_mode in cfg.tf_modes:
            units = [u for u in pending if u.band == band and u.tf_mode == tf_mode]
            if not units:
                continue
            metas = load_metas(cfg, band, tf_mode)
            first = next(iter(metas.values()))
            crop_len = window_samples(cfg, first["fs"])
            windows = WindowSet.load(cfg.windows_dir(band, tf_mode) / "windows.npz")
            split = final_split(cfg, windows, [meta["subject"] for meta in metas.values()])
            logger.info(f"Final split {band.id}/{tf_mode}: validation {split['val']}, {len(split['train'])} training subjects")
            y_all = torch.as_tensor(windows.label, device=device)
            to_train = [u for u in units if not (final_dir(cfg, u) / "metrics.json").exists()]
            for norm_mode in sorted({u.norm_mode for u in to_train}, key=cfg.norm_modes.index):
                x_all = torch.as_tensor(normalize_windows(cfg, band, tf_mode, windows, norm_mode, first["is_power"]), device=device)
                for unit in (u for u in to_train if u.norm_mode == norm_mode):
                    out_dir = final_dir(cfg, unit)
                    result = train_fold(cfg, unit, 0, split, x_all, y_all, windows, crop_len, device, out_dir=out_dir)
                    result |= {"mode": "inner_val", "seed": cfg.seed, "inner_seed": cfg.inner_seed,
                               "epochs_rule": "early stopping on the validation PR-AUC"}
                    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
                        json.dump(result, fh, indent=2)
                del x_all
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            for unit in units:
                if not (final_dir(cfg, unit) / "val_probs.parquet").exists():
                    predict_final_validation(cfg, unit, metas, split["val"], device)


def run_final(cfg: TrainConfig) -> None:
    """Trains the final model of every unit of the grid whose final outputs are missing.

    Mode 'inner_val' is delegated to run_final_inner_val; mode 'all_subjects' trains the units
    whose final/metrics.json is missing.

    Args:
        cfg: Benchmark configuration.
    """
    if cfg.final_mode == "inner_val":
        run_final_inner_val(cfg)
        return
    device = resolve_device(cfg.device)
    configure_determinism(cfg, device)
    pending = [u for u in cfg.units() if not (final_dir(cfg, u) / "metrics.json").exists()]
    logger.info(f"Final stage on {device}: {len(pending)} of {len(cfg.units())} units pending")
    for band in cfg.bands:
        for tf_mode in cfg.tf_modes:
            units = [u for u in pending if u.band == band and u.tf_mode == tf_mode]
            if not units:
                continue
            metas = load_metas(cfg, band, tf_mode)
            first = next(iter(metas.values()))
            crop_len = window_samples(cfg, first["fs"])
            windows = WindowSet.load(cfg.windows_dir(band, tf_mode) / "windows.npz")
            y_all = torch.as_tensor(windows.label, device=device)
            for norm_mode in sorted({u.norm_mode for u in units}, key=cfg.norm_modes.index):
                x_all = torch.as_tensor(normalize_windows(cfg, band, tf_mode, windows, norm_mode, first["is_power"]), device=device)
                for unit in (u for u in units if u.norm_mode == norm_mode):
                    train_final(cfg, unit, x_all, y_all, windows, crop_len, device)
                del x_all
                if device.type == "cuda":
                    torch.cuda.empty_cache()
