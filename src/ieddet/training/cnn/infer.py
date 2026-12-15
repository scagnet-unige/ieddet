"""Predict stage of the CNN benchmark: raw sliding-window probabilities of every fold model.

For every (unit, fold), the fold model runs sliding-window inference, with the window placement
of CNNResNetDetector.predict, over the full recordings of

    its validation subjects  ->  fold_<k>/val_probs.parquet   (out-of-fold predictions)
    the test subjects        ->  fold_<k>/test_probs.parquet  (one file per fold model)

In the 'loso' scheme the validation subjects are the inner validation subjects of the fold (the
reference of its calibration) and the test subject is its held-out subject, scored by this model
only.

with one row per (recording, channel, window): recording, subject, channel, center_s (float64,
window center in seconds from recording start) and prob (sigmoid of the model output, stored as
inference.prob_dtype: float16 by default, float32 for the leave-one-subject-out run).
fold_<k>/predict.json records the time, window count and peak GPU memory of the files written
by the last call that computed probabilities for the fold.
No threshold, peak picking, matching or ensembling happens here: calibration, event metrics and
the fold ensemble on the test subjects are computed by the local analysis.
"""
import json
import logging
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ieddet.training.cnn.cache import load_affine, load_metas, load_si
from ieddet.training.cnn.config import TrainConfig, Unit
from ieddet.training.cnn.train import gpu_memory_mib, load_fold_model, load_folds, reset_gpu_peak, resolve_device
from ieddet.detectors.cnn import window_probabilities
from ieddet.utils.scalogram_norm import apply_affine, transform_spec

logger = logging.getLogger("cnn_bench")

PROB_FILES: tuple[str, str] = ("val_probs.parquet", "test_probs.parquet")
CATEGORY_COLUMNS: tuple[str, ...] = ("recording", "subject", "channel")


def channel_probabilities(
    models: list[nn.Module],
    spec_norm: np.ndarray,
    fs: float,
    cfg: TrainConfig,
    device: torch.device
) -> pd.DataFrame:
    """Computes the mean probability of the models over the sliding windows of one normalized channel.

    The window placement and the batched unfold inference are those of CNNResNetDetector
    (ieddet.detectors.cnn.window_probabilities).

    Args:
        models: Fold models.
        spec_norm: Normalized scalogram of the channel.
        fs: Sampling rate of the scalogram columns in Hz.
        cfg: Benchmark configuration.
        device: Device of the models.

    Returns:
        Table with the columns center_sec and prob.
    """
    centers, probs = window_probabilities(models, spec_norm, fs, cfg.window_s, cfg.overlap, cfg.infer_batch_size(device), device)
    return pd.DataFrame({"center_sec": centers, "prob": probs})


def recording_probabilities(
    cfg: TrainConfig,
    unit: Unit,
    recording: str,
    meta: dict[str, Any],
    model: nn.Module,
    device: torch.device
) -> pd.DataFrame:
    """Computes the window probabilities of one model on every channel of one cached recording.

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        recording: Recording prefix.
        meta: Recording metadata.
        model: Fold model.
        device: Device of the model.

    Returns:
        One row per (channel, window) with recording, subject, channel, center_s (float64) and prob
        (cfg.prob_dtype).
    """
    spec = np.load(cfg.cache_dir(unit.band, unit.tf_mode) / recording / "spec.npy", mmap_mode="r")
    params = load_affine(cfg, unit.band, unit.tf_mode, recording)[unit.norm_mode]

    frames = []
    for ch, ch_name in enumerate(meta["ch_names"]):
        a, b = params[ch]
        spec_norm = apply_affine(transform_spec(load_si(spec[ch], meta["is_power"]), unit.norm_mode, meta["is_power"]), a, b)
        df = channel_probabilities([model], spec_norm, meta["fs"], cfg, device)
        frames.append(pd.DataFrame({
            "recording": recording,
            "subject": meta["subject"],
            "channel": ch_name,
            "center_s": df["center_sec"].to_numpy(dtype=np.float64),
            "prob": df["prob"].to_numpy(dtype=np.dtype(cfg.prob_dtype)),
        }))
    return pd.concat(frames, ignore_index=True)


def as_categories(df: pd.DataFrame, columns: tuple[str, ...] = CATEGORY_COLUMNS) -> pd.DataFrame:
    """Stores the given string key columns as categories (compact in memory and in Parquet).

    Args:
        df: Table to convert.
        columns: Columns converted when present.

    Returns:
        The converted table.
    """
    return df.astype({c: "category" for c in columns if c in df.columns})


def write_parquet(df: pd.DataFrame, path: os.PathLike) -> None:
    """Writes a table to Parquet through a temporary file, so an interrupted write never looks complete.

    Args:
        df: Table to write.
        path: Destination path.
    """
    tmp_path = f"{path}.tmp"
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    os.replace(tmp_path, path)


def predict_unit(cfg: TrainConfig, unit: Unit, metas: dict[str, dict[str, Any]], device: torch.device) -> None:
    """Writes val_probs.parquet and test_probs.parquet for every fold of one unit.

    The test recordings are those of the configured test subjects, or of the held-out subject of
    the fold in the 'loso' scheme. Existing files are kept. A fold whose files are computed also
    gets predict.json: the files
    written, their windows and recordings, the prediction time and, on CUDA, the peaks of
    allocated and reserved GPU memory (gpu_predict_peak_mib, gpu_predict_reserved_mib).

    Args:
        cfg: Benchmark configuration.
        unit: Grid configuration.
        metas: Metadata of the cached recordings.
        device: Inference device.

    Raises:
        RuntimeError: If a split has no cached recording.
    """
    for fold, split in enumerate(load_folds(cfg, unit), start=1):
        fold_dir = cfg.fold_dir(unit, fold)
        val_name, test_name = PROB_FILES
        test_subjects = split["test"] if cfg.scheme == "loso" else cfg.test_subjects
        targets = {
            val_name: [rec for rec, meta in metas.items() if meta["subject"] in split["val"]],
            test_name: [rec for rec, meta in metas.items() if meta["subject"] in test_subjects],
        }
        pending = {name: recs for name, recs in targets.items() if not (fold_dir / name).exists()}
        if not pending:
            continue
        start = time.time()
        reset_gpu_peak(device)
        model = load_fold_model(cfg, unit, fold, device)
        counts, written = [], {}
        for name, recordings in pending.items():
            if not recordings:
                raise RuntimeError(f"{unit.id} fold {fold}: no cached recordings for {name}.")
            table = pd.concat([recording_probabilities(cfg, unit, rec, metas[rec], model, device) for rec in recordings],
                              ignore_index=True)
            write_parquet(as_categories(table), fold_dir / name)
            counts.append(f"{name} {len(table)} windows ({len(recordings)} recordings)")
            written[name] = {"n_windows": int(len(table)), "n_recordings": len(recordings)}
        gpu = gpu_memory_mib(device)
        record = {"files": written, "predict_time_s": time.time() - start, "device": str(device),
                  "gpu_predict_peak_mib": gpu["peak"], "gpu_predict_reserved_mib": gpu["reserved_peak"]}
        with open(fold_dir / "predict.json", "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        logger.info(f"{unit.id} fold {fold}: {', '.join(counts)} ({record['predict_time_s']:.1f} s)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_predict(cfg: TrainConfig) -> None:
    """Runs the predict stage for every unit of the grid.

    Args:
        cfg: Benchmark configuration.
    """
    device = resolve_device(cfg.device)
    logger.info(f"Predict stage on {device}")
    for band in cfg.bands:
        for tf_mode in cfg.tf_modes:
            metas = load_metas(cfg, band, tf_mode)
            for unit in (u for u in cfg.units() if u.band == band and u.tf_mode == tf_mode):
                predict_unit(cfg, unit, metas, device)
