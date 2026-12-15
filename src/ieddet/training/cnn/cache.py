"""Cache stage of the CNN benchmark.

Computes the full-recording scalogram of every channel once per (band, tf_mode), the per-channel
normalization parameters of every mode, and the annotated positive and background negative
windows used for training.

Scalograms are stored scaled to microvolts (amplitude) or squared microvolts (power): amplitude
in float16, which keeps about three significant digits over the iEEG range, and power in
float32, whose dynamic range exceeds float16. load_si restores SI units.
"""
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np

from ieddet.training.cnn.config import Band, TrainConfig, base_tf_mode
from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.cnn import CNNResNetDetector
from ieddet.utils.annotations import read_interpretation
from ieddet.utils.bids import recording_key
from ieddet.utils.channel_mask import load_channel_mask
from ieddet.utils.paths import resolve_repo_path
from ieddet.utils.windows import extract_centered_windows, get_safe_negative_slices
from ieddet.utils.scalogram_norm import (
    channel_affine,
    channel_sample,
    is_power_output,
    subject_affine,
    transform_spec,
)

logger = logging.getLogger("cnn_bench")

PER_CHANNEL_MODES: tuple[str, ...] = ("legacy", "channel_minmax", "none")


def storage_scale(is_power: bool) -> float:
    """Returns the factor applied to SI values before storage.

    Args:
        is_power: Whether the scalogram holds power.

    Returns:
        1e12 for power (uV^2), 1e6 for amplitude (uV).
    """
    return 1e12 if is_power else 1e6


def storage_dtype(is_power: bool) -> type:
    """Returns the storage type of a cached scalogram.

    Args:
        is_power: Whether the scalogram holds power.

    Returns:
        float32 for power (superlets, wider range), float16 for amplitude (cwt).
    """
    return np.float32 if is_power else np.float16


def load_si(stored: np.ndarray, is_power: bool) -> np.ndarray:
    """Converts stored scalogram values back to float32 SI units.

    Args:
        stored: Stored values.
        is_power: Whether the scalogram holds power.

    Returns:
        The values in volts or volts squared.
    """
    return stored.astype(np.float32) / np.float32(storage_scale(is_power))


def recording_prefix(path: Path) -> str:
    """Returns the BIDS file name without the _ieeg suffix and extension, unique per recording.

    Args:
        path: Recording file.

    Returns:
        The prefix.
    """
    return path.name.rsplit("_ieeg", 1)[0]


def subject_of(path: Path) -> str:
    """Returns the subject label of a recording file: the file name up to the first underscore (sub-XX).

    Args:
        path: Recording file.

    Returns:
        The subject label.
    """
    return path.name.split("_")[0]


def find_annotation_file(bids_root: Path, subject: str) -> Path | None:
    """Finds the ground-truth interpretation TSV of a subject.

    The file is read from the derivatives folder with the same naming convention as
    src/ieddet/utils/annotations.py.

    Args:
        bids_root: Annotated BIDS dataset.
        subject: Subject label (sub-XX).

    Returns:
        The TSV, or None when the subject has none.

    Raises:
        ValueError: If several interpretation files match.
    """
    matches = sorted((bids_root / "derivatives").glob(f"{subject}_*interpretation.tsv"))
    if len(matches) > 1:
        raise ValueError(f"Several interpretation files for {subject}: {[m.name for m in matches]}")
    return matches[0] if matches else None


def make_detector(cfg: TrainConfig, band: Band, tf_mode: str) -> CNNResNetDetector:
    """Builds a CNNResNetDetector carrying the preprocessing and TF settings of a cache entry.

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.

    Returns:
        The weightless detector, on CPU.
    """
    params = dict(cfg.tf_params.get(tf_mode, {}))
    params.pop("base", None)
    if "superlet_ord" in params:
        params["superlet_ord"] = tuple(params["superlet_ord"])
    if "nv" in params:
        params["cwt_nv"] = int(params.pop("nv"))
    return CNNResNetDetector(
        model_name=f"bench_{band.id}_{tf_mode}",
        fmin=band.fmin,
        fmax=band.fmax,
        window_s=cfg.window_s,
        overlap=cfg.overlap,
        apply_notch=cfg.apply_notch,
        tf_mode=base_tf_mode(cfg.tf_params, tf_mode),
        device="cpu",
        **params,
    )


def list_recordings(cfg: TrainConfig) -> list[Path]:
    """Lists the recordings of the benchmark dataset (find_recordings).

    Args:
        cfg: Benchmark configuration.

    Returns:
        The recording paths.

    Raises:
        FileNotFoundError: If there is no recording.
    """
    recordings = BaseIEDDetector.find_recordings(cfg.bids_root)
    if not recordings:
        raise FileNotFoundError(f"No recordings found under {cfg.bids_root}")
    return recordings


def cache_recording(cfg: TrainConfig, band: Band, tf_mode: str, path: Path, out_dir: Path) -> dict[str, Any]:
    """Caches the scalogram, signal and normalization parameters of one recording.

    The recording is preprocessed, its scalogram and signal are stored, and the affine parameters
    of every normalization mode are fitted on the stored values. meta.json is written last and
    marks completion; an existing meta.json is returned unchanged.

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.
        path: Recording file.
        out_dir: Cache folder of the recording.

    Returns:
        The recording metadata (meta.json).

    Raises:
        ValueError: If the scalogram shapes of the channels differ.
    """
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    detector = make_detector(cfg, band, tf_mode)
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    raw = detector.preprocess(raw, file_path=path)
    fs = float(raw.info["sfreq"])
    signal = raw.get_data().astype(np.float32)
    is_power = is_power_output(detector.tf_mode)
    scale, dtype = storage_scale(is_power), storage_dtype(is_power)

    spec_store = None
    freqs_ref = None
    affine: dict[str, list[list[float]]] = {mode: [] for mode in PER_CHANNEL_MODES}
    subject_samples = []

    for ch_idx, ch_signal in enumerate(signal):
        spec, freqs = detector._extract_tf(ch_signal.astype(np.float64), fs)
        if spec_store is None:
            freqs_ref = np.asarray(freqs, dtype=np.float64)
            spec_store = np.lib.format.open_memmap(
                out_dir / "spec.npy", mode="w+", dtype=dtype, shape=(len(signal), spec.shape[0], spec.shape[1])
            )
        if spec.shape != spec_store.shape[1:]:
            raise ValueError(f"{path.name}: channel {ch_idx} scalogram shape {spec.shape} differs from {spec_store.shape[1:]}")

        spec_store[ch_idx] = (spec * scale).astype(dtype)
        # Parameters are fitted on the stored values, so cached windows reproduce them exactly
        spec_si = load_si(spec_store[ch_idx], is_power)
        for mode in PER_CHANNEL_MODES:
            affine[mode].append(list(channel_affine(transform_spec(spec_si, mode, is_power), mode)))
        subject_samples.append(channel_sample(transform_spec(spec_si, "subject_zscore", is_power)))

    spec_store.flush()
    del spec_store
    np.save(out_dir / "signal.npy", signal)
    affine["subject_zscore"] = [list(subject_affine(subject_samples))] * len(signal)
    with open(out_dir / "affine.json", "w", encoding="utf-8") as fh:
        json.dump(affine, fh)

    meta = {
        "recording": recording_prefix(path),
        "subject": subject_of(path),
        "source_path": path.as_posix(),
        "fs": fs,
        "n_samples": int(signal.shape[1]),
        "duration_s": float(signal.shape[1] / fs),
        "ch_names": list(raw.ch_names),
        "freqs": freqs_ref.tolist(),
        "is_power": is_power,
        "storage_scale": scale,
        "storage_dtype": np.dtype(dtype).name,
        "cache_time_s": time.time() - start,
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    logger.info(f"Cached {meta['recording']} [{band.id}/{tf_mode}]: {len(signal)} ch, "
                f"{len(freqs_ref)} freqs, {meta['duration_s']:.0f} s in {meta['cache_time_s']:.1f} s")
    return meta


def load_annotations(cfg: TrainConfig, meta: dict[str, Any]) -> tuple[dict[str, list[float]], list[str]]:
    """Reads the annotated onsets of a cached recording.

    Args:
        cfg: Benchmark configuration.
        meta: Recording metadata.

    Returns:
        The sorted onsets per recorded channel, and the annotated channel names absent from the
        recording.
    """
    tsv = find_annotation_file(cfg.bids_root, meta["subject"])
    if tsv is None:
        logger.warning(f"No interpretation file for {meta['subject']}; all its windows are negatives.")
        return {}, []
    annotations = read_interpretation(tsv)
    present = {ch: sorted(onsets) for ch, onsets in annotations.items() if ch in meta["ch_names"]}
    missing = sorted(ch for ch in annotations if ch not in meta["ch_names"])
    return present, missing


def channel_mask_digest(cfg: TrainConfig) -> str | None:
    """Returns the SHA-256 of the channel mask file of the configuration; None without a mask.

    Args:
        cfg: Benchmark configuration.

    Returns:
        The hexadecimal digest, or None.
    """
    if cfg.channel_mask is None:
        return None
    return hashlib.sha256(resolve_repo_path(cfg.channel_mask).read_bytes()).hexdigest()


def window_settings(cfg: TrainConfig) -> dict[str, Any]:
    """Returns the settings that determine the window set, recorded in its manifest and compared on reuse.

    Args:
        cfg: Benchmark configuration.

    Returns:
        window_s, jitter_s, neg_pos_ratio, safe_margin_s and negative_exclusion.
    """
    return {
        "window_s": cfg.window_s,
        "jitter_s": cfg.jitter_s,
        "neg_pos_ratio": cfg.neg_pos_ratio,
        "safe_margin_s": cfg.safe_margin_s,
        "negative_exclusion": cfg.negative_exclusion,
    }


def build_windows(cfg: TrainConfig, band: Band, tf_mode: str, metas: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds the training and evaluation window set of a (band, tf_mode).

    Positive windows are centered on annotated onsets and safe background negatives drawn at
    neg_pos_ratio per recording, spread evenly over all its channels. Windows span
    window_s + 2 * jitter_s. Scalograms are read from cache_dir; windows.npz and
    windows_manifest.json are written to windows_dir. An existing window set is reused when its
    manifest matches the configuration.

    With windows.channel_mask, a recording listed in the mask (by recording_key) draws its positives
    and negatives on its mask channels only (negatives spread evenly over them); the windows of
    unlisted recordings are those of the unmasked run. The manifest records the mask and its
    SHA-256.

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.
        metas: Metadata of the cached recordings.

    Returns:
        The window manifest (settings, per-recording counts, window shape).

    Raises:
        ValueError: If an existing window set was built with another channel mask (a manifest
            without the digest counts as no mask) or other window settings, or the window shapes
            differ across recordings.
        RuntimeError: If no window could be extracted.
    """
    cache_dir = cfg.cache_dir(band, tf_mode)
    windows_dir = cfg.windows_dir(band, tf_mode)
    out_path = windows_dir / "windows.npz"
    manifest_path = windows_dir / "windows_manifest.json"
    digest = channel_mask_digest(cfg)
    settings = window_settings(cfg)
    if out_path.exists() and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if existing.get("channel_mask_sha256") != digest:
            raise ValueError(f"{out_path} was built with channel mask {existing.get('channel_mask')!r}, not the configured "
                             f"{cfg.channel_mask!s}; use a new work_dir for every mask.")
        # Manifests written before a setting was recorded lack its key and are not compared on it.
        differing = {k: (existing[k], v) for k, v in settings.items() if k in existing and existing[k] != v}
        if differing:
            raise ValueError(f"{out_path} was built with other window settings {differing} (stored, configured); "
                             f"use a new work_dir for every window setting.")
        return existing

    mask = load_channel_mask(cfg.channel_mask) if cfg.channel_mask is not None else {}
    ext_len_s = cfg.window_s + 2.0 * cfg.jitter_s
    xs, labels, recordings, subjects, channel_idx, centers = [], [], [], [], [], []
    manifest: dict[str, Any] = {
        **settings,
        "channel_mask": cfg.channel_mask.as_posix() if cfg.channel_mask is not None else None,
        "channel_mask_sha256": digest, "recordings": {},
    }

    for rec_idx, meta in enumerate(sorted(metas, key=lambda m: m["recording"])):
        rng = np.random.default_rng([cfg.seed, rec_idx])
        rec_dir = cache_dir / meta["recording"]
        spec = np.load(rec_dir / "spec.npy", mmap_mode="r")
        fs = meta["fs"]
        annotations, missing = load_annotations(cfg, meta)
        all_onsets = sorted(t for onsets in annotations.values() for t in onsets)
        allowed = mask.get(recording_key(meta["recording"]))
        channels = [(ch, name) for ch, name in enumerate(meta["ch_names"]) if allowed is None or name in allowed]

        n_pos = 0
        for ch_name, onsets in annotations.items():
            if allowed is not None and ch_name not in allowed:
                continue
            ch = meta["ch_names"].index(ch_name)
            for win, tstart, tend in extract_centered_windows(np.asarray(spec[ch]), onsets, fs, ext_len_s, rng=rng):
                xs.append(np.array(win))
                labels.append(1)
                recordings.append(meta["recording"])
                subjects.append(meta["subject"])
                channel_idx.append(ch)
                centers.append((tstart + tend) / 2.0)
                n_pos += 1

        n_neg_target = int(round(n_pos * cfg.neg_pos_ratio))
        n_channels = len(channels)
        per_channel = int(np.ceil(n_neg_target / n_channels)) if n_channels else 0
        n_neg = 0
        for ch, ch_name in channels:
            remaining = n_neg_target - n_neg
            if remaining <= 0:
                break
            exclusion = all_onsets if cfg.negative_exclusion == "recording" else annotations.get(ch_name, [])
            negatives = get_safe_negative_slices(
                np.asarray(spec[ch]), exclusion, fs, ext_len_s, cfg.safe_margin_s, min(per_channel, remaining), rng=rng
            )
            for win, tstart, tend in negatives:
                xs.append(np.array(win))
                labels.append(0)
                recordings.append(meta["recording"])
                subjects.append(meta["subject"])
                channel_idx.append(ch)
                centers.append((tstart + tend) / 2.0)
                n_neg += 1

        manifest["recordings"][meta["recording"]] = {
            "subject": meta["subject"],
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_annotated_channels": len(annotations),
            "n_negative_channels": n_channels,
            "annotated_channels_missing": missing,
        }
        if missing:
            logger.warning(f"{meta['recording']}: annotated channels not in recording: {missing}")
        logger.info(f"Windows {meta['recording']}: {n_pos} positive, {n_neg} negative")

    if not xs:
        raise RuntimeError(f"No windows extracted for {band.id}/{tf_mode}.")
    lengths = {x.shape for x in xs}
    if len(lengths) != 1:
        raise ValueError(f"Window shapes differ across recordings: {sorted(lengths)}")

    windows_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        x=np.stack(xs),
        label=np.asarray(labels, dtype=np.int8),
        recording=np.asarray(recordings),
        subject=np.asarray(subjects),
        channel_idx=np.asarray(channel_idx, dtype=np.int32),
        center_s=np.asarray(centers, dtype=np.float64),
    )
    manifest["n_positive"] = int(sum(labels))
    manifest["n_negative"] = int(len(labels) - sum(labels))
    manifest["window_shape"] = list(next(iter(lengths)))
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def check_frequency_grid(metas: list[dict[str, Any]], tolerance_hz: float = 0.1) -> None:
    """Checks that all recordings share the same frequency rows, so windows can be stacked.

    Args:
        metas: Metadata of the cached recordings.
        tolerance_hz: Largest deviation of a row before a warning is logged.

    Raises:
        ValueError: If the number of frequency rows differs.
    """
    reference = np.asarray(metas[0]["freqs"])
    for meta in metas[1:]:
        freqs = np.asarray(meta["freqs"])
        if freqs.shape != reference.shape:
            raise ValueError(f"{meta['recording']} has {len(freqs)} frequency rows, expected {len(reference)}.")
        deviation = float(np.max(np.abs(freqs - reference)))
        if deviation > tolerance_hz:
            logger.warning(f"{meta['recording']}: frequency rows deviate by up to {deviation:.3f} Hz from the reference.")


def run_cache(cfg: TrainConfig) -> None:
    """Runs the cache stage: caches every recording and builds the window set of each (band, tf_mode).

    Args:
        cfg: Benchmark configuration.

    Raises:
        ValueError: If a test subject has no recording.
    """
    recordings = list_recordings(cfg)
    subjects = {subject_of(p) for p in recordings}
    unknown = sorted(set(cfg.test_subjects) - subjects)
    if unknown:
        raise ValueError(f"Test subjects without recordings: {unknown}")

    for band in cfg.bands:
        for tf_mode in cfg.tf_modes:
            cache_dir = cfg.cache_dir(band, tf_mode)
            logger.info(f"Cache stage {band.id}/{tf_mode}: {len(recordings)} recordings -> {cache_dir}")
            metas = [cache_recording(cfg, band, tf_mode, p, cache_dir / recording_prefix(p)) for p in recordings]
            check_frequency_grid(metas)
            manifest = build_windows(cfg, band, tf_mode, metas)
            logger.info(f"Window set {band.id}/{tf_mode}: {manifest['n_positive']} positive, "
                        f"{manifest['n_negative']} negative, shape {manifest['window_shape']}")


def load_metas(cfg: TrainConfig, band: Band, tf_mode: str) -> dict[str, dict[str, Any]]:
    """Loads the metadata of all cached recordings of a (band, tf_mode).

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.

    Returns:
        Metadata keyed by recording.

    Raises:
        FileNotFoundError: If the cache is empty.
    """
    cache_dir = cfg.cache_dir(band, tf_mode)
    metas = {}
    for meta_path in sorted(cache_dir.glob("*/meta.json")):
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        metas[meta["recording"]] = meta
    if not metas:
        raise FileNotFoundError(f"No cache under {cache_dir}. Run the cache stage first.")
    return metas


def load_affine(cfg: TrainConfig, band: Band, tf_mode: str, recording: str) -> dict[str, list[list[float]]]:
    """Loads the per-channel normalization parameters (affine.json) of one cached recording.

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.
        recording: Recording prefix.

    Returns:
        Mapping from normalization mode to one (a, b) pair per channel.
    """
    with open(cfg.cache_dir(band, tf_mode) / recording / "affine.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
