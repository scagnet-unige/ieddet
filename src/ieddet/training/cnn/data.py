"""In-memory window set of the CNN benchmark.

Loads cached windows, applies a normalization mode with the per-channel affine parameters
fitted on the full recordings, and crops batches to window_s (random offset for training,
centered for evaluation).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ieddet.training.cnn.cache import load_affine, load_si
from ieddet.training.cnn.config import Band, TrainConfig
from ieddet.utils.scalogram_norm import apply_affine, transform_spec


@dataclass
class WindowSet:
    """Cached windows of one (band, tf_mode), with values stored as in the scalogram cache.

    Attributes:
        x: Windows (n_windows, n_freqs, n_samples), stored scaled (float16 uV or float32 uV^2).
        label: Labels as float32 (1 positive, 0 negative).
        recording: Recording prefix of every window.
        subject: Subject of every window.
        channel_idx: Channel index of every window within its recording.
        center_s: Window center in seconds.
    """
    x: np.ndarray
    label: np.ndarray
    recording: np.ndarray
    subject: np.ndarray
    channel_idx: np.ndarray
    center_s: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "WindowSet":
        """Reads a window set from its NPZ file.

        Args:
            path: windows.npz of the cache stage.

        Returns:
            The window set (labels as float32, names as strings).
        """
        with np.load(path, allow_pickle=False) as data:
            return cls(
                x=data["x"],
                label=data["label"].astype(np.float32),
                recording=data["recording"].astype(str),
                subject=data["subject"].astype(str),
                channel_idx=data["channel_idx"],
                center_s=data["center_s"],
            )

    def indices_for_subjects(self, subjects: list[str]) -> np.ndarray:
        """Returns the positions of the windows that belong to the given subjects.

        Args:
            subjects: Subject labels.

        Returns:
            Sorted window positions.
        """
        return np.flatnonzero(np.isin(self.subject, list(subjects)))


def normalize_windows(
    cfg: TrainConfig,
    band: Band,
    tf_mode: str,
    windows: WindowSet,
    norm_mode: str,
    is_power: bool
) -> np.ndarray:
    """Normalizes every window with the affine parameters of its recording and channel.

    Args:
        cfg: Benchmark configuration.
        band: Frequency band.
        tf_mode: TF variant name.
        windows: Window set.
        norm_mode: Normalization mode.
        is_power: Whether the stored values are power.

    Returns:
        Float32 normalized windows of shape (N, F, W_ext).
    """
    out = np.empty(windows.x.shape, dtype=np.float32)
    for recording in np.unique(windows.recording):
        idx = np.flatnonzero(windows.recording == recording)
        params = np.asarray(load_affine(cfg, band, tf_mode, recording)[norm_mode], dtype=np.float64)
        a = params[windows.channel_idx[idx], 0][:, None, None]
        b = params[windows.channel_idx[idx], 1][:, None, None]
        transformed = transform_spec(load_si(windows.x[idx], is_power), norm_mode, is_power)
        out[idx] = apply_affine(transformed, a, b).astype(np.float32)
    return out


def window_samples(cfg: TrainConfig, fs: float) -> int:
    """Returns the window length in samples, computed as in CNNResNetDetector.

    Args:
        cfg: Benchmark configuration.
        fs: Sampling rate of the scalogram columns in Hz.

    Returns:
        int(window_s * fs).
    """
    return int(cfg.window_s * fs)


def crop_batch(
    x: torch.Tensor,
    crop_len: int,
    random_offset: bool,
    generator: torch.Generator | None = None
) -> torch.Tensor:
    """Crops extended windows to the model input length.

    Random offsets implement a time-shift augmentation of up to jitter_s; otherwise the central
    segment is used.

    Args:
        x: Windows (B, F, W_ext).
        crop_len: Model input length in samples.
        random_offset: Whether every window is cropped at a random offset.
        generator: Generator of the offsets (on CPU), or None.

    Returns:
        Cropped windows (B, 1, F, crop_len).

    Raises:
        ValueError: If the stored windows are shorter than the crop.
    """
    batch, n_freq, ext_len = x.shape
    max_offset = ext_len - crop_len
    if max_offset < 0:
        raise ValueError(f"Stored windows ({ext_len} samples) are shorter than the crop ({crop_len}).")
    if random_offset and max_offset > 0:
        offsets = torch.randint(0, max_offset + 1, (batch,), generator=generator, device="cpu").to(x.device)
        time_idx = offsets[:, None] + torch.arange(crop_len, device=x.device)[None, :]
        cropped = torch.gather(x, 2, time_idx[:, None, :].expand(batch, n_freq, crop_len))
    else:
        start = max_offset // 2
        cropped = x[:, :, start:start + crop_len]
    return cropped.unsqueeze(1)
