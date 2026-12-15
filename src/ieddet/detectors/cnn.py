"""ResNet18 detector on time-frequency scalograms (CNNResNetDetector).

The signal is notch-filtered and resampled to RESAMPLE_FACTOR * fmax (2.5 * fmax), every channel is
turned into a scalogram (continuous wavelet transform by ssqueezepy, or superlets), normalized by
norm_mode (src/ieddet/utils/scalogram_norm.py), and scored by a ResNet18 with one input channel and
one logit over sliding windows of window_s. The detector does inference only: the networks are
trained by ieddet.training.cnn (ieddet-train cnn), whose model.pth files checkpoint_dir loads.
Module-level helpers are shared with the trainer, so training and inference cut the same windows: the model
builder (build_resnet18_scalogram), the window step (window_step_samples) and the batched
sliding-window inference (window_probabilities).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from torchvision.models import resnet18
import mne

from ssqueezepy import cwt
from ssqueezepy.experimental import scale_to_freq

from ieddet.detectors.base import BaseIEDDetector
from ieddet.utils.blocks import BlockSpec, window_grid_samples
from ieddet.utils.cnn_unit import RESAMPLE_FACTOR
from ieddet.utils.superlet import superlets
from ieddet.utils.prep import apply_dynamic_notch
from ieddet.utils.scores import ChannelScores, RecordingScores
from ieddet.utils.scalogram_norm import (
    apply_affine,
    channel_affine,
    channel_sample,
    is_power_output,
    subject_affine,
    transform_spec,
    validate_norm_mode,
)


def window_step_samples(window_samples: int, overlap: float) -> int:
    """Returns the step in samples between consecutive sliding windows.

    Used by every CNN inference path, so the window grids of the detector and of cnn_bench agree.

    Args:
        window_samples: Window length in samples.
        overlap: Overlap fraction of consecutive windows.

    Returns:
        max(1, int(window_samples * (1 - overlap))).
    """
    return max(1, int(window_samples * (1.0 - overlap)))


@torch.no_grad()
def window_probabilities(
    models: list[nn.Module],
    spec_norm: np.ndarray,
    fs: float,
    window_s: float,
    overlap: float,
    batch_size: int,
    device: torch.device,
    first: int = 0,
    last: int | None = None,
    index_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the mean probability of the models over the sliding windows of one scalogram.

    Windows of int(window_s * fs) columns start every window_step_samples columns from the first
    column. Windows first..last-1 are cut as unfold views of the scalogram (no copy of every
    window) and scored in batches of batch_size. Shared by CNNResNetDetector and the predict stage
    of the trainer (ieddet.training.cnn.infer). Runs without gradient tracking.

    Args:
        models: Networks returning one logit per window; their sigmoid outputs are averaged.
        spec_norm: Normalized scalogram of one channel, shape (n_freqs, n_samples).
        fs: Sampling rate of the scalogram columns in Hz.
        window_s: Window length in seconds.
        overlap: Overlap fraction of consecutive windows.
        batch_size: Windows per forward pass.
        device: Device of the models.
        first: First window index to score.
        last: End (exclusive) of the window indices to score; None scores up to the last window.
        index_offset: Index of window 0 in the window grid of the recording; centers are
            (index + index_offset) * step / fs + window_s / 2.

    Returns:
        Window centers in seconds (float64) and probabilities (float32); both empty when no window
        is in range.
    """
    win = int(window_s * fs)
    step = window_step_samples(win, overlap)
    n_windows = (spec_norm.shape[1] - win) // step + 1 if spec_norm.shape[1] >= win else 0
    first = max(0, first)
    last = n_windows if last is None else min(last, n_windows)
    if last <= first:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    x = torch.as_tensor(
        np.ascontiguousarray(spec_norm[:, first * step:(last - 1) * step + win]), dtype=torch.float32, device=device
    )
    views = x.unfold(1, win, step)
    n_scored = views.shape[1]
    probs = torch.zeros(n_scored, device=device)
    for start in range(0, n_scored, batch_size):
        batch = views[:, start:start + batch_size, :].permute(1, 0, 2).unsqueeze(1).contiguous()
        for model in models:
            probs[start:start + batch.shape[0]] += torch.sigmoid(model(batch).view(-1))
    probs /= len(models)
    centers = (np.arange(first, last) + index_offset) * step / fs + window_s / 2.0
    return centers, probs.cpu().numpy()


def build_resnet18_scalogram() -> nn.Module:
    """Builds a ResNet18 with a one-channel input convolution and a single unactivated output logit.

    Returns:
        The randomly initialized network (no pretrained weights).
    """
    model = resnet18(weights=None)
    original_conv = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=original_conv.out_channels,
        kernel_size=original_conv.kernel_size,
        stride=original_conv.stride,
        padding=original_conv.padding,
        bias=False
    )
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


class CNNResNetDetector(BaseIEDDetector):
    """Supervised IED detector using ResNet18 on time-frequency scalograms.

    Weights load at construction from checkpoint_dir: a .pth file, or a directory holding model.pth
    (the fold and final layout of the trainer, ieddet.training.cnn); the loaded file is recorded as
    weights_path. The detector does inference only (train raises): the trainer trains it, and
    the training settings epochs, learning_rate and loss_fn stay constructor parameters so that the
    packages and params.json of earlier runs load unchanged. Checkpoints only work with the
    norm_mode they were trained with.

    Attributes:
        fmin: Lowest scalogram frequency in Hz.
        fmax: Highest scalogram frequency in Hz; the signal is resampled to RESAMPLE_FACTOR * fmax.
        overlap: Overlap fraction of consecutive sliding windows.
        batch_size: Windows per forward pass of the inference.
        epochs: Training epochs of the model, recorded only (the detector does not train).
        learning_rate: Initial learning rate of the training, recorded only.
        loss_fn: Loss of the training (ieddet.detectors.cnn_losses.build_loss), recorded only; the
            external Nejedly trainer reads it from its template package.
        tf_mode: Time-frequency technique, 'cwt' or 'superlets'.
        n_bins: Number of superlet frequencies.
        cwt_nv: Voices per octave of the CWT.
        superlet_c1: Cycles of the shortest superlet wavelet.
        superlet_ord: Superlet order at the lowest and highest frequency.
        norm_mode: Scalogram normalization mode (src/ieddet/utils/scalogram_norm.py).
        torch_device: Resolved torch device.
        model: The network.
        weights_path: File of the loaded weights, or None without deployable weights.
    """

    EVENT_DURATION_S: float = 0.1

    # Memory model (bytes, see BaseIEDDetector.estimate_memory_bytes), 1.5 times the peaks measured on
    # 2026-10-14 (1 kHz input; tests/unit/test_blocks.py, MEASURED_PEAKS): about 12 B per channel and input sample,
    # and about 86 MB plus 9.6 KB per sample at 250 Hz for the time-frequency transform and windows of
    # the channel being classified (195 MB for 2 channels x 60 s, 450 MB for 2 channels x 180 s)
    SUPPORTS_BLOCKS: bool = True
    MEMORY_BYTES_PER_INPUT_SAMPLE: float = 24.0
    MEMORY_BYTES_PER_SCORED_SAMPLE: float = 16.0
    MEMORY_BYTES_CHANNEL_TRANSIENT: float = 14_400.0
    MEMORY_BYTES_FIXED: float = 128 * 1024 ** 2
    # Worker process after importing the detector and its network: 566 MB measured
    MEMORY_BYTES_WORKER_PROCESS: float = 704 * 1024 ** 2

    def __init__(
        self,
        model_name: str,
        prob_threshold: float = 0.8,
        window_s: float = 0.5,
        apply_notch: bool = True,
        checkpoint_dir: Path | None = None,
        device: str = "auto",
        fmin: float = 1.0,
        fmax: float = 100.0,
        overlap: float = 0.8,
        batch_size: int = 32,
        tf_mode: str = "cwt",
        n_bins: int = 50,
        cwt_nv: int = 32,
        superlet_c1: int = 3,
        superlet_ord: tuple = (1, 10),
        norm_mode: str = "legacy",
        **kwargs
    ):
        """Initializes the detector, builds the network and loads existing weights.

        Args:
            model_name: Name of the model, used for the output folders and the weight file name.
            prob_threshold: Probability threshold of the thresholded outputs.
            window_s: Sliding-window length in seconds.
            apply_notch: Whether the line frequency and its harmonics are notch filtered.
            checkpoint_dir: Weight file or folder of weights (see the class docstring); None for an
                untrained detector (its scoring raises).
            device: 'auto' (CUDA when available), 'cpu', 'cuda' or another torch device name.
            fmin: Lowest scalogram frequency in Hz.
            fmax: Highest scalogram frequency in Hz.
            overlap: Overlap fraction of consecutive sliding windows.
            batch_size: Windows per forward pass of the inference.
            tf_mode: Time-frequency technique, 'cwt' or 'superlets'.
            n_bins: Number of superlet frequencies.
            cwt_nv: Voices per octave of the CWT (32 gives 206 rows over 1-100 Hz).
            superlet_c1: Cycles of the shortest superlet wavelet.
            superlet_ord: Superlet order at the lowest and highest frequency.
            norm_mode: Scalogram normalization mode.
            **kwargs: Shared parameters of BaseIEDDetector.

        Raises:
            ValueError: If norm_mode is unknown.
        """
        super().__init__(
            model_name=model_name,
            prob_threshold=prob_threshold,
            window_s=window_s,
            apply_notch=apply_notch,
            checkpoint_dir=checkpoint_dir,
            device=device,
            **kwargs
        )
        # CNN-specific parameters
        self.fmin = fmin
        self.fmax = fmax
        self.overlap = overlap
        self.batch_size = batch_size
        self.tf_mode = tf_mode
        self.n_bins = n_bins
        self.cwt_nv = cwt_nv
        self.superlet_c1 = superlet_c1
        self.superlet_ord = superlet_ord
        self.norm_mode = validate_norm_mode(norm_mode)
        
        # Compute Device Resolution
        if self.device == "auto":
            self.torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.torch_device = torch.device(self.device)

        self.model = self._build_model().to(self.torch_device)
        self.weights_path: Path | None = None
        self._load_model_if_exists()

    def _build_model(self) -> nn.Module:
        """Builds the ResNet18 adapted to one-channel scalograms (build_resnet18_scalogram).

        Returns:
            The randomly initialized network.
        """
        return build_resnet18_scalogram()

    def _checkpoint_candidates(self) -> list[Path]:
        """Lists the weight files searched in checkpoint_dir.

        Returns:
            checkpoint_dir itself when it is a file, otherwise <checkpoint_dir>/model.pth (the
            layout of the fold and final models of ieddet.training.cnn); empty without
            checkpoint_dir.
        """
        if self.checkpoint_dir is None:
            return []
        if self.checkpoint_dir.is_file():
            return [self.checkpoint_dir]
        return [self.checkpoint_dir / "model.pth"]

    def _load_model_if_exists(self) -> None:
        """Loads the first existing weight file of _checkpoint_candidates, if any."""
        for path in self._checkpoint_candidates():
            if path.is_file():
                self._load_weights(path)
                return

    def _load_weights(self, path: Path) -> None:
        """Loads a state dict into the model and records its path as weights_path.

        Args:
            path: Weight file (.pth state dict).

        Raises:
            RuntimeError: If the state dict does not match the architecture.
        """
        state_dict = torch.load(path, map_location=self.torch_device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.weights_path = Path(path)

    def preprocess(self, raw: mne.io.BaseRaw, file_path: str | Path | None = None) -> Any:
        """Applies BIDS-aware notch filtering and downsampling to RESAMPLE_FACTOR * fmax.

        The signal is never upsampled; a sampling rate below 2 * fmax only prints a warning.

        Args:
            raw: Loaded recording; filtered and resampled in place.
            file_path: Source file, used to read the line frequency from the BIDS sidecar.

        Returns:
            The preprocessed recording.
        """
        if self.apply_notch:
            raw = apply_dynamic_notch(raw, file_path=file_path)

        optimal_fs = float(self.fmax * RESAMPLE_FACTOR)
        current_fs = raw.info['sfreq']
        
        if current_fs > optimal_fs:
            print(f"-> Downsampling from {current_fs}Hz to optimized {optimal_fs}Hz (fmax: {self.fmax}Hz)")
            raw.resample(optimal_fs)
        elif current_fs < (self.fmax * 2.0):
            print(f"Warning: Original sampling rate ({current_fs}Hz) is below Nyquist for fmax={self.fmax}Hz.")
            
        return raw

    def train(self, dataset_dir: str | Path, **kwargs) -> None:
        """Refuses in-process training: the CNN is trained by ieddet-train cnn (ieddet.training.cnn).

        The trainer (subject-wise folds or leave-one-subject-out folds with inner
        validation subjects, early stopping on the validation PR-AUC, and the final deployment
        model) writes the model.pth files that checkpoint_dir loads, with the window placement and
        normalization of this detector (docs/TRAINING.md).

        Args:
            dataset_dir: Training dataset (unused).
            **kwargs: Training options (unused).

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "CNNResNetDetector does not train in-process: train it with ieddet-train cnn "
            "(ieddet.training.cnn: ieddet-train cnn --config <yaml> --stage all, then --stage final; docs/TRAINING.md) "
            "and load its model.pth through checkpoint_dir."
        )

    def _window_range(self, n_samples: int, fs: float, block: BlockSpec | None) -> tuple[int, int, int]:
        """Returns the local window range of a scalogram and the global index of its window 0.

        Args:
            n_samples: Number of scalogram columns.
            fs: Sampling rate of the columns in Hz.
            block: Position of the block in its recording, or None.

        Returns:
            (first, last, index_offset): every window without a block, otherwise the windows whose
            center lies in the core of the block (the block start is a multiple of the window step, see
            block_grid_samples).
        """
        win = int(self.window_s * fs)
        step = window_step_samples(win, self.overlap)
        n_windows = (n_samples - win) // step + 1 if n_samples >= win else 0
        if block is None:
            return 0, n_windows, 0
        index_offset = block.offset_samples(fs) // step
        centers = (np.arange(n_windows) + index_offset) * step / fs + self.window_s / 2.0
        owned = np.flatnonzero(block.owns(centers))
        if owned.size == 0:
            return 0, 0, index_offset
        return int(owned[0]), int(owned[-1]) + 1, index_offset

    def _window_probabilities(
        self, preprocessed_data: mne.io.BaseRaw, block: BlockSpec | None = None
    ) -> Iterator[tuple[str, pd.DataFrame, np.ndarray, float]]:
        """Extracts the scalogram of every channel and scores its sliding windows.

        With a block, the normalization parameters come from the core columns of the block (the
        normalization context) and only the windows centered in the core are scored; their centers are
        seconds from recording start. With norm_mode 'subject_zscore', the statistics are fitted on all
        channels first (_fit_subject_stats).

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Yields:
            Per channel, the channel name, a DataFrame of window centers (center_sec) and probabilities
            (prob), the signal used for peak alignment, and the sampling frequency. Channels are skipped
            when no window is in range.

        Raises:
            RuntimeError: If the detector has no trained weights (the message lists the searched
                files).
        """
        if self.weights_path is None:
            searched = [p.as_posix() for p in self._checkpoint_candidates()] or ["none (checkpoint_dir is not set)"]
            raise RuntimeError(
                f"Model '{self.model_name}' has no trained weights. Searched: {', '.join(searched)}. "
                "Set checkpoint_dir to a .pth file or to a folder holding model.pth (ieddet-train cnn "
                "writes one per fold and one for the final model), or classify with a pretrained package."
            )
        self.model.eval()
        fs = preprocessed_data.info['sfreq']
        total_chans = len(preprocessed_data.ch_names)
        signal_data = preprocessed_data.get_data()
        is_power = is_power_output(self.tf_mode)
        core = slice(None) if block is None else slice(*(max(0, c) for c in block.core_samples(fs)))
        subject_stats = self._fit_subject_stats(signal_data, fs, core) if self.norm_mode == "subject_zscore" else None
        first, last, index_offset = self._window_range(signal_data.shape[1], fs, block)

        for i, ch_name in enumerate(preprocessed_data.ch_names, 1):
            print(f"Classifying channel {i} out of {total_chans} ({ch_name})..." + " " * 10, end='\r', flush=True)
            if last <= first:
                continue
            signal = signal_data[i-1]
            spec, _ = self._extract_tf(signal, fs)
            transformed = transform_spec(spec, self.norm_mode, is_power)
            a, b = subject_stats if subject_stats is not None else channel_affine(transformed[:, core], self.norm_mode)
            norm_spec = apply_affine(transformed, a, b)
            center_times, probabilities = window_probabilities(
                [self.model], norm_spec, fs, self.window_s, self.overlap, self.batch_size, self.torch_device,
                first=first, last=last, index_offset=index_offset,
            )
            yield ch_name, pd.DataFrame({'center_sec': center_times, 'prob': probabilities}), signal, fs
        print()

    def predict_scores(self, preprocessed_data: mne.io.BaseRaw, block: BlockSpec | None = None) -> RecordingScores:
        """Computes the sliding-window probabilities of every channel.

        Each channel carries the signal used for peak alignment; events are extracted by the base class
        with peak-aligned non-maximum suppression. Channels without windows get empty scores. With a
        block, see _window_probabilities.

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Returns:
            Window scores of every channel and the duration of the preprocessed signal.

        Raises:
            RuntimeError: If the detector has no trained weights.
        """
        fs = preprocessed_data.info['sfreq']
        offset = block.offset_samples(fs) if block is not None else 0
        channels = {
            ch: ChannelScores(kind="window", times=np.empty(0), scores=np.empty(0), window_s=self.window_s)
            for ch in preprocessed_data.ch_names
        }
        for ch_name, df_chan, signal, ch_fs in self._window_probabilities(preprocessed_data, block):
            channels[ch_name] = ChannelScores(
                kind="window", times=df_chan["center_sec"].to_numpy(dtype=float), scores=df_chan["prob"].to_numpy(dtype=float),
                window_s=self.window_s, signal=signal, fs=ch_fs, signal_offset=offset
            )
        return RecordingScores(channels=channels, duration_s=preprocessed_data.n_times / fs)

    def scoring_fs(self, sfreq: float) -> float:
        """Returns the sampling rate after preprocess.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            RESAMPLE_FACTOR * fmax for faster recordings, otherwise sfreq unchanged.
        """
        optimal_fs = float(self.fmax * RESAMPLE_FACTOR)
        return optimal_fs if sfreq > optimal_fs else float(sfreq)

    def block_grid_samples(self, sfreq: float) -> int:
        """Returns the block-start grid that keeps the window grid of a whole run.

        Block starts lie on multiples of the resampling factor times the window step.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            Grid spacing in input samples.
        """
        fs = self.scoring_fs(sfreq)
        return window_grid_samples(sfreq, fs, window_step_samples(int(self.window_s * fs), self.overlap))

    def channel_pooling(self) -> str | None:
        """Explains whether channels depend on each other.

        Returns:
            None (channels scored independently) unless norm_mode is 'subject_zscore', whose
            statistics pool all channels; the reason is returned then.
        """
        if self.norm_mode == "subject_zscore":
            return "norm_mode 'subject_zscore' pools its normalization statistics over all channels"
        return None

    def uses_cuda(self) -> bool:
        """Tells whether the model runs on a CUDA device.

        Returns:
            True when torch_device is a CUDA device (parallel units are then refused).
        """
        return self.torch_device.type == "cuda"

    def _extract_tf(self, signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
        """Computes the time-frequency representation of one channel.

        'superlets' gives the superlet power at n_bins frequencies spread linearly over [fmin, fmax];
        'cwt' gives the amplitude of the generalized Morse wavelet transform (nv = cwt_nv voices per
        octave, log-piecewise scales) cropped to [fmin, fmax], with rows in increasing frequency.

        Args:
            signal: One channel of the preprocessed signal.
            fs: Sampling frequency in Hz.

        Returns:
            The scalogram (n_freqs, n_samples) and its frequencies in Hz.
        """
        if self.tf_mode.lower() in ['superlets', 'super']:
            foi = np.linspace(self.fmin, self.fmax, self.n_bins)
            spec = superlets(signal, fs=fs, foi=foi, c1=self.superlet_c1, ord=self.superlet_ord)
            freqs_cropped = foi
            spec_cropped = spec
        else:
            Wx, scales_out = cwt(signal, fs=fs, wavelet='gmw', scales='log-piecewise', nv=self.cwt_nv)
            spec = np.abs(Wx)
            freqs_all = scale_to_freq(scales_out, 'gmw', len(signal), fs=fs)
            
            mask = (freqs_all >= self.fmin) & (freqs_all <= self.fmax)
            spec_cropped = spec[mask, :]
            freqs_cropped = freqs_all[mask]
            
            if len(freqs_cropped) > 1 and freqs_cropped[0] > freqs_cropped[-1]:
                spec_cropped = spec_cropped[::-1, :]
                freqs_cropped = freqs_cropped[::-1]
                
        return spec_cropped, freqs_cropped

    def _fit_subject_stats(self, signal_data: np.ndarray, fs: float, core: slice = slice(None)) -> tuple[float, float]:
        """Fits the subject_zscore statistics on all channels of the recording.

        Statistics are computed over the columns of core (the normalization context of a block; the
        whole recording by default). The TF of each channel is computed here and again during
        classification, which keeps memory bounded to one channel at a time.

        Args:
            signal_data: Signals of every channel, shape (n_channels, n_samples).
            fs: Sampling frequency in Hz.
            core: Column slice of the normalization context.

        Returns:
            The pair (median, IQR) of the pooled channel samples.
        """
        is_power = is_power_output(self.tf_mode)
        samples = []
        for signal in signal_data:
            spec, _ = self._extract_tf(signal, fs)
            samples.append(channel_sample(transform_spec(spec[:, core], self.norm_mode, is_power)))
        return subject_affine(samples)
