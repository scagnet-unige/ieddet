"""LightGBM detector after Falach et al. 2024 (LGBMDetector).

Time-domain and statistical features (feature lists of src/features.yaml) of sliding windows on
the band-passed, resampled and z-scored channel, classified by a LightGBM booster. The default
preprocessing is that of Falach et al.: resampling to 1 kHz and band-pass 0.1-500 Hz, the upper
edge capped at 0.9 times the Nyquist frequency (450 Hz at 1 kHz). A model works only at the rate
it was trained at: slower recordings are refused (SourceRateError), and a booster must use
exactly the features computed for the recording. Training windows are built by
src/ieddet/utils/lgbm_features.py: positives centred on the annotated peaks, negatives drawn on
the annotated channels or on every channel (negative_channels), optionally restricted by a
channel mask; sampling and the classifier are seeded by random_state.
"""
import yaml
import numpy as np
import pandas as pd
import lightgbm as lgb
import mne
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ieddet.detectors.base import BaseIEDDetector
from ieddet.utils.prep import SourceRateError, apply_dynamic_notch, check_source_rate, preprocess_raw
from ieddet.utils.channel_mask import load_channel_mask
from ieddet.utils.lgbm_features import (
    NEGATIVE_CHANNELS, NegativeChannels, build_lgbm_subject_dataset, compute_channel_features, compute_features_for_epochs
)
from ieddet.utils.paths import DEFAULT_FEATURES_YAML, resolve_features_yaml
from ieddet.utils.blocks import BlockSpec, window_grid_samples
from ieddet.utils.scores import ChannelScores, RecordingScores


@dataclass(frozen=True)
class WindowFeatures:
    """Features of the sliding windows of a preprocessed recording, before classification.

    Attributes:
        channels: Channel names, in signal order.
        center_sec: Window centers in seconds from recording start, shared by every channel.
        features: One row per channel and window, channel-major (every window of the first channel,
            then of the next); empty when there is no window.
        signals: Unnormalized preprocessed signals (channels x samples), used for peak alignment.
        sfreq: Sampling frequency of the signals in Hz.
        signal_offset: Index of the first sample of signals in the sample grid of the recording.
        duration_s: Duration of the preprocessed signal in seconds.
    """
    channels: list[str]
    center_sec: np.ndarray
    features: pd.DataFrame
    signals: np.ndarray
    sfreq: float
    signal_offset: int
    duration_s: float


class LGBMDetector(BaseIEDDetector):
    """Supervised IED detector using LightGBM on time-domain and statistical features.

    The algorithm, the preprocessing (1 kHz, 0.1-500 Hz) and the feature sets replicate the
    methodology of Falach et al. (2024). A booster named best_<model_name>.txt in checkpoint_dir
    (or checkpoint_dir itself when it is a file) is loaded at construction. The model works at
    target_fs only: a recording sampled below it is refused (scoring_fs, preprocess, train).

    Attributes:
        neg_pos_ratio: Negative training windows per positive window.
        feat_list_key: Key of the feature list in the feature-list YAML.
        features_yaml_path: Feature-list YAML, as given (resolved by resolve_features_yaml).
        band_low: Lower cutoff of the band-pass filter in Hz.
        band_hi: Upper cutoff of the band-pass filter in Hz, capped at 0.9 times the Nyquist
            frequency of the output rate by preprocess_raw.
        notch_hz: Fallback line frequency in Hz when the sidecar gives none.
        overlap: Overlap fraction of consecutive sliding windows.
        jitter_s: Maximum jitter in seconds of the positive training window centers.
        random_state: Seed of the window sampling and of the LightGBM classifier.
        negative_channels: Channels supplying negative training windows: "annotated" (Falach et
            al.) or "all".
        channel_mask: Channel mask TSV restricting the training windows of the listed recordings,
            or None; prediction ignores it.
        model: Loaded or trained LightGBM booster, or None.
        target_features: Feature names of feat_list_key.
    """

    EVENT_DURATION_S: float = 0.05

    # Memory model (bytes, see BaseIEDDetector.estimate_memory_bytes), split into the raw and filtered copies at
    # the input rate and the normalized signal, windows and features at the scoring rate, at least 1.5 times the
    # peaks measured at the default 1 kHz on 2026-10-28 (tests/unit/test_blocks.py, MEASURED_PEAKS): about 193 B
    # per channel and input sample (695 MB for 63 channels x 60 s). The input coefficient is that of the 250 Hz
    # peaks of 2026-10-14; the scored coefficient was raised from 180 to 240 B for the 1 kHz peaks
    SUPPORTS_BLOCKS: bool = True
    MEMORY_BYTES_PER_INPUT_SAMPLE: float = 36.0
    MEMORY_BYTES_PER_SCORED_SAMPLE: float = 240.0
    MEMORY_BYTES_CHANNEL_TRANSIENT: float = 0.0
    MEMORY_BYTES_FIXED: float = 64 * 1024 ** 2
    # Worker process after importing the detector: 465 MB measured when the detector still imported torch (former
    # src/ieddet/utils/dataset.py); kept as an upper bound
    MEMORY_BYTES_WORKER_PROCESS: float = 544 * 1024 ** 2
    def __init__(
        self,
        model_name: str,
        target_fs: float = 1000.0,
        prob_threshold: float = 0.8,
        window_s: float = 0.25,
        apply_notch: bool = True,
        checkpoint_dir: Path | None = None,
        device: str = "auto",
        neg_pos_ratio: float = 1.0,
        feat_list_key: str = "lgbm_features_falach",
        features_yaml_path: str | Path = DEFAULT_FEATURES_YAML,
        band_low: float = 0.1,
        band_hi: float = 500.0,
        notch_hz: float = 50.0,
        overlap: float = 0.8,
        jitter_s: float = 0.0,
        random_state: int = 30,
        negative_channels: NegativeChannels = "annotated",
        channel_mask: str | Path | None = None,
        **kwargs
    ):
        """Initializes the detector and loads an existing booster.

        Args:
            model_name: Name of the model, used for the output folders and the booster file name.
            target_fs: Resampling frequency in Hz, the rate of the model (1 kHz in Falach et al.);
                faster recordings are downsampled to it and slower ones refused.
            prob_threshold: Probability threshold of the thresholded outputs.
            window_s: Sliding-window length in seconds.
            apply_notch: Whether the line frequency and its harmonics are notch filtered.
            checkpoint_dir: Booster file, or folder holding best_<model_name>.txt; None for an
                untrained detector.
            device: Inference device (unused by LightGBM, kept for the shared interface).
            neg_pos_ratio: Negative training windows per positive window.
            feat_list_key: Key of the feature list in the feature-list YAML.
            features_yaml_path: Feature-list YAML path.
            band_low: Lower cutoff of the band-pass filter in Hz (0.1 Hz in Falach et al.).
            band_hi: Upper cutoff of the band-pass filter in Hz (500 Hz in Falach et al.), capped
                at 0.9 times the Nyquist frequency of the output rate (450 Hz at 1 kHz).
            notch_hz: Fallback line frequency in Hz when the sidecar gives none.
            overlap: Overlap fraction of consecutive sliding windows.
            jitter_s: Maximum jitter in seconds of the positive training window centers.
            random_state: Seed of the window sampling and of the LightGBM classifier.
            negative_channels: "annotated" or "all".
            channel_mask: Channel mask TSV, loaded here so that a missing file fails at construction.
            **kwargs: Shared parameters of BaseIEDDetector.

        Raises:
            ValueError: If negative_channels is unknown or the mask lacks a column.
            FileNotFoundError: If channel_mask does not exist.
        """
        super().__init__(
            model_name=model_name,
            prob_threshold=prob_threshold,
            window_s=window_s,
            apply_notch=apply_notch,
            notch_hz=notch_hz,
            checkpoint_dir=checkpoint_dir,
            device=device,
            **kwargs
        )
        self.target_fs = target_fs
        self.neg_pos_ratio = neg_pos_ratio
        self.feat_list_key = feat_list_key
        self.features_yaml_path = features_yaml_path
        self.band_low = band_low
        self.band_hi = band_hi
        self.overlap = overlap
        self.jitter_s = jitter_s
        self.random_state = random_state
        if negative_channels not in NEGATIVE_CHANNELS:
            raise ValueError(f"negative_channels must be one of {NEGATIVE_CHANNELS}, got {negative_channels!r}.")
        # Channels supplying negative training windows: "annotated" (Falach et al.) or "all"
        self.negative_channels = negative_channels
        # Channel mask TSV restricting the training windows of the listed recordings (None: every channel);
        # loaded once here so that a missing file fails at construction. Prediction ignores it
        self.channel_mask = channel_mask
        if channel_mask is not None:
            load_channel_mask(channel_mask)

        self.model = None
        # Private, so that get_params (and params.json) leave it out
        self._train_counts: dict[str, int] | None = None
        self._load_model_if_exists()
        self.target_features = self._load_target_features()

    @property
    def train_counts(self) -> dict[str, int] | None:
        """Positive and negative training windows of the last train call; None before training."""
        return self._train_counts

    def _load_target_features(self) -> list[str]:
        """Reads the feature names of feat_list_key from the feature-list YAML.

        Returns:
            The feature names, empty when the key is absent.
        """
        with open(resolve_features_yaml(self.features_yaml_path), 'r') as file_stream:
            yaml_cfg = yaml.safe_load(file_stream)
        return yaml_cfg.get(self.feat_list_key, [])

    def _load_model_if_exists(self) -> None:
        """Loads a previously trained booster when the checkpoint exists.

        checkpoint_dir may be the booster file itself or a folder holding best_<model_name>.txt; the
        model stays None otherwise.
        """
        if self.checkpoint_dir and self.checkpoint_dir.exists():
            if self.checkpoint_dir.is_file():
                self.model = lgb.Booster(model_file=str(self.checkpoint_dir))
            else:
                model_path = self.checkpoint_dir / f"best_{self.model_name}.txt"
                if model_path.exists():
                    self.model = lgb.Booster(model_file=str(model_path))

    def preprocess(self, raw: mne.io.BaseRaw, file_path: str | Path | None = None) -> mne.io.BaseRaw:
        """Applies band-pass filtering, resampling to target_fs and notch filtering.

        Args:
            raw: Loaded recording (copied by the band-pass step).
            file_path: Source file, used to read the line frequency from the BIDS sidecar.

        Returns:
            The preprocessed recording.

        Raises:
            SourceRateError: If the recording is sampled below target_fs.
        """
        # Refusal of a Source slower than the model
        self.scoring_fs(raw.info['sfreq'])
        raw, _ = preprocess_raw(
            raw, 
            band_low=self.band_low, 
            band_hi=self.band_hi, 
            res_freq=self.target_fs,
            verbose=False
        )
        
        if self.apply_notch:
            raw = apply_dynamic_notch(raw, file_path, default_notch_hz=self.notch_hz)
            
        return raw

    def dataset_kwargs(self, random_state: int | None = None) -> dict[str, Any]:
        """Returns the arguments of build_lgbm_subject_dataset with which train builds every subject.

        Args:
            random_state: Seed of the window sampling; defaults to the random_state of the detector.

        Returns:
            The keyword arguments of build_lgbm_subject_dataset other than subj_id and train_path.
        """
        return {
            "window_s": self.window_s,
            "neg_pos_ratio": self.neg_pos_ratio,
            "safe_margin_s": 2.0,
            "feat_list_key": self.feat_list_key,
            "features_yaml_path": str(self.features_yaml_path),
            "band_low": self.band_low,
            "band_hi": self.band_hi,
            "res_freq": self.target_fs,
            "notch_hz": self.notch_hz,
            "jitter_s": self.jitter_s,
            "random_state": self.random_state if random_state is None else random_state,
            "negative_channels": self.negative_channels,
            "channel_mask": None if self.channel_mask is None else str(self.channel_mask),
        }

    def train(
        self,
        dataset_dir: str | Path,
        bids_n_subj: int = 25,
        random_state: int | None = None,
        subjects: list[str] | None = None,
        dataset_cache: dict[tuple, tuple[pd.DataFrame, np.ndarray]] | None = None,
        **kwargs
    ) -> None:
        """Builds the balanced training dataset and fits the booster.

        Training windows are peak-aligned (optionally jittered by up to jitter_s around the annotated
        peak), with negative windows drawn from the channels selected by negative_channels (restricted
        to the channel_mask channels of the recordings it lists). Window sampling and the classifier
        are seeded, so identical inputs give an identical model. Subjects whose dataset cannot be built
        are skipped with a message, except a subject sampled below target_fs, which stops the training
        (a skipped subject would silently shrink the training set). The booster is saved to
        checkpoint_dir when it is set (as the file itself when it has a suffix, else as
        best_<model_name>.txt inside it).

        Args:
            dataset_dir: Root of the annotated BIDS dataset.
            bids_n_subj: Number of subjects (sub-01..sub-<bids_n_subj>) used when subjects is not
                given.
            random_state: Seed of the window sampling and of the LightGBM classifier; defaults to the
                random_state of the detector.
            subjects: Explicit training subjects ("01" or "sub-01" notation); overrides bids_n_subj.
            dataset_cache: Optional mapping reused across calls (e.g. the folds of a LOSO run). The
                dataset of a subject depends only on the subject and the builder arguments, so it is
                keyed by (dataset root, subject, builder arguments) and reused unchanged; failed
                subjects are not stored.
            **kwargs: Ignored.

        Raises:
            SourceRateError: If a training recording is sampled below target_fs.
            RuntimeError: If no training window could be extracted.
        """
        seed = self.random_state if random_state is None else random_state
        if subjects is not None:
            subject_ids = [s.removeprefix("sub-") for s in subjects]
        else:
            subject_ids = [str(subj_n).zfill(2) for subj_n in range(1, bids_n_subj + 1)]

        print(f"Loading data and extracting features from {dataset_dir}...")
        x_all, y_all = [], []

        builder_kwargs = self.dataset_kwargs(seed)
        for sid in subject_ids:
            cache_key = (str(Path(dataset_dir).resolve()), sid, tuple(sorted(builder_kwargs.items())))
            try:
                if dataset_cache is not None and cache_key in dataset_cache:
                    x, y = dataset_cache[cache_key]
                else:
                    x, y = build_lgbm_subject_dataset(subj_id=sid, train_path=dataset_dir, **builder_kwargs)
                    if dataset_cache is not None:
                        dataset_cache[cache_key] = (x, y)
                if not x.empty:
                    x_all.append(x)
                    y_all.append(y)
            except SourceRateError:
                raise
            except Exception as e:
                print(f"  [!] Skipping sub-{sid}: {e}")
                
        if not x_all:
            raise RuntimeError("No data extracted for training.")
            
        x_concat = pd.concat(x_all, ignore_index=True)
        y_concat = np.concatenate(y_all)
        
        # Feature Isolation
        meta_cols = ['subj_id', 'chan_name', 'epoch_id', 'onset_sec']
        x_feat = x_concat.drop(columns=meta_cols, errors='ignore')
        
        # Classifier Training
        classifier = lgb.LGBMClassifier(
            n_jobs=-1, verbose=-1, random_state=seed, deterministic=True, force_row_wise=True
        )
        classifier.fit(x_feat, y_concat)
        self.model = classifier.booster_
        # Training Set Size of the last fit
        self._train_counts = {"positive": int(y_concat.sum()), "negative": int(len(y_concat) - y_concat.sum())}

        # Weight Export
        if self.checkpoint_dir:
            out_path = self.checkpoint_dir if self.checkpoint_dir.suffix else self.checkpoint_dir / f"best_{self.model_name}.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save_model(str(out_path))
            print(f"LGBM Model trained and saved to {out_path}")

    def window_features(self, preprocessed_data: mne.io.BaseRaw, block: BlockSpec | None = None) -> WindowFeatures:
        """Computes the features of overlapping sliding windows of every channel.

        The features do not depend on the booster, so one computation serves every booster trained
        with the same parameters (scores_from_features). Without a block, every channel is z-scored
        over the whole recording. With a block, every channel is z-scored with the mean and standard
        deviation of the core of the block (the normalization context), chan_ptp and chan_kurt are
        computed over the core, and only the windows centered in the core are kept; their centers are
        seconds from recording start (the block start is a multiple of the window step).

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Returns:
            The window features, with no window when the signal is shorter than one window or no
            window lies in the core.
        """
        sfreq = preprocessed_data.info['sfreq']
        wind_samples = int(self.window_s * sfreq)

        # Data Normalization
        data = preprocessed_data.get_data()
        n_channels, n_samples = data.shape
        empty = WindowFeatures(
            channels=list(preprocessed_data.ch_names), center_sec=np.empty(0), features=pd.DataFrame(), signals=data,
            sfreq=sfreq, signal_offset=block.offset_samples(sfreq) if block is not None else 0,
            duration_s=preprocessed_data.n_times / sfreq
        )
        if n_samples < wind_samples:
            return empty
        step_samples = self.window_step_samples(wind_samples)
        if block is None:
            data_mean = data.mean(axis=1, keepdims=True)
            data_std = data.std(axis=1, keepdims=True)
            data_norm = (data - data_mean) / (data_std + 1e-9)
            channel_norm = data_norm
        else:
            core = slice(*(max(0, c) for c in block.core_samples(sfreq)))
            data_mean = data[:, core].mean(axis=1, keepdims=True)
            data_std = data[:, core].std(axis=1, keepdims=True)
            data_norm = (data - data_mean) / (data_std + 1e-9)
            channel_norm = data_norm[:, core]

        # Sliding Window Segmentation
        epochs_matrix = np.lib.stride_tricks.sliding_window_view(data_norm, wind_samples, axis=1)[:, ::step_samples]
        index_offset = 0 if block is None else block.offset_samples(sfreq) // step_samples
        center_sec = (np.arange(epochs_matrix.shape[1]) + index_offset) * step_samples / sfreq + self.window_s / 2.0
        if block is not None:
            owned = block.owns(center_sec)
            if not owned.any():
                return empty
            epochs_matrix, center_sec = epochs_matrix[:, owned], center_sec[owned]
        n_epo = epochs_matrix.shape[1]
        flat_epochs = np.ascontiguousarray(epochs_matrix.reshape(-1, wind_samples))

        # Feature Extraction
        channel_feats = compute_channel_features(channel_norm)
        epoch_channel_feats = channel_feats.loc[np.repeat(np.arange(n_channels), n_epo)].reset_index(drop=True)
        feats_df = compute_features_for_epochs(
            flat_epochs, sfreq, self.target_features, channel_features=epoch_channel_feats
        )
        return replace(empty, center_sec=center_sec, features=feats_df)

    def scores_from_features(self, features: WindowFeatures, booster: lgb.Booster | None = None) -> RecordingScores:
        """Classifies the windows of window_features with a booster.

        Feature columns are aligned with the feature names of the booster, which must be exactly
        the computed features: a booster trained with another feature list or at another rate
        (whose computable features differ) is refused. Each channel carries the unnormalized signal
        used to align events to the largest absolute sample of their window; events are extracted
        by the base class with peak-aligned non-maximum suppression. Channels without windows get
        empty scores.

        Args:
            features: Output of window_features.
            booster: Booster to apply; None applies the loaded model.

        Returns:
            Window scores of every channel and the duration of the preprocessed signal.

        Raises:
            ValueError: If no booster is given or loaded, a feature of the booster cannot be
                computed, or a computed feature is not used by the booster.
        """
        booster = self.model if booster is None else booster
        if booster is None:
            raise ValueError("Model not loaded. Train or provide a valid checkpoint_dir.")
        channels = {
            chan: ChannelScores(kind="window", times=np.empty(0), scores=np.empty(0), window_s=self.window_s)
            for chan in features.channels
        }
        if features.center_sec.size == 0:
            return RecordingScores(channels=channels, duration_s=features.duration_s)

        # Column Alignment with the booster
        model_features = booster.feature_name()
        absent = [name for name in model_features if name not in features.features.columns]
        if absent:
            raise ValueError(f"Model features cannot be computed for this recording: {absent}")
        unused = [name for name in features.features.columns if name not in model_features]
        if unused:
            raise ValueError(
                f"Features computed for this recording are not used by the booster: {unused}. The booster was "
                f"trained with another feature list or at another rate than {features.sfreq:g} Hz."
            )

        # Probability Inference
        probabilities = booster.predict(features.features[model_features]).reshape(len(features.channels), features.center_sec.size)
        for chan_idx, chan in enumerate(features.channels):
            channels[chan] = ChannelScores(
                kind="window", times=features.center_sec.astype(float), scores=probabilities[chan_idx].astype(float),
                window_s=self.window_s, signal=features.signals[chan_idx], fs=features.sfreq, signal_offset=features.signal_offset
            )
        return RecordingScores(channels=channels, duration_s=features.duration_s)

    def predict_scores(self, preprocessed_data: mne.io.BaseRaw, block: BlockSpec | None = None) -> RecordingScores:
        """Computes the sliding-window probabilities of every channel with the loaded model.

        Chains window_features and scores_from_features (see both for the normalization, the block
        handling and the alignment signal).

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Returns:
            Window scores of every channel and the duration of the preprocessed signal.

        Raises:
            ValueError: If no model is loaded, or the features of the booster differ from the
                computed ones (scores_from_features).
        """
        if self.model is None:
            raise ValueError("Model not loaded. Train or provide a valid checkpoint_dir.")
        return self.scores_from_features(self.window_features(preprocessed_data, block))

    def scoring_fs(self, sfreq: float) -> float:
        """Returns the sampling rate after preprocess, refusing a source slower than the model.

        Planning (plan_processing, block_grid_samples, estimate_memory_bytes) calls it first, so a
        slower recording fails before it is loaded.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            target_fs for faster recordings, otherwise sfreq unchanged (within the tolerance of
            check_source_rate).

        Raises:
            SourceRateError: If sfreq is below target_fs (relative tolerance SOURCE_RATE_RTOL).
        """
        check_source_rate(sfreq, self.target_fs, f"{type(self).__name__} {self.model_name!r}")
        return float(self.target_fs) if sfreq > self.target_fs else float(sfreq)

    def block_grid_samples(self, sfreq: float) -> int:
        """Returns the block-start grid that keeps the window grid of a whole run.

        Block starts lie on multiples of the resampling factor times the window step.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            Grid spacing in input samples.
        """
        fs = self.scoring_fs(sfreq)
        return window_grid_samples(sfreq, fs, self.window_step_samples(int(self.window_s * fs)))

    def window_step_samples(self, wind_samples: int) -> int:
        """Returns the step between consecutive sliding windows, the fraction 1 - overlap of a window.

        The product is rounded down after adding 1e-9 samples, so that an exact step is not lost to
        floating-point error: 250 samples at overlap 0.8 give 50 (int(250 * (1.0 - 0.8)) would give
        49), 125 give 25, and 62 (0.25 s at 250 Hz) give 12.

        Args:
            wind_samples: Window length in samples.

        Returns:
            The step in samples, at least 1.
        """
        return max(1, int(wind_samples * (1.0 - self.overlap) + 1e-9))

    def channel_pooling(self) -> str | None:
        """Returns None: every channel is normalized and scored on its own, so channel groups are allowed."""
        return None
