"""LightGBM features of the Falach protocol and the per-subject training dataset of LGBMDetector.

Provides the window-level statistical and Teager-Kaiser energy features, the channel-level
features computed over the normalized channel, the feature-list loader of src/features.yaml,
and the builder of peak-aligned positive windows and safe background windows of one subject.
This module does not import torch.
"""
from pathlib import Path
from typing import Literal

import antropy as ant
import mne
import numpy as np
import pandas as pd
import pywt
import scipy.stats as sp_stats
import yaml

from ieddet.utils.annotations import interpretation_path, read_interpretation
from ieddet.utils.bids import recording_key
from ieddet.utils.channel_mask import load_channel_mask
from ieddet.utils.paths import DEFAULT_FEATURES_YAML, resolve_features_yaml
from ieddet.utils.prep import apply_dynamic_notch, check_source_rate, preprocess_raw
from ieddet.utils.windows import extract_centered_windows, get_safe_negative_slices, split_evenly

TKEO_PREFIX: str = 'teager_kaiser_energy'
TKEO_WAVELET: str = 'db4'
TKEO_MAX_LEVEL: int = 6

NegativeChannels = Literal["annotated", "all"]
NEGATIVE_CHANNELS: tuple[str, ...] = ("annotated", "all")


def tkeo_features(flat_epochs: np.ndarray, wavelet_name: str = TKEO_WAVELET) -> dict[str, np.ndarray]:
    """Computes the Teager-Kaiser energy features of every window at once.

    Each window is decomposed by a discrete wavelet transform (wavelet_name, level
    min(pywt.dwt_max_level(n_samples, dec_len), TKEO_MAX_LEVEL)); for every band (0 =
    approximation, 1.. = details from the coarsest) the Teager-Kaiser energy
    x[i]^2 - x[i-1] * x[i+1] gives the features teager_kaiser_energy_<band>_mean and
    teager_kaiser_energy_<band>_std (ddof 1). This is mne_features' compute_teager_kaiser_energy
    applied to one window at a time (bit-identical results, tested), in one batched transform.

    Args:
        flat_epochs: Windows of shape (n_windows, n_samples).
        wavelet_name: PyWavelets wavelet name.

    Returns:
        Mapping from feature name to an array of n_windows values, in band order (mean, then std).
    """
    wavelet = pywt.Wavelet(wavelet_name)
    level = min(pywt.dwt_max_level(flat_epochs.shape[-1], wavelet.dec_len), TKEO_MAX_LEVEL)
    coefs = pywt.wavedec(flat_epochs, wavelet=wavelet, level=level, axis=-1)
    features: dict[str, np.ndarray] = {}
    for band, c in enumerate(coefs):
        energy = c[:, 1:-1] ** 2 - c[:, :-2] * c[:, 2:]
        features[f"{TKEO_PREFIX}_{band}_mean"] = np.mean(energy, axis=-1)
        features[f"{TKEO_PREFIX}_{band}_std"] = np.std(energy, ddof=1, axis=-1)
    return features


def compute_channel_features(channel_data: np.ndarray) -> pd.DataFrame:
    """Computes channel-level features on the full normalized signal of each channel.

    Args:
        channel_data: Normalized signals of shape (n_channels, n_samples).

    Returns:
        One row per channel with the columns 'chan_ptp' (peak-to-peak amplitude) and 'chan_kurt'
        (Fisher kurtosis).
    """
    return pd.DataFrame({
        'chan_ptp': np.ptp(channel_data, axis=1),
        'chan_kurt': sp_stats.kurtosis(channel_data, axis=1),
    })


def compute_features_for_epochs(
    flat_epochs: np.ndarray,
    sfreq: float,
    target_features: list[str],
    channel_features: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Computes the LGBM features of a two-dimensional array of windows.

    The window-level features are kurtosis, Hjorth mobility and complexity, peak-to-peak amplitude,
    sample entropy and, when requested, the Teager-Kaiser energy features (tkeo_features). A feature
    list must be computable at the rate of its model: a requested feature that cannot be computed for
    the window length and sampling rate (a TKEO band above the decomposition level) is an error.

    Args:
        flat_epochs: Windows of shape (n_windows, window_samples).
        sfreq: Sampling frequency of the windows in Hz (used in the error message).
        target_features: Names of the features to return, in output order.
        channel_features: Channel-level features with one row per window (same order as
            flat_epochs), merged into the output, so channel-level metrics are defined on the full
            channel signal by the caller.

    Returns:
        One row per window with the columns of target_features, in their order.

    Raises:
        ValueError: If channel_features does not hold one row per window, or a requested feature
            cannot be computed.
    """
    # Epoch-level Statistical Features
    mobility, complexity = ant.hjorth_params(flat_epochs, axis=1)
    feat_df = pd.DataFrame({
        'kurtosis': sp_stats.kurtosis(flat_epochs, axis=1),
        'hjorth_mobility': mobility,
        'hjorth_complexity': complexity,
        'ptp_amp': np.ptp(flat_epochs, axis=1),
        'samp_entropy': np.apply_along_axis(ant.sample_entropy, axis=1, arr=flat_epochs)
    })

    # Channel-level Features
    if channel_features is not None:
        if len(channel_features) != len(flat_epochs):
            raise ValueError(
                f"channel_features has {len(channel_features)} rows, expected one per epoch ({len(flat_epochs)})."
            )
        feat_df = pd.concat([channel_features.reset_index(drop=True), feat_df], axis=1)

    # TKEO Feature Extraction
    if any(name.startswith(TKEO_PREFIX) for name in target_features):
        feat_df = pd.concat([feat_df, pd.DataFrame(tkeo_features(flat_epochs))], axis=1)

    # Feature Selection
    missing = [col for col in target_features if col not in feat_df.columns]
    if missing:
        raise ValueError(
            f"Requested features not computable for windows of {flat_epochs.shape[1]} samples at {sfreq} Hz: {missing}. "
            "Use a feature list computable at the rate of the model (e.g. lgbm_features_500hz below 1 kHz)."
        )

    return feat_df[list(target_features)]


def load_feature_lists(feat_list_key: str, features_yaml_path: str | Path = DEFAULT_FEATURES_YAML) -> tuple[list[str], list[str]]:
    """Loads a feature list and the metadata columns from a feature-list YAML.

    Args:
        feat_list_key: Key of the feature list (e.g. 'lgbm_features_falach').
        features_yaml_path: YAML path, resolved by resolve_features_yaml.

    Returns:
        The target features of feat_list_key (empty when absent) and the metadata columns
        (lgbm_metadata; default subj_id, chan_name, epoch_id, onset_sec).
    """
    with open(resolve_features_yaml(features_yaml_path), 'r') as f:
        yaml_cfg = yaml.safe_load(f)
    return yaml_cfg.get(feat_list_key, []), yaml_cfg.get('lgbm_metadata', ['subj_id', 'chan_name', 'epoch_id', 'onset_sec'])


def build_lgbm_subject_dataset(
    subj_id: str,
    train_path: str | Path,
    window_s: float = 0.25,
    neg_pos_ratio: float = 1.0,
    safe_margin_s: float = 2.0,
    feat_list_key: str = 'lgbm_features_falach',
    features_yaml_path: str | Path = DEFAULT_FEATURES_YAML,
    band_low: float = 0.1,
    band_hi: float = 500.0,
    res_freq: float = 1000.0,
    notch_hz: float = 50.0,
    jitter_s: float = 0.0,
    random_state: int = 30,
    negative_channels: NegativeChannels = "annotated",
    channel_mask: str | Path | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Builds the LGBM training windows and features of one subject.

    The first _ieeg.fif or _ieeg.edf recording of the subject is band-pass filtered, resampled,
    notch filtered at its line frequency and z-scored per channel, as LGBMDetector.preprocess
    does (defaults: the preprocessing of Falach et al., 1 kHz and 0.1-500 Hz, the upper edge
    capped at 0.9 times the Nyquist frequency by preprocess_raw). A recording sampled below
    res_freq is refused (check_source_rate). Positive windows are centred on the annotated
    peaks; when jitter_s is positive, each center is shifted by a uniform offset in
    [-jitter_s, jitter_s].

    negative_channels selects where negative windows are drawn. "annotated" (Falach et al.) uses
    only channels with annotated events, each giving int(n_positives * neg_pos_ratio) negatives of
    its own. "all" uses every channel of the recording: the total
    int(n_positives_of_recording * neg_pos_ratio) is split evenly over the channels (split_evenly),
    so channels without annotations also contribute background. In both modes a negative window
    center lies at least safe_margin_s from every annotated onset of its channel, and the positive
    windows are identical.

    channel_mask (TSV of load_channel_mask) restricts a listed recording to its mask channels:
    positives and negatives are drawn only there ("all" splits the total over the mask channels).
    An unlisted recording, or a mask keeping every used channel, gives the dataset of the unmasked
    call.

    Jitter and negative sampling draw from a generator seeded by (random_state, subject number), so
    the dataset of a subject is reproducible and independent of the order of subjects.

    Args:
        subj_id: Subject number as a zero-padded string (e.g. "05").
        train_path: Root of the annotated BIDS dataset.
        window_s: Window length in seconds.
        neg_pos_ratio: Number of negative windows per positive window.
        safe_margin_s: Minimum distance in seconds between a negative window center and every
            annotated onset of its channel.
        feat_list_key: Key of the feature list in the feature-list YAML.
        features_yaml_path: Feature-list YAML path.
        band_low: Lower cutoff of the band-pass filter in Hz.
        band_hi: Upper cutoff of the band-pass filter in Hz.
        res_freq: Resampling frequency in Hz, the rate of the model.
        notch_hz: Fallback line frequency in Hz when the sidecar gives none.
        jitter_s: Maximum jitter in seconds of the positive window centers; 0 disables it.
        random_state: Seed of the sampling generator, combined with the subject number.
        negative_channels: "annotated" or "all" (see above).
        channel_mask: Channel mask TSV, or None for no mask.

    Returns:
        The feature table (metadata columns subj_id, chan_name and onset_sec, then the features)
        and the label array (1 positive, 0 negative), one row per window. Both are empty when no
        window could be extracted.

    Raises:
        SourceRateError: If the recording is sampled below res_freq.
        ValueError: If negative_channels is unknown, or with "all" an annotated channel is absent
            from the recording.
        FileNotFoundError: If the subject has no .fif or .edf recording.
    """
    if negative_channels not in NEGATIVE_CHANNELS:
        raise ValueError(f"negative_channels must be one of {NEGATIVE_CHANNELS}, got {negative_channels!r}.")
    train_path = Path(train_path)
    rng = np.random.default_rng([random_state, int(subj_id)])

    # Feature Sets
    target_features, _ = load_feature_lists(feat_list_key, features_yaml_path)

    # Data Location
    sub_ieeg_dir = train_path / f"sub-{subj_id}" / "ieeg"
    signal_files = list(sub_ieeg_dir.glob("*_ieeg.fif")) + list(sub_ieeg_dir.glob("*_ieeg.edf"))
    if not signal_files:
        raise FileNotFoundError(f"No .fif or .edf signal files found in {sub_ieeg_dir}")

    signal_path = signal_files[0]

    # Loading and Preprocessing
    if signal_path.suffix == ".fif":
        subj_signal = mne.io.read_raw_fif(signal_path, preload=False, verbose='ERROR')
    else:
        subj_signal = mne.io.read_raw_edf(signal_path, preload=False, verbose='ERROR')
    check_source_rate(subj_signal.info['sfreq'], res_freq, f"sub-{subj_id} ({signal_path.name})")

    filtered, _ = preprocess_raw(
        subj_signal,
        band_low=band_low,
        band_hi=band_hi,
        res_freq=res_freq,
        verbose=False
    )
    filtered = apply_dynamic_notch(filtered, signal_path, default_notch_hz=notch_hz)
    filtered.load_data()
    sfreq = filtered.info['sfreq']

    # Annotations
    events_dict = read_interpretation(interpretation_path(train_path, subj_id))
    if negative_channels == "all":
        missing = [chan for chan in events_dict if chan not in filtered.ch_names]
        if missing:
            raise ValueError(f"Annotated channels of sub-{subj_id} absent from {signal_path.name}: {missing}")
        chans = list(filtered.ch_names)
    else:
        chans = list(events_dict.keys())

    # Channel Mask
    allowed = load_channel_mask(channel_mask).get(recording_key(signal_path.name)) if channel_mask is not None else None
    if allowed is not None:
        chans = [chan for chan in chans if chan in allowed]

    # Normalization
    data = filtered.get_data(picks=chans)
    data_mean = data.mean(axis=1, keepdims=True)
    data_std = data.std(axis=1, keepdims=True)
    data_norm = (data - data_mean) / (data_std + 1e-9)

    channel_feats = compute_channel_features(data_norm)

    all_slices = []
    all_labels = []
    all_chan_idx = []
    meta_records = []

    def add_windows(windows: list[tuple[np.ndarray, float, float]], label: int, ch_idx: int, chan: str) -> None:
        """Appends the windows of one channel with their label, channel index and metadata.

        Args:
            windows: (window, start_s, end_s) tuples of the channel.
            label: Label of the windows (1 positive, 0 negative).
            ch_idx: Index of the channel in the normalized data.
            chan: Channel name.
        """
        for win, tstart, tend in windows:
            all_slices.append(win.flatten())
            all_labels.append(label)
            all_chan_idx.append(ch_idx)
            meta_records.append({'subj_id': subj_id, 'chan_name': chan, 'onset_sec': tstart})

    jitter_max_s = jitter_s if jitter_s > 0 else None
    if negative_channels == "annotated":
        # Peak-Centered and Safe Background Windows, per annotated channel
        for ch_idx, chan in enumerate(chans):
            onsets = events_dict[chan]
            chan_spec = data_norm[ch_idx:ch_idx+1, :]

            pos_windows = extract_centered_windows(chan_spec, onsets, sfreq, window_s, jitter_max_s=jitter_max_s, rng=rng)

            target_neg_count = int(len(pos_windows) * neg_pos_ratio)
            neg_windows = get_safe_negative_slices(chan_spec, onsets, sfreq, window_s, safe_margin_s, target_neg_count, rng=rng)

            add_windows(pos_windows, 1, ch_idx, chan)
            add_windows(neg_windows, 0, ch_idx, chan)
    else:
        # Peak-Centered Windows on the annotated channels
        pos_per_chan = [
            extract_centered_windows(
                data_norm[ch_idx:ch_idx+1, :], events_dict.get(chan, []), sfreq, window_s, jitter_max_s=jitter_max_s, rng=rng
            )
            for ch_idx, chan in enumerate(chans)
        ]
        # Safe Background Windows, an even share of the recording total on every channel
        n_pos = sum(len(windows) for windows in pos_per_chan)
        neg_counts = split_evenly(int(n_pos * neg_pos_ratio), len(chans), rng)
        for ch_idx, chan in enumerate(chans):
            neg_windows = get_safe_negative_slices(
                data_norm[ch_idx:ch_idx+1, :], events_dict.get(chan, []), sfreq, window_s, safe_margin_s,
                int(neg_counts[ch_idx]), rng=rng
            )
            add_windows(pos_per_chan[ch_idx], 1, ch_idx, chan)
            add_windows(neg_windows, 0, ch_idx, chan)

    if not all_slices:
        return pd.DataFrame(), np.array([])

    flat_epochs = np.vstack(all_slices)

    # Feature Computation
    epoch_channel_feats = channel_feats.iloc[all_chan_idx].reset_index(drop=True)
    feats_df = compute_features_for_epochs(flat_epochs, sfreq, target_features, channel_features=epoch_channel_feats)

    meta_df = pd.DataFrame(meta_records)
    final_x = pd.concat([meta_df, feats_df], axis=1)
    y = np.array(all_labels)

    return final_x, y
