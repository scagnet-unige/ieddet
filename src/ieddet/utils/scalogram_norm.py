"""Scalogram normalization shared by CNNResNetDetector and its trainer, ieddet.training.cnn.

Training and inference apply identical transforms because they share this module. Every mode
is an elementwise transform followed by an affine map with scalar parameters (a, b):
normalized = (transform(spec) - a) / b. The parameters are fitted on the full recording of a
channel (or of all channels of a subject), which allows windows cut from a cached raw scalogram
to be normalized on the fly. The detector and the trainer apply the primitives (transform_spec,
channel_affine or subject_affine, apply_affine) with the statistics of a normalization context or
of the cache; normalize_channel is their composition over one whole channel, the reference of the
tests.

Modes:
    legacy          log1p of the raw TF output in SI units, then per-channel min-max.
                    Since magnitudes in volts are of order 1e-5, log1p is close to the
                    identity and this mode is effectively a linear min-max. Kept to
                    reproduce the behaviour of detectors trained before this module.
    channel_minmax  log10 of the amplitude in microvolts, then per-channel min-max.
    subject_zscore  log10 of the amplitude in microvolts, then (x - median) / IQR with
                    statistics pooled over all channels of the recording.
    none            log10 of the amplitude in microvolts, without rescaling.

The TF output may be an amplitude (CWT) or a power (superlets). Log-amplitude modes take the
square root of power inputs, so both techniques share the same scale.
"""
import numpy as np

NORM_MODES: tuple[str, ...] = ("legacy", "channel_minmax", "subject_zscore", "none")
POWER_TF_MODES: tuple[str, ...] = ("superlets", "super")

VOLT_TO_MICROVOLT: float = 1e6
AMPLITUDE_FLOOR_UV: float = 1e-3
SUBJECT_SAMPLE_SIZE: int = 200_000


def validate_norm_mode(mode: str) -> str:
    """Validates a normalization mode.

    Args:
        mode: Candidate mode name.

    Returns:
        The mode, unchanged.

    Raises:
        ValueError: If mode is not one of NORM_MODES.
    """
    if mode not in NORM_MODES:
        raise ValueError(f"Unknown norm_mode '{mode}'. Expected one of {NORM_MODES}.")
    return mode


def is_power_output(tf_mode: str) -> bool:
    """Tells whether a TF technique returns power rather than amplitude.

    Args:
        tf_mode: TF technique name (case-insensitive), e.g. 'cwt' or 'superlets'.

    Returns:
        True when tf_mode is one of POWER_TF_MODES.
    """
    return tf_mode.lower() in POWER_TF_MODES


def log_amplitude_uv(spec: np.ndarray, is_power: bool, floor_uv: float = AMPLITUDE_FLOOR_UV) -> np.ndarray:
    """Converts a TF output in SI units to log10 amplitude in microvolts.

    Power inputs are first converted to amplitude by a square root (negative values clipped to 0);
    a floor is added before the logarithm so that zero amplitudes stay finite.

    Args:
        spec: TF output in volts (amplitude) or volts squared (power).
        is_power: Whether spec holds power.
        floor_uv: Amplitude floor in microvolts added before the logarithm.

    Returns:
        log10(amplitude_uv + floor_uv), elementwise, with the shape of spec.
    """
    amplitude = np.sqrt(np.maximum(spec, 0.0)) if is_power else spec
    return np.log10(amplitude * VOLT_TO_MICROVOLT + floor_uv)


def transform_spec(spec: np.ndarray, mode: str, is_power: bool) -> np.ndarray:
    """Applies the elementwise part of a normalization mode.

    Args:
        spec: TF output in SI units.
        mode: Normalization mode (NORM_MODES).
        is_power: Whether spec holds power rather than amplitude.

    Returns:
        log1p(spec) for 'legacy', log_amplitude_uv(spec, is_power) for every other mode.

    Raises:
        ValueError: If mode is unknown.
    """
    validate_norm_mode(mode)
    if mode == "legacy":
        return np.log1p(spec)
    return log_amplitude_uv(spec, is_power)


def channel_affine(transformed: np.ndarray, mode: str) -> tuple[float, float]:
    """Fits the affine parameters (a, b) of a per-channel mode on a transformed channel.

    'legacy' and 'channel_minmax' give (minimum, range); 'none' gives (0, 1). A constant channel
    yields b = 1, so it normalizes to zeros.

    Args:
        transformed: Output of transform_spec for one channel.
        mode: Normalization mode.

    Returns:
        The pair (a, b) of the map (x - a) / b.

    Raises:
        ValueError: If mode is unknown or is 'subject_zscore', whose parameters are fitted by
            subject_affine on all channels.
    """
    validate_norm_mode(mode)
    if mode == "subject_zscore":
        raise ValueError("subject_zscore parameters are fitted with subject_affine on all channels.")
    if mode == "none":
        return 0.0, 1.0
    min_val, max_val = float(np.min(transformed)), float(np.max(transformed))
    value_range = max_val - min_val
    return min_val, (value_range if value_range > 0 else 1.0)


def channel_sample(transformed: np.ndarray, n_samples: int = SUBJECT_SAMPLE_SIZE) -> np.ndarray:
    """Returns a deterministic strided subsample of a transformed channel.

    Args:
        transformed: Output of transform_spec for one channel (any shape; flattened).
        n_samples: Maximum number of values returned.

    Returns:
        At most n_samples float64 values taken at a regular stride, used to pool subject statistics
        without holding every channel in memory.
    """
    flat = transformed.ravel()
    step = max(1, flat.size // n_samples)
    return np.asarray(flat[::step][:n_samples], dtype=np.float64)


def subject_affine(samples: list[np.ndarray]) -> tuple[float, float]:
    """Fits the subject_zscore parameters on the pooled channel samples of one recording.

    Args:
        samples: Subsamples of every channel of the recording (channel_sample).

    Returns:
        The pair (median, IQR) of the pooled values; an IQR of 0 is replaced by 1.
    """
    pooled = np.concatenate(samples)
    q25, median, q75 = np.percentile(pooled, [25, 50, 75])
    iqr = float(q75 - q25)
    return float(median), (iqr if iqr > 0 else 1.0)


def apply_affine(transformed: np.ndarray, a: float, b: float) -> np.ndarray:
    """Applies the affine map (x - a) / b.

    Args:
        transformed: Output of transform_spec.
        a: Offset.
        b: Scale.

    Returns:
        The normalized array.
    """
    return (transformed - a) / b


def normalize_channel(
    spec: np.ndarray,
    mode: str,
    is_power: bool,
    subject_stats: tuple[float, float] | None = None
) -> np.ndarray:
    """Normalizes the full TF output of one channel.

    Args:
        spec: TF output of the channel in SI units.
        mode: Normalization mode (NORM_MODES).
        is_power: Whether spec holds power rather than amplitude.
        subject_stats: (median, IQR) from subject_affine over the same recording; required by
            'subject_zscore' and ignored by the other modes.

    Returns:
        The normalized scalogram, with the shape of spec.

    Raises:
        ValueError: If mode is unknown, or is 'subject_zscore' without subject_stats.
    """
    transformed = transform_spec(spec, mode, is_power)
    if mode == "subject_zscore":
        if subject_stats is None:
            raise ValueError("subject_zscore requires subject_stats from subject_affine.")
        a, b = subject_stats
    else:
        a, b = channel_affine(transformed, mode)
    return apply_affine(transformed, a, b)
