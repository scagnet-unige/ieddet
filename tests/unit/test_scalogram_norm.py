"""Tests of the scalogram normalization modes (ieddet.utils.scalogram_norm)."""
import numpy as np
import pytest

from ieddet.utils.scalogram_norm import (
    NORM_MODES,
    apply_affine,
    channel_affine,
    channel_sample,
    normalize_channel,
    subject_affine,
    transform_spec,
)


@pytest.fixture
def amplitude() -> np.ndarray:
    """Returns positive amplitudes in volts, of the order produced by the CWT on iEEG."""
    return np.random.default_rng(0).lognormal(mean=np.log(2e-6), sigma=1.0, size=(20, 300))


def _old_global_normalize(spec: np.ndarray) -> np.ndarray:
    """Reproduces the normalization of detectors trained before the module: log1p, then global min-max.

    Args:
        spec: Scalogram in volts.

    Returns:
        The normalized scalogram (zeros for a constant input).
    """
    log_spec = np.log1p(spec)
    min_val, max_val = np.min(log_spec), np.max(log_spec)
    if max_val == min_val:
        return np.zeros_like(log_spec)
    return (log_spec - min_val) / (max_val - min_val)


def test_legacy_reproduces_previous_normalization(amplitude: np.ndarray) -> None:
    """Checks that the legacy mode reproduces the previous normalization exactly."""
    np.testing.assert_array_equal(normalize_channel(amplitude, "legacy", is_power=False), _old_global_normalize(amplitude))
    constant = np.full((4, 5), 3e-6)
    np.testing.assert_array_equal(normalize_channel(constant, "legacy", is_power=False), np.zeros((4, 5)))


@pytest.mark.parametrize("mode", ["channel_minmax", "none", "subject_zscore"])
def test_power_and_amplitude_inputs_agree(amplitude: np.ndarray, mode: str) -> None:
    """Checks that power and amplitude inputs give the same normalized scalograms."""
    stats_amp = subject_affine([channel_sample(transform_spec(amplitude, mode, is_power=False))])
    stats_pow = subject_affine([channel_sample(transform_spec(amplitude ** 2, mode, is_power=True))])
    from_amp = normalize_channel(amplitude, mode, is_power=False, subject_stats=stats_amp)
    from_pow = normalize_channel(amplitude ** 2, mode, is_power=True, subject_stats=stats_pow)
    np.testing.assert_allclose(from_amp, from_pow, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mode", ["legacy", "channel_minmax", "none"])
def test_affine_on_windows_matches_full_channel(amplitude: np.ndarray, mode: str) -> None:
    """Checks that the channel affine applied to a window equals the slice of the normalized channel."""
    full = normalize_channel(amplitude, mode, is_power=False)
    a, b = channel_affine(transform_spec(amplitude, mode, is_power=False), mode)
    window = apply_affine(transform_spec(amplitude[:, 100:150], mode, is_power=False), a, b)
    np.testing.assert_allclose(window, full[:, 100:150])


def test_channel_minmax_range_and_log_scale(amplitude: np.ndarray) -> None:
    """Checks the [0, 1] range of channel_minmax and its difference from the legacy mode."""
    out = normalize_channel(amplitude, "channel_minmax", is_power=False)
    assert out.min() == pytest.approx(0.0) and out.max() == pytest.approx(1.0)
    # Unlike legacy, the log scale is not linear in the amplitude
    assert not np.allclose(out, normalize_channel(amplitude, "legacy", is_power=False), atol=1e-3)


def test_subject_stats_are_deterministic_and_pooled(amplitude: np.ndarray) -> None:
    """Checks that subject statistics are deterministic and pooled over channels."""
    channels = [amplitude, amplitude * 10.0]
    samples = [channel_sample(transform_spec(ch, "subject_zscore", is_power=False)) for ch in channels]
    assert subject_affine(samples) == subject_affine(samples)
    median, iqr = subject_affine(samples)
    # Pooling keeps the 10x channel louder after normalization (one decade, up to the amplitude floor)
    low = normalize_channel(channels[0], "subject_zscore", False, (median, iqr))
    high = normalize_channel(channels[1], "subject_zscore", False, (median, iqr))
    assert np.median(high) - np.median(low) == pytest.approx(1.0 / iqr, rel=1e-3)


def test_channel_sample_is_bounded() -> None:
    """Checks that channel_sample returns at most n_samples values."""
    assert channel_sample(np.arange(1000.0).reshape(10, 100), n_samples=64).size <= 64


def test_invalid_mode_and_missing_subject_stats(amplitude: np.ndarray) -> None:
    """Checks that an unknown mode and missing subject statistics raise ValueError."""
    assert len(NORM_MODES) == 4
    with pytest.raises(ValueError):
        normalize_channel(amplitude, "zscore", is_power=False)
    with pytest.raises(ValueError):
        normalize_channel(amplitude, "subject_zscore", is_power=False)
