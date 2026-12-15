"""Tests of the LGBM window and channel features (ieddet.utils.lgbm_features)."""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as sp_stats

from ieddet.utils.lgbm_features import compute_channel_features, compute_features_for_epochs, tkeo_features

SFREQ = 250.0
WIND_SAMPLES = 62
N_EPOCHS = 20


def _multichannel_signal() -> np.ndarray:
    """Returns three channels of Gaussian noise of different scales."""
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(0, scale, N_EPOCHS * WIND_SAMPLES) for scale in (1.0, 5.0, 20.0)])


def test_channel_features_match_reference_per_channel() -> None:
    """Checks chan_ptp and chan_kurt against per-channel references."""
    data = _multichannel_signal()
    feats = compute_channel_features(data)
    assert list(feats.columns) == ["chan_ptp", "chan_kurt"]
    assert len(feats) == data.shape[0]
    np.testing.assert_allclose(feats["chan_ptp"], [np.ptp(ch) for ch in data])
    np.testing.assert_allclose(feats["chan_kurt"], [sp_stats.kurtosis(ch) for ch in data])


def test_epoch_features_carry_supplied_channel_features() -> None:
    """Checks that the supplied channel features are merged into the window features."""
    data = _multichannel_signal()
    flat_epochs = data.reshape(-1, WIND_SAMPLES)
    channel_feats = compute_channel_features(data)
    per_epoch = channel_feats.loc[np.repeat(np.arange(data.shape[0]), N_EPOCHS)].reset_index(drop=True)

    df = compute_features_for_epochs(flat_epochs, SFREQ, ["chan_ptp", "chan_kurt", "ptp_amp"], channel_features=per_epoch)

    assert list(df.columns) == ["chan_ptp", "chan_kurt", "ptp_amp"]
    assert df["chan_ptp"].nunique() == data.shape[0]
    np.testing.assert_allclose(df["chan_ptp"].iloc[:N_EPOCHS], np.ptp(data[0]))
    np.testing.assert_allclose(df["chan_ptp"].iloc[-N_EPOCHS:], np.ptp(data[2]))


def test_channel_features_length_mismatch_raises() -> None:
    """Checks that channel features of the wrong length raise ValueError."""
    flat_epochs = _multichannel_signal().reshape(-1, WIND_SAMPLES)
    with pytest.raises(ValueError, match="one per epoch"):
        compute_features_for_epochs(flat_epochs, SFREQ, ["chan_ptp"], channel_features=pd.DataFrame({"chan_ptp": [1.0]}))


def test_unavailable_tkeo_bands_are_refused() -> None:
    """Checks that a TKEO band above the decomposition level is an error, not a dropped column."""
    flat_epochs = _multichannel_signal().reshape(-1, WIND_SAMPLES)
    requested = ["teager_kaiser_energy_0_std", "teager_kaiser_energy_5_mean", "ptp_amp"]
    with pytest.raises(ValueError, match="teager_kaiser_energy_5_mean"):
        compute_features_for_epochs(flat_epochs, SFREQ, requested)
    df = compute_features_for_epochs(flat_epochs, SFREQ, ["teager_kaiser_energy_0_std", "ptp_amp"])
    assert list(df.columns) == ["teager_kaiser_energy_0_std", "ptp_amp"]


def test_tkeo_skipped_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that TKEO features are not computed when none is requested."""
    import ieddet.utils.lgbm_features as lgbm_features

    def _fail(*args, **kwargs):
        """Raises when the TKEO features are computed.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("TKEO must not be computed when no TKEO feature is requested")

    monkeypatch.setattr(lgbm_features, "tkeo_features", _fail)
    flat_epochs = _multichannel_signal().reshape(-1, WIND_SAMPLES)
    df = compute_features_for_epochs(flat_epochs, SFREQ, ["ptp_amp", "kurtosis"])
    assert list(df.columns) == ["ptp_amp", "kurtosis"]


def test_batched_tkeo_matches_mne_features() -> None:
    """Checks that the batched TKEO equals mne_features bit for bit, where it is installed."""
    # mne_features is no longer a dependency; the reference runs where it is still installed
    extract_features = pytest.importorskip("mne_features.feature_extraction").extract_features
    rng = np.random.default_rng(1)
    flat_epochs = rng.standard_normal((300, WIND_SAMPLES)) * rng.uniform(0.1, 50.0, (300, 1))
    reference = extract_features(flat_epochs[:, np.newaxis, :], sfreq=SFREQ, selected_funcs=["teager_kaiser_energy"],
                                 return_as_df=True, n_jobs=1)
    reference.columns = ["_".join(str(c) for c in col).replace("ch0_", "") for col in reference.columns]
    batched = tkeo_features(flat_epochs)
    assert list(batched) == list(reference.columns)
    for name, values in batched.items():
        np.testing.assert_array_equal(values, reference[name].to_numpy(), err_msg=name)


def test_tkeo_bands_follow_the_window_length() -> None:
    """Checks that the TKEO bands follow the decomposition level of the window length."""
    # 62 samples allow a 3-level db4 decomposition: approximation 0 and details 1 to 3
    names = list(tkeo_features(np.zeros((2, WIND_SAMPLES))))
    assert names == [f"teager_kaiser_energy_{level}_{stat}" for level in range(4) for stat in ("mean", "std")]
    assert len(tkeo_features(np.zeros((2, 500)))) == 2 * 7
