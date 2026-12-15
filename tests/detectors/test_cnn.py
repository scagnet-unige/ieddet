"""Tests of CNNResNetDetector: network, preprocessing, time-frequency transforms and weights (inference only)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from ieddet.detectors.cnn import CNNResNetDetector, build_resnet18_scalogram, window_probabilities


@pytest.fixture(scope="module")
def cnn() -> CNNResNetDetector:
    """Returns a randomly initialized CNN detector on CPU (seeded)."""
    torch.manual_seed(0)
    return CNNResNetDetector(model_name="CNN_test", device="cpu")


def test_model_outputs_one_logit_per_window(cnn: CNNResNetDetector) -> None:
    """Checks that the network outputs one logit per window."""
    x = torch.randn(3, 1, 40, int(cnn.window_s * 250.0))
    with torch.no_grad():
        assert cnn.model(x).shape == (3, 1)


def test_preprocess_resamples_to_twice_and_a_half_fmax(cnn: CNNResNetDetector, subset_recordings, load_raw) -> None:
    """Checks that preprocess resamples to 2.5 * fmax."""
    path = subset_recordings[0]
    preprocessed = cnn.preprocess(load_raw(path, tmax=5.0, n_channels=1), file_path=path)
    assert preprocessed.info["sfreq"] == pytest.approx(cnn.fmax * 2.5)


@pytest.mark.parametrize("tf_mode", ["cwt", "superlets"])
def test_time_frequency_shape(tf_mode: str, subset_recordings, load_raw) -> None:
    """Checks the scalogram shape and frequency range of both TF techniques."""
    detector = CNNResNetDetector(model_name="tf", device="cpu", tf_mode=tf_mode)
    path = subset_recordings[0]
    raw = detector.preprocess(load_raw(path, tmax=4.0, n_channels=1), file_path=path)
    signal = raw.get_data()[0]
    spec, freqs = detector._extract_tf(signal, raw.info["sfreq"])

    assert spec.shape == (len(freqs), len(signal))
    assert freqs.min() >= detector.fmin - 1e-6 and freqs.max() <= detector.fmax + 1e-6
    # Short signals map several CWT scales to the same frequency bin, so only monotonicity holds
    assert np.all(np.diff(freqs) >= 0)


@pytest.mark.parametrize("cwt_nv, n_rows", [(32, 206), (8, 54)])
def test_cwt_row_count_follows_voices_per_octave(cwt_nv: int, n_rows: int, subset_recordings, load_raw) -> None:
    """Checks that the CWT row count over 1-100 Hz follows cwt_nv (206 rows at 32 voices, 54 at 8)."""
    detector = CNNResNetDetector(model_name="tf", device="cpu", tf_mode="cwt", cwt_nv=cwt_nv)
    path = subset_recordings[0]
    raw = detector.preprocess(load_raw(path, tmax=30.0, n_channels=1), file_path=path)
    spec, freqs = detector._extract_tf(raw.get_data()[0], raw.info["sfreq"])

    assert spec.shape[0] == len(freqs) == n_rows
    assert detector.get_params()["cwt_nv"] == cwt_nv


def test_train_is_refused(tmp_path: Path) -> None:
    """Checks that in-process training is refused with a pointer to the trainer."""
    with pytest.raises(NotImplementedError, match="ieddet-train cnn"):
        CNNResNetDetector(model_name="CNN_train", device="cpu").train(tmp_path)


def _save_seeded_weights(path: Path, seed: int) -> dict[str, torch.Tensor]:
    """Saves seeded random ResNet weights.

    Args:
        path: Destination .pth file.
        seed: Torch seed.

    Returns:
        The saved state dict.
    """
    torch.manual_seed(seed)
    state_dict = build_resnet18_scalogram().state_dict()
    torch.save(state_dict, path)
    return state_dict


def _assert_weights_equal(detector: CNNResNetDetector, expected: dict[str, torch.Tensor]) -> None:
    """Asserts that a detector holds the expected weights.

    Args:
        detector: CNN detector.
        expected: Expected state dict.
    """
    loaded = detector.model.state_dict()
    assert all(torch.equal(loaded[key], expected[key]) for key in expected)


def test_predict_without_weights_raises(subset_recordings, load_raw) -> None:
    """Checks that predict and predict_scores raise without weights."""
    detector = CNNResNetDetector(model_name="CNN_untrained", device="cpu")
    path = subset_recordings[0]
    preprocessed = detector.preprocess(load_raw(path, tmax=5.0, n_channels=1), file_path=path)

    assert detector.weights_path is None
    with pytest.raises(RuntimeError, match="no trained weights"):
        detector.predict(preprocessed)
    with pytest.raises(RuntimeError, match="no trained weights"):
        detector.predict_scores(preprocessed)


def test_loads_bench_fold_checkpoint(tmp_path: Path) -> None:
    """Checks that a folder with model.pth (cnn_bench fold layout) is loaded, other files ignored."""
    expected = _save_seeded_weights(tmp_path / "model.pth", seed=1)
    _save_seeded_weights(tmp_path / "best_cnn_CNN_bench.pth", seed=2)
    detector = CNNResNetDetector(model_name="CNN_bench", device="cpu", checkpoint_dir=tmp_path)

    assert detector.weights_path == tmp_path / "model.pth"
    _assert_weights_equal(detector, expected)


def test_loads_checkpoint_file_path(tmp_path: Path) -> None:
    """Checks that checkpoint_dir may be a .pth file, recorded as weights_path."""
    weights_file = tmp_path / "fold_3.pth"
    expected = _save_seeded_weights(weights_file, seed=3)
    detector = CNNResNetDetector(model_name="CNN_file", device="cpu", checkpoint_dir=weights_file)

    assert detector.weights_path == weights_file
    assert detector.get_params()["weights_path"] == weights_file.as_posix()
    _assert_weights_equal(detector, expected)


def test_unfold_inference_equals_copy_inference() -> None:
    """Checks that the unfold-view inference equals inference on copied windows, also on an offset window range.
    """
    torch.manual_seed(5)
    model = build_resnet18_scalogram().eval()
    spec = np.random.default_rng(0).random((40, 1000))
    fs, window_s, overlap, device = 250.0, 0.5, 0.8, torch.device("cpu")
    centers, probs = window_probabilities([model], spec, fs, window_s, overlap, 16, device)

    # Reference: every window copied into one batch, as the detector did before the unfold views
    win = int(window_s * fs)
    step = max(1, int(win * (1.0 - overlap)))
    starts = list(range(0, spec.shape[1] - win + 1, step))
    x = torch.tensor(np.stack([spec[:, s:s + win] for s in starts])[:, None].astype(np.float32))
    with torch.no_grad():
        expected = torch.sigmoid(model(x).view(-1)).numpy()
    np.testing.assert_allclose(probs, expected, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(centers, np.array([s / fs + window_s / 2.0 for s in starts]))

    # A window range with an index offset scores the same windows, timed by their global index
    part_centers, part_probs = window_probabilities([model], spec, fs, window_s, overlap, 16, device, first=3, last=10, index_offset=100)
    np.testing.assert_allclose(part_probs, probs[3:10], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(part_centers, (np.arange(3, 10) + 100) * step / fs + window_s / 2.0)


def test_mismatched_checkpoint_raises(tmp_path: Path) -> None:
    """Checks that a checkpoint of another architecture raises at construction."""
    state_dict = build_resnet18_scalogram().state_dict()
    state_dict["fc.weight"] = torch.zeros(2, state_dict["fc.weight"].shape[1])
    torch.save(state_dict, tmp_path / "model.pth")

    with pytest.raises(RuntimeError, match="size mismatch"):
        CNNResNetDetector(model_name="CNN_bad", device="cpu", checkpoint_dir=tmp_path)
