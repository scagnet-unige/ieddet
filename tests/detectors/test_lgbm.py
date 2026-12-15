"""Tests of LGBMDetector and its training dataset on the annotated subset.

Training writes and reloads the booster, uses the configured features and is reproducible; the
training windows respect the negative channel mode, the safe margin, the ratio, the dataset cache
and the channel mask. The preprocessing is that of Falach et al. by default (1 kHz, 0.1-500 Hz),
a model refuses recordings sampled below its rate, and a booster must use exactly the computed
features.
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.lgbm_features import build_lgbm_subject_dataset, load_feature_lists
from ieddet.utils.paths import resolve_features_yaml
from ieddet.utils.prep import SourceRateError
from tests.helpers import match_recall

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow

# Training-set recall measured on the subset at 1 kHz with overlap 0.8 is 0.94 to 1.00 (2026-10-28); this only
# guards against regressions
MIN_TRAIN_RECALL = 0.7


def test_training_writes_checkpoint(trained_lgbm: LGBMDetector) -> None:
    """Checks that training writes best_<model_name>.txt and loads the booster."""
    checkpoint = trained_lgbm.checkpoint_dir / f"best_{trained_lgbm.model_name}.txt"
    assert checkpoint.exists()
    assert trained_lgbm.model is not None


def test_uses_configured_feature_set(trained_lgbm: LGBMDetector) -> None:
    """Checks that the booster uses the 14 configured features, the TKEO band 5 and the channel features included.
    """
    assert trained_lgbm.model.feature_name() == trained_lgbm.target_features
    assert len(trained_lgbm.target_features) == 14
    assert {"chan_ptp", "chan_kurt", "teager_kaiser_energy_5_mean"} <= set(trained_lgbm.model.feature_name())


def test_defaults_are_the_falach_preprocessing() -> None:
    """Checks that the default preprocessing is 1 kHz and 0.1-500 Hz with the 14 features of Falach et al."""
    params = LGBMDetector(model_name="LGBM_defaults").get_params()
    assert (params["target_fs"], params["band_low"], params["band_hi"]) == (1000.0, 0.1, 500.0)
    assert params["feat_list_key"] == "lgbm_features_falach"


def _synthetic_raw(sfreq: float, seconds: float = 40.0) -> mne.io.RawArray:
    """Builds a two-channel recording of white noise in volts.

    Args:
        sfreq: Sampling frequency in Hz.
        seconds: Duration in seconds (longer than the 33 s filter of the 0.1 Hz high-pass).

    Returns:
        The recording.
    """
    data = np.random.default_rng(0).normal(scale=50e-6, size=(2, int(seconds * sfreq)))
    return mne.io.RawArray(data, mne.create_info(["A1-A2", "B1-B2"], sfreq, "seeg"), verbose="ERROR")


@pytest.mark.parametrize("sfreq", [1000.0, 2000.0])
def test_sources_at_or_above_1khz_give_1khz(sfreq: float) -> None:
    """Checks that 1 kHz and 2 kHz sources are preprocessed to 1 kHz with the 0.1 Hz high-pass and a 450 Hz low-pass."""
    detector = LGBMDetector(model_name="LGBM_rate")
    prep = detector.preprocess(_synthetic_raw(sfreq))
    assert prep.info["sfreq"] == detector.scoring_fs(sfreq) == 1000.0
    assert (prep.info["highpass"], prep.info["lowpass"]) == pytest.approx((0.1, 450.0))


@pytest.mark.parametrize("target_fs, feat_list_key, n_features", [
    (1000.0, "lgbm_features_falach", 14), (500.0, "lgbm_features_500hz", 12),
])
def test_feature_lists_are_computable_at_their_rates(target_fs: float, feat_list_key: str, n_features: int) -> None:
    """Checks that the 1 kHz model computes its 14 features and the 500 Hz model its 12, from a 1 kHz source, without warning."""
    detector = LGBMDetector(model_name="LGBM_rate", target_fs=target_fs, feat_list_key=feat_list_key)
    prep = detector.preprocess(_synthetic_raw(1000.0))
    assert prep.info["sfreq"] == target_fs and prep.info["lowpass"] == pytest.approx(0.45 * target_fs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        features = detector.window_features(prep)
    assert list(features.features.columns) == detector.target_features
    assert len(detector.target_features) == n_features
    # 80% overlap of 0.25 s windows: a step of 0.05 s at both rates
    np.testing.assert_allclose(np.diff(features.center_sec), 0.05)


def test_source_below_the_model_rate_is_refused(bids_subset, tmp_path) -> None:
    """Checks that a 500 Hz source is refused by the 1 kHz model, and a 1 kHz source by a 2 kHz model in training."""
    detector = LGBMDetector(model_name="LGBM_rate")
    with pytest.raises(SourceRateError, match="500 Hz"):
        detector.scoring_fs(500.0)
    with pytest.raises(SourceRateError, match="500 Hz"):
        detector.preprocess(_synthetic_raw(500.0))
    # Within the relative tolerance of 1e-3 the source is accepted at its own rate
    assert detector.scoring_fs(999.5) == 999.5
    with pytest.raises(SourceRateError, match="sub-01"):
        build_lgbm_subject_dataset("01", bids_subset, res_freq=2000.0)
    # Training stops instead of skipping the subject
    with pytest.raises(SourceRateError):
        LGBMDetector(model_name="LGBM_rate", target_fs=2000.0, checkpoint_dir=tmp_path).train(bids_subset, subjects=["01"])
    assert not list(tmp_path.iterdir())


def test_refused_recording_is_listed_as_failed(trained_lgbm: LGBMDetector, bids_subset, tmp_path, capsys) -> None:
    """Checks that predict_dataset lists a recording below the model rate as failed, with the message and no output."""
    detector = LGBMDetector(model_name="LGBM_rate", target_fs=2000.0, checkpoint_dir=trained_lgbm.checkpoint_dir / "best_LGBM_test.txt")
    summary = detector.predict_dataset(bids_subset, tmp_path, subjects=["sub-01"])
    assert len(summary["failed"]) == 1 and not summary["processed"]
    captured = capsys.readouterr()
    assert "below the 2000 Hz of the model" in captured.out and "Traceback" not in captured.out + captured.err
    assert not list((tmp_path / "detections" / "LGBM_rate").glob("*_detections.json"))


def test_booster_with_other_features_is_refused(trained_lgbm: LGBMDetector, subset_recordings, load_raw) -> None:
    """Checks that a booster using fewer features than computed (as one trained at 500 Hz) is refused."""
    names = load_feature_lists("lgbm_features_500hz")[0]
    rng = np.random.default_rng(0)
    data = lgb.Dataset(pd.DataFrame(rng.normal(size=(200, len(names))), columns=names), label=rng.integers(0, 2, 200))
    small = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, data, num_boost_round=2)
    path = subset_recordings[0]
    features = trained_lgbm.window_features(trained_lgbm.preprocess(load_raw(path, tmax=20.0), file_path=path))
    with pytest.raises(ValueError, match="not used by the booster"):
        trained_lgbm.scores_from_features(features, booster=small)


def test_target_features_come_from_yaml(trained_lgbm: LGBMDetector) -> None:
    """Checks that the target features are the list of feat_list_key in the features YAML."""
    with open(resolve_features_yaml(trained_lgbm.features_yaml_path)) as stream:
        assert trained_lgbm.target_features == yaml.safe_load(stream)[trained_lgbm.feat_list_key]


def test_checkpoint_reload_reproduces_predictions(trained_lgbm: LGBMDetector, subset_recordings, load_raw) -> None:
    """Checks that a detector reloaded from the checkpoint gives the same predictions."""
    reloaded = LGBMDetector(model_name=trained_lgbm.model_name, checkpoint_dir=trained_lgbm.checkpoint_dir)
    path = subset_recordings[0]
    original = trained_lgbm.predict(trained_lgbm.preprocess(load_raw(path, tmax=20.0), file_path=path))
    restored = reloaded.predict(reloaded.preprocess(load_raw(path, tmax=20.0), file_path=path))
    assert original == restored


def test_predict_without_model_raises(subset_recordings, load_raw, tmp_path) -> None:
    """Checks that predicting without a booster raises ValueError."""
    detector = LGBMDetector(model_name="untrained", checkpoint_dir=tmp_path)
    path = subset_recordings[0]
    with pytest.raises(ValueError, match="Model not loaded"):
        detector.predict(detector.preprocess(load_raw(path, tmax=5.0), file_path=path))


def test_shared_features_serve_every_booster(trained_lgbm: LGBMDetector, bids_subset, subset_recordings, load_raw, tmp_path) -> None:
    """Checks that window features computed once give, with any booster, the scores of that booster's detector."""
    other = _train(bids_subset, tmp_path / "other", 6)
    path = subset_recordings[0]
    prep = trained_lgbm.preprocess(load_raw(path, tmax=20.0), file_path=path)
    features = trained_lgbm.window_features(prep)
    assert features.features.shape[0] == len(features.channels) * features.center_sec.size
    for detector in (trained_lgbm, other):
        shared = trained_lgbm.scores_from_features(features, booster=detector.model)
        own = detector.predict_scores(prep)
        assert list(shared.channels) == list(own.channels)
        for channel, cs in own.channels.items():
            np.testing.assert_array_equal(shared.channels[channel].times, cs.times)
            np.testing.assert_array_equal(shared.channels[channel].scores, cs.scores)
            np.testing.assert_array_equal(shared.channels[channel].signal, cs.signal)
    first = next(iter(own.channels))
    assert not np.array_equal(
        trained_lgbm.predict_scores(prep).channels[first].scores, other.predict_scores(prep).channels[first].scores
    )


def test_predictions_respect_nms_distance(trained_lgbm: LGBMDetector, subset_recordings, load_raw) -> None:
    """Checks that kept peaks are spaced by the NMS distance, up to the half-window shift of peak alignment.
    """
    detector = LGBMDetector(
        model_name=trained_lgbm.model_name, checkpoint_dir=trained_lgbm.checkpoint_dir, prob_threshold=0.0
    )
    path = subset_recordings[0]
    events = detector.predict(detector.preprocess(load_raw(path, tmax=20.0), file_path=path))
    assert events
    for channel in {e["channel"] for e in events}:
        onsets = np.sort([e["onset"] for e in events if e["channel"] == channel])
        # Kept peaks are spaced by the NMS distance up to the half-window shift of peak alignment
        assert np.all(np.diff(onsets) > detector.nms_min_distance_s - detector.window_s)


def test_jittered_positives_keep_count_and_length(bids_subset) -> None:
    """Checks that jitter moves the positive windows within jitter_s without changing their count or columns.
    """
    subject = "01"
    x_plain, y_plain = build_lgbm_subject_dataset(subject, bids_subset)
    x_jitter, y_jitter = build_lgbm_subject_dataset(subject, bids_subset, jitter_s=0.025)
    assert (y_jitter == 1).sum() == (y_plain == 1).sum()
    assert list(x_jitter.columns) == list(x_plain.columns)
    shift = x_jitter.loc[y_jitter == 1, "onset_sec"].to_numpy() - x_plain.loc[y_plain == 1, "onset_sec"].to_numpy()
    assert np.all(np.abs(shift) <= 0.025 + 1 / 1000.0)
    assert np.any(shift != 0)


def _train(bids_subset, directory, random_state: int) -> LGBMDetector:
    """Trains an LGBM detector on the subset.

    Args:
        bids_subset: Root of the subset.
        directory: Checkpoint folder.
        random_state: Seed of the training.

    Returns:
        The trained detector.
    """
    detector = LGBMDetector(model_name="LGBM_seed", checkpoint_dir=directory, random_state=random_state)
    detector.train(bids_subset)
    return detector


def test_training_is_reproducible(bids_subset, tmp_path) -> None:
    """Checks that two trainings with the same seed give the same booster and predictions."""
    first = _train(bids_subset, tmp_path / "a", 5)
    second = _train(bids_subset, tmp_path / "b", 5)
    assert first.model.model_to_string() == second.model.model_to_string()
    features = pd.DataFrame(np.random.default_rng(0).normal(size=(50, len(first.model.feature_name()))), columns=first.model.feature_name())
    np.testing.assert_array_equal(first.model.predict(features), second.model.predict(features))


def test_different_seeds_differ(bids_subset, tmp_path) -> None:
    """Checks that trainings with different seeds give different boosters."""
    first = _train(bids_subset, tmp_path / "a", 5)
    second = _train(bids_subset, tmp_path / "b", 6)
    assert first.model.model_to_string() != second.model.model_to_string()


def test_seed_is_a_recorded_parameter() -> None:
    """Checks that random_state is reported by get_params."""
    assert LGBMDetector(model_name="LGBM_seed", random_state=11).get_params()["random_state"] == 11


def test_dataset_is_reproducible_and_independent_of_other_subjects(bids_subset) -> None:
    """Checks that the dataset of a subject is reproducible and does not depend on other subjects built before.
    """
    first_x, first_y = build_lgbm_subject_dataset("05", bids_subset, jitter_s=0.025, random_state=2)
    build_lgbm_subject_dataset("01", bids_subset, jitter_s=0.025, random_state=2)
    second_x, second_y = build_lgbm_subject_dataset("05", bids_subset, jitter_s=0.025, random_state=2)
    pd.testing.assert_frame_equal(first_x, second_x)
    np.testing.assert_array_equal(first_y, second_y)


def test_training_set_recall(trained_lgbm: LGBMDetector, subset_recordings, subset_annotations, load_raw) -> None:
    """Checks that the training-set recall stays above MIN_TRAIN_RECALL."""
    path = subset_recordings[0]
    subject = path.name.split("_")[0]
    events = trained_lgbm.predict(trained_lgbm.preprocess(load_raw(path), file_path=path))
    assert match_recall(events, subset_annotations[subject]) >= MIN_TRAIN_RECALL


def test_negatives_include_unannotated_channels(bids_subset, subset_annotations) -> None:
    """Checks the 'all' negative mode: identical positives, negatives on unannotated channels, even split."""
    # sub-17 of the subset has 64 channels, 18 of them annotated
    subject = "17"
    annotated_x, annotated_y = build_lgbm_subject_dataset(subject, bids_subset)
    all_x, all_y = build_lgbm_subject_dataset(subject, bids_subset, negative_channels="all")
    annotated_channels = set(subset_annotations[f"sub-{subject}"])

    # Positive windows are identical without jitter (in recording rather than annotation channel order)
    def positives(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Returns the positive rows sorted by channel and onset.

        Args:
            x: Feature table.
            y: Labels.

        Returns:
            The positive rows with a fresh index.
        """
        return x[y == 1].sort_values(["chan_name", "onset_sec"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(positives(annotated_x, annotated_y), positives(all_x, all_y))
    assert set(annotated_x.loc[annotated_y == 0, "chan_name"]) <= annotated_channels
    negative_channels = set(all_x.loc[all_y == 0, "chan_name"])
    assert negative_channels - annotated_channels

    # The recording total is kept and split evenly over the channels
    n_pos = int((all_y == 1).sum())
    per_channel = all_x.loc[all_y == 0, "chan_name"].value_counts()
    assert per_channel.sum() <= n_pos
    unannotated = per_channel[~per_channel.index.isin(annotated_channels)]
    assert unannotated.max() - unannotated.min() <= 1


def test_negative_channel_mode_is_validated(bids_subset) -> None:
    """Checks that an unknown negative_channels raises in the builder and the detector, and that 'all' is recorded.
    """
    with pytest.raises(ValueError, match="negative_channels"):
        build_lgbm_subject_dataset("01", bids_subset, negative_channels="none")
    with pytest.raises(ValueError, match="negative_channels"):
        LGBMDetector(model_name="LGBM_bad", negative_channels="none")
    assert LGBMDetector(model_name="LGBM_all", negative_channels="all").get_params()["negative_channels"] == "all"


@pytest.mark.parametrize("negative_channels", ["annotated", "all"])
def test_negatives_respect_safe_margin(bids_subset, subset_annotations, negative_channels: str) -> None:
    """Checks that every negative window center lies at least safe_margin_s from the onsets of its channel."""
    window_s, safe_margin_s, fs = 0.25, 2.0, 1000.0
    for subject in ("01", "05", "17"):
        x, y = build_lgbm_subject_dataset(
            subject, bids_subset, window_s=window_s, safe_margin_s=safe_margin_s, negative_channels=negative_channels
        )
        annotations = subset_annotations[f"sub-{subject}"]
        negatives = x[y == 0]
        assert len(negatives)
        for chan, onset_sec in zip(negatives["chan_name"], negatives["onset_sec"]):
            onsets = np.asarray(annotations.get(chan, []))
            if onsets.size:
                # The window center lies half a window after its start, up to one sample of rounding
                assert np.min(np.abs(onset_sec + window_s / 2 - onsets)) >= safe_margin_s - 1 / fs


def test_dataset_cache_gives_identical_model(bids_subset, tmp_path) -> None:
    """Checks that the dataset cache gives the same boosters and training counts as uncached training."""
    subjects = ["01", "05", "17"]
    plain = LGBMDetector(model_name="LGBM_cache", checkpoint_dir=tmp_path / "plain", negative_channels="all")
    plain.train(bids_subset, subjects=subjects)
    cache: dict = {}
    filling = LGBMDetector(model_name="LGBM_cache", checkpoint_dir=tmp_path / "filling", negative_channels="all")
    filling.train(bids_subset, subjects=subjects, dataset_cache=cache)
    assert len(cache) == len(subjects)
    reusing = LGBMDetector(model_name="LGBM_cache", checkpoint_dir=tmp_path / "reusing", negative_channels="all")
    reusing.train(bids_subset, subjects=subjects[:2], dataset_cache=cache)
    reference = LGBMDetector(model_name="LGBM_cache", checkpoint_dir=tmp_path / "reference", negative_channels="all")
    reference.train(bids_subset, subjects=subjects[:2])
    assert filling.model.model_to_string() == plain.model.model_to_string()
    assert reusing.model.model_to_string() == reference.model.model_to_string()
    assert len(cache) == len(subjects)
    assert filling.train_counts == plain.train_counts
    assert "train_counts" not in plain.get_params()


def test_dataset_cache_separates_parameters(bids_subset, tmp_path) -> None:
    """Checks that the dataset cache keys datasets by the builder parameters (here neg_pos_ratio)."""
    cache: dict = {}
    for ratio in (1.0, 2.0):
        detector = LGBMDetector(model_name="LGBM_cache", checkpoint_dir=tmp_path / str(ratio), negative_channels="all", neg_pos_ratio=ratio)
        detector.train(bids_subset, subjects=["01"], dataset_cache=cache)
        assert detector.train_counts["negative"] == int(detector.train_counts["positive"] * ratio)
    assert len(cache) == 2


@pytest.mark.parametrize("ratio", [0.5, 4.0])
def test_neg_pos_ratio_scales_negatives_all(bids_subset, ratio: float) -> None:
    """Checks that neg_pos_ratio sets the number of negatives in the 'all' mode."""
    for subject in ("01", "17"):
        _, y = build_lgbm_subject_dataset(subject, bids_subset, neg_pos_ratio=ratio, negative_channels="all")
        n_pos = int((y == 1).sum())
        assert int((y == 0).sum()) == int(n_pos * ratio)


@pytest.fixture
def sub05_mask(subset_annotations, tmp_path) -> tuple[Path, set[str]]:
    """Writes a mask listing sub-05 only, keeping its annotated channels except the first one.

    Returns:
        The mask path and the kept channels.
    """
    kept = sorted(subset_annotations["sub-05"])[1:]
    table = pd.DataFrame({
        "recording": "sub-05_task-sleep", "subject": "sub-05", "channel": kept, "institution": "test", "reason": "annotated"
    })
    path = tmp_path / "mask.tsv"
    table.to_csv(path, sep="\t", index=False)
    return path, set(kept)


def _positives(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Returns the positive rows of a feature table, sorted by channel and onset.

    Args:
        x: Feature table.
        y: Labels.

    Returns:
        The positive rows with a fresh index.
    """
    return x[y == 1].sort_values(["chan_name", "onset_sec"]).reset_index(drop=True)


@pytest.mark.parametrize("negative_channels", ["annotated", "all"])
def test_channel_mask_restricts_training_windows(bids_subset, sub05_mask, negative_channels: str) -> None:
    """Checks that the mask restricts both window classes to the kept channels without changing the positives there.
    """
    mask_path, kept = sub05_mask
    plain_x, plain_y = build_lgbm_subject_dataset("05", bids_subset, negative_channels=negative_channels)
    masked_x, masked_y = build_lgbm_subject_dataset("05", bids_subset, negative_channels=negative_channels, channel_mask=mask_path)
    assert set(masked_x["chan_name"]) == kept
    # Positive windows and their features on the kept channels are those of the unmasked dataset
    plain_pos = _positives(plain_x, plain_y)
    pd.testing.assert_frame_equal(_positives(masked_x, masked_y), plain_pos[plain_pos["chan_name"].isin(kept)].reset_index(drop=True))
    if negative_channels == "all":
        n_pos = int((masked_y == 1).sum())
        assert int((masked_y == 0).sum()) == n_pos
        per_channel = masked_x.loc[masked_y == 0, "chan_name"].value_counts()
        assert per_channel.max() - per_channel.min() <= 1


def test_channel_mask_leaves_unlisted_recordings_unchanged(bids_subset, sub05_mask) -> None:
    """Checks that a recording absent from the mask gives the unmasked dataset."""
    mask_path, _ = sub05_mask
    for mode in ("annotated", "all"):
        plain_x, plain_y = build_lgbm_subject_dataset("17", bids_subset, negative_channels=mode)
        masked_x, masked_y = build_lgbm_subject_dataset("17", bids_subset, negative_channels=mode, channel_mask=mask_path)
        pd.testing.assert_frame_equal(plain_x, masked_x)
        np.testing.assert_array_equal(plain_y, masked_y)


def test_channel_mask_is_a_parameter_and_a_cache_key(bids_subset, sub05_mask, tmp_path) -> None:
    """Checks that channel_mask is reported by get_params and separates dataset cache entries."""
    mask_path, _ = sub05_mask
    assert LGBMDetector(model_name="LGBM_mask").get_params()["channel_mask"] is None
    assert LGBMDetector(model_name="LGBM_mask", channel_mask=str(mask_path)).get_params()["channel_mask"] == str(mask_path)
    cache: dict = {}
    for name, mask in (("plain", None), ("masked", mask_path)):
        detector = LGBMDetector(model_name="LGBM_mask", checkpoint_dir=tmp_path / name, negative_channels="all", channel_mask=mask)
        detector.train(bids_subset, subjects=["05"], dataset_cache=cache)
    assert len(cache) == 2


def test_missing_channel_mask_raises_at_construction(tmp_path) -> None:
    """Checks that a missing mask file raises FileNotFoundError at construction."""
    with pytest.raises(FileNotFoundError, match="Channel mask"):
        LGBMDetector(model_name="LGBM_mask", channel_mask=tmp_path / "absent.tsv")
