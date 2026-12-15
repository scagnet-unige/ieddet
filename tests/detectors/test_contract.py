"""Contract every BaseIEDDetector subclass must satisfy, checked on a short real recording.

Adding a detector to detector_factories in conftest.py runs it through all of these tests.
"""
import json

import numpy as np
import pytest

from ieddet.utils.io import load_epoch_scores_npz, load_scored_events, load_window_probs_npz
from ieddet.utils.postprocess import threshold_scored_events
from ieddet.utils.schemas import EventFrame, ScoredEventFrame
from ieddet.utils.scores import n_epochs_for

DETECTORS = ["envelope", "lgbm", "cnn", "cnn_subject_zscore"]
CROP_S = 10.0
N_CHANNELS = 2


@pytest.fixture(params=DETECTORS)
def run_detector(request, detector_factories, subset_recordings, load_raw):
    """Runs preprocess and predict of one detector on a cropped recording.

    Returns:
        The events and the channel names of the cropped recording.
    """
    detector = detector_factories[request.param]()
    path = subset_recordings[0]
    raw = load_raw(path, tmax=CROP_S, n_channels=N_CHANNELS)
    channels = list(raw.ch_names)
    events = detector.predict(detector.preprocess(raw, file_path=path))
    return events, channels


def test_returns_list_of_event_dicts(run_detector) -> None:
    """Checks that predict returns a list of dictionaries with channel, onset and duration."""
    events, _ = run_detector
    assert isinstance(events, list)
    assert all(isinstance(e, dict) for e in events)
    assert all({"channel", "onset", "duration"} <= set(e) for e in events)


def test_events_fit_schema(run_detector) -> None:
    """Checks that the events build an EventFrame without losing rows or onsets."""
    events, _ = run_detector
    df = EventFrame.build(events)
    assert len(df) == len(events)
    assert df["onset"].notna().all()


def test_events_reference_input_channels(run_detector) -> None:
    """Checks that every event lies on a channel of the input recording."""
    events, channels = run_detector
    assert {e["channel"] for e in events} <= set(channels)


def test_onsets_are_seconds_within_recording(run_detector) -> None:
    """Checks that onsets are seconds within the recording and durations are non-negative."""
    # Guards against sample indices or resampled time bases leaking into onsets
    events, _ = run_detector
    assert all(0.0 <= e["onset"] <= CROP_S for e in events)
    assert all(e["duration"] >= 0.0 for e in events)


def test_predict_scores_cover_every_channel(detector_factories, subset_recordings, load_raw) -> None:
    """Checks that predict_scores scores every channel, over the recording duration, with the detector's score kind.
    """
    for name in DETECTORS:
        detector = detector_factories[name]()
        path = subset_recordings[0]
        raw = load_raw(path, tmax=CROP_S, n_channels=N_CHANNELS)
        scores = detector.predict_scores(detector.preprocess(raw, file_path=path))
        assert list(scores.channels) == list(raw.ch_names), name
        assert scores.duration_s == pytest.approx(CROP_S, abs=0.05), name
        assert all(cs.kind == detector.SCORE_KIND and cs.times.size == cs.scores.size > 0 for cs in scores.channels.values()), name
        assert all(((cs.times >= 0.0) & (cs.times <= CROP_S)).all() for cs in scores.channels.values()), name


@pytest.mark.parametrize("name", ["envelope", "lgbm", "cnn"])
def test_candidates_at_floor_reproduce_predict(name: str, detector_factories, subset_recordings, load_raw) -> None:
    """Checks that the candidates at the score floor, thresholded at prob_threshold, reproduce predict."""
    detector = detector_factories[name]()
    if name == "cnn":
        # The seeded random CNN outputs probabilities near 0.5; a mid threshold exercises the filtering
        detector.prob_threshold = 0.5
        detector.score_floor = 0.0
    path = subset_recordings[0]
    raw = load_raw(path, tmax=CROP_S, n_channels=N_CHANNELS)
    expected = EventFrame.build(detector.predict(detector.preprocess(raw.copy(), file_path=path)))

    scores = detector.predict_scores(detector.preprocess(raw, file_path=path))
    floor = detector.scoring_info()["score_floor"]
    scored = ScoredEventFrame.build(detector.candidate_events(scores, floor))
    assert scored["prob"].notna().all() and (scored["prob"] >= floor).all()
    assert len(scored) >= len(expected)

    rebuilt = EventFrame.build(detector.events_at_threshold(scored, detector.prob_threshold).to_dict("records"))
    key = ["channel", "onset"]
    assert rebuilt.sort_values(key).reset_index(drop=True).equals(expected.sort_values(key).reset_index(drop=True))


@pytest.mark.parametrize("name", ["envelope", "lgbm"])
def test_scored_pipeline_writes_and_skips(name: str, detector_factories, subset_recordings, tmp_path) -> None:
    """Checks the scored outputs of predict_single_file and that a rerun skips the recording.

    The detections are the scored events rebuilt at the run threshold, the epoch scores agree with
    their sidecar and the detections, and params.json records the scoring block.
    """
    detector = detector_factories[name]()
    paths = detector.predict_single_file(subset_recordings[0], tmp_path, scored=True)
    assert paths is not None and paths.all_exist(scored=True)
    assert not paths.windows_npz.exists()

    # The thresholded detections are the scored events rebuilt at the run threshold
    scored = load_scored_events(paths.scores_parquet)
    rebuilt = threshold_scored_events(scored, detector.prob_threshold, detector.event_merge_s)
    detections = json.loads(paths.detections_json.read_text())
    expected = {ch: sorted(g["onset"].tolist()) for ch, g in rebuilt.groupby("channel")}
    assert expected == {ch: sorted(e["Onset_S"] for e in evs) for ch, evs in detections.items()}

    # Epoch scores: one row per channel, ceil(duration / epoch_s) columns, consistent with the sidecar
    epochs = load_epoch_scores_npz(paths.epochs_npz)
    sidecar = json.loads(paths.epochs_sidecar.read_text())
    assert epochs.score.shape == (len(epochs.channels), n_epochs_for(epochs.duration_s, detector.epoch_s))
    assert set(detections) <= set(epochs.channels)
    assert sidecar["Run"]["score_name"] == detector.SCORE_NAME == epochs.score_name
    assert sidecar["EpochGrid"]["n_epochs"] == epochs.n_epochs
    # A channel with detections has at least one epoch scoring at or above the threshold
    for ch in detections:
        assert np.nanmax(epochs.score[epochs.channels.index(ch)]) >= detector.prob_threshold - 1e-6

    params = json.loads((paths.detections_root / "params.json").read_text())
    assert params["scoring"]["event_merge_s"] == detector.event_merge_s
    assert params["scoring"]["score_kind"] == detector.SCORE_KIND

    mtime = paths.scores_parquet.stat().st_mtime
    detector.predict_single_file(subset_recordings[0], tmp_path, scored=True)
    assert paths.scores_parquet.stat().st_mtime == mtime


def test_save_windows_writes_window_probabilities(detector_factories, subset_recordings, tmp_path) -> None:
    """Checks that save_windows writes window probabilities consistent with the epoch scores."""
    detector = detector_factories["lgbm"]()
    paths = detector.predict_single_file(subset_recordings[0], tmp_path, scored=True, save_windows=True)
    assert paths is not None and paths.all_exist(scored=True, windows=True)
    windows = load_window_probs_npz(paths.windows_npz)
    epochs = load_epoch_scores_npz(paths.epochs_npz)
    assert set(windows) == set(epochs.channels)
    assert all(len(df) > 0 and df["prob"].between(0.0, 1.0).all() for df in windows.values())
    # The epoch score never exceeds the best window probability of the channel
    for ch, df in windows.items():
        assert np.nanmax(epochs.score[epochs.channels.index(ch)]) <= df["prob"].max() + 1e-6


# The CNN is excluded because untrained inference on a full 60 s file is slow on CPU
@pytest.mark.parametrize("name", ["envelope", "lgbm"])
def test_full_pipeline_writes_outputs(name: str, detector_factories, subset_recordings, tmp_path) -> None:
    """Checks that an unscored predict_single_file writes every thresholded output."""
    paths = detector_factories[name]().predict_single_file(subset_recordings[0], tmp_path)
    assert paths is not None and paths.all_exist()
