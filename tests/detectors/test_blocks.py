"""Block processing of predict_single_file (ieddet.utils.blocks) on real recordings.

    channel groups   bit-identical outputs to the whole run (every detector normalizes per
                     channel)
    parallel units   n_jobs=2 writes the same outputs as n_jobs=1
    contexts         window scores equal those of the whole-recording preprocessing scored with
                     the statistics of each context, within the tolerance of the padded block
                     preprocessing (CONTEXT_TOLERANCE); Envelope candidates equal those of the
                     whole run
    resume           completed units of an interrupted run are reused, and the partial folder
                     is removed
"""
import copy
import json
import shutil
from pathlib import Path
from typing import Callable

import mne
import numpy as np
import pandas as pd
import pytest

from ieddet.detectors.base import BaseIEDDetector, OutputPaths
from ieddet.utils.blocks import PARTIAL_DIR, BlockSpec
from ieddet.utils.io import load_epoch_scores_npz, load_window_probs_npz

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow

# Context length and padding of the context tests (the subset recordings last 60 s; the CNN, slow
# on CPU, runs on a 32 s recording with shorter contexts). The LightGBM padding covers half the
# 33 s FIR filter of its 0.1 Hz high-pass (16.5 s), as the default block_pad_s (30 s) does
CONTEXT_S: dict[str, float] = {"envelope": 15.0, "lgbm": 15.0, "cnn": 8.0}
PAD_S: dict[str, float] = {"envelope": 10.0, "lgbm": 20.0, "cnn": 10.0}
# Duration and channels of the recordings written for the tests
CROP_S: dict[str, float] = {"envelope": 60.0, "lgbm": 60.0, "cnn": 32.0}
N_CHANNELS: dict[str, int] = {"envelope": 6, "lgbm": 6, "cnn": 3}
WINDOW_DETECTORS: tuple[str, ...] = ("lgbm", "cnn")
# Seconds at the recording start and end left out of the Envelope comparison
EDGE_S: float = 2.0


@pytest.fixture
def recording(subset_recordings: list[Path], load_raw: Callable[..., mne.io.BaseRaw], tmp_path: Path) -> Callable[[str], Path]:
    """Provides a writer of BIDS-named FIF copies of the first subset recording.

    Returns:
        The writer, taking a detector name and returning the path of the copy cropped for that
        detector.
    """
    def _write(name: str) -> Path:
        """Writes the FIF copy of the first subset recording cropped for one detector.

        Args:
            name: Detector name (keys of CROP_S and N_CHANNELS).

        Returns:
            The path of the copy, with its _ieeg.json sidecar.
        """
        source = subset_recordings[0]
        raw = load_raw(source, tmax=CROP_S[name], n_channels=N_CHANNELS[name])
        dst = tmp_path / "bids" / name / "sub-01" / "ieeg" / source.name.replace(".edf", ".fif")
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw.save(dst, fmt="double", verbose="ERROR")
        shutil.copy(source.with_suffix(".json"), dst.with_suffix(".json"))
        return dst
    return _write


def _detector(detector_factories: dict[str, Callable[[], BaseIEDDetector]], name: str, **params) -> BaseIEDDetector:
    """Returns an independent copy of a test detector with the given attributes set.

    Args:
        detector_factories: Detector factories of the conftest.
        name: Detector name.
        **params: Attributes set on the copy.

    Returns:
        The detector.
    """
    detector = copy.deepcopy(detector_factories[name]())
    for key, value in params.items():
        setattr(detector, key, value)
    return detector


def _budget_gb(detector: BaseIEDDetector, n_channels: float, n_samples: int, sfreq: float) -> float:
    """Returns the memory budget in GiB that fits a given number of channels.

    Args:
        detector: Detector whose memory model is used.
        n_channels: Number of channels fitting the budget (fractional values place the budget
            between two channel counts).
        n_samples: Number of input samples.
        sfreq: Sampling frequency in Hz.

    Returns:
        The budget in GiB.
    """
    one = detector.estimate_memory_bytes(1, n_samples, sfreq)
    per_channel = detector.estimate_memory_bytes(2, n_samples, sfreq) - one
    return (one + (n_channels - 1) * per_channel) / 1024 ** 3


def _processing(paths: OutputPaths) -> dict:
    """Returns the processing block of the provenance JSON of a recording.

    Args:
        paths: Output locations of the recording.

    Returns:
        The processing block.
    """
    return json.loads(paths.provenance_json.read_text())["processing"]


def _assert_same_outputs(a: OutputPaths, b: OutputPaths) -> None:
    """Asserts that the thresholded and scored outputs of two runs of one recording are identical.

    Args:
        a: Output locations of the first run.
        b: Output locations of the second run.
    """
    assert json.loads(a.detections_json.read_text()) == json.loads(b.detections_json.read_text())
    pd.testing.assert_frame_equal(pd.read_csv(a.events_tsv, sep="\t"), pd.read_csv(b.events_tsv, sep="\t"))
    pd.testing.assert_frame_equal(pd.read_parquet(a.scores_parquet), pd.read_parquet(b.scores_parquet))
    ea, eb = load_epoch_scores_npz(a.epochs_npz), load_epoch_scores_npz(b.epochs_npz)
    assert ea.channels == eb.channels and ea.duration_s == eb.duration_s
    np.testing.assert_array_equal(ea.score, eb.score)
    np.testing.assert_array_equal(ea.peak_time, eb.peak_time)


@pytest.mark.parametrize("name", ["envelope", "lgbm", "cnn"])
def test_channel_groups_equal_whole_run(name: str, detector_factories, recording, tmp_path: Path) -> None:
    """Checks that scoring in channel groups gives bit-identical outputs to a whole run."""
    path = recording(name)
    whole = _detector(detector_factories, name, max_memory_gb=64.0)
    expected = whole.predict_single_file(path, tmp_path / "whole", scored=True)
    assert expected is not None and _processing(expected)["mode"] == "whole"

    header = mne.io.read_raw(path, preload=False, verbose="ERROR")
    grouped = _detector(detector_factories, name)
    grouped.max_memory_gb = _budget_gb(grouped, 1.5, header.n_times, header.info["sfreq"])
    produced = grouped.predict_single_file(path, tmp_path / "groups", scored=True)
    assert produced is not None
    processing = _processing(produced)
    assert processing["mode"] == "channel_groups" and processing["n_channel_groups"] == N_CHANNELS[name]
    _assert_same_outputs(produced, expected)
    assert not (produced.detections_root / PARTIAL_DIR).exists()


@pytest.mark.parametrize("name", ["envelope", "lgbm"])
def test_parallel_units_equal_serial_units(name: str, detector_factories, recording, tmp_path: Path) -> None:
    """Checks that units scored by two worker processes give the outputs of a serial run."""
    path = recording(name)
    serial = _detector(detector_factories, name, context_s=CONTEXT_S[name], block_pad_s=PAD_S[name], max_memory_gb=8.0)
    expected = serial.predict_single_file(path, tmp_path / "serial", scored=True)
    parallel = _detector(detector_factories, name, context_s=CONTEXT_S[name], block_pad_s=PAD_S[name], max_memory_gb=8.0, n_jobs=2)
    produced = parallel.predict_single_file(path, tmp_path / "parallel", scored=True)
    assert expected is not None and produced is not None
    assert _processing(produced)["mode"] == "contexts" and _processing(produced)["n_jobs"] == 2
    _assert_same_outputs(produced, expected)


def _context_reference(detector: BaseIEDDetector, path: Path) -> dict[str, pd.DataFrame]:
    """Scores the whole-recording preprocessing context by context with the statistics of each context.

    The block runs differ from this reference only by the preprocessing of padded blocks.

    Args:
        detector: Window-score detector with context_s set.
        path: Recording.

    Returns:
        Mapping from channel to its window scores (center_sec, prob).
    """
    header = mne.io.read_raw(path, preload=False, verbose="ERROR")
    plan = detector.plan_processing(header.n_times, float(header.info["sfreq"]), list(header.ch_names))
    assert plan.mode == "contexts" and len(plan.contexts) >= 3
    prep = detector.preprocess(mne.io.read_raw(path, preload=True, verbose="ERROR"), file_path=path)
    frames: dict[str, list[pd.DataFrame]] = {}
    for start, stop in plan.contexts:
        spec = BlockSpec(offset_s=0.0, core_s=(start / plan.sfreq, stop / plan.sfreq))
        for channel, cs in detector.predict_scores(prep, block=spec).channels.items():
            frames.setdefault(channel, []).append(cs.frame())
    return {ch: pd.concat(parts, ignore_index=True) for ch, parts in frames.items()}


# Tolerance of the context runs against the whole-recording preprocessing scored per context, as
# (largest fraction of windows differing by more than 1e-6, largest difference). The padded block
# preprocessing differs from the whole-recording one where a step is global: FFT resampling (about
# 1e-5 of the signal standard deviation) and a filter longer than twice the padding. The CNN
# probabilities move by under 1e-6. LightGBM, a step function of its features, can flip a split, which
# changes one tree of the ensemble: at 250 Hz (resampled) 0.24% of the windows differed by more than
# 1e-6, up to 0.13 (2026-10-14). At its default 1 kHz on the 1 kHz subset nothing is resampled and the
# 20 s padding covers half the 0.1 Hz high-pass filter: every window agrees within 3e-8 (2026-10-28;
# with a 10 s padding 7.9% of the windows differ, up to 0.71).
CONTEXT_TOLERANCE: dict[str, tuple[float, float]] = {"lgbm": (0.01, 0.5), "cnn": (0.0, 1e-5)}


@pytest.mark.parametrize("name", WINDOW_DETECTORS)
def test_contexts_match_the_whole_recording_scored_per_context(name: str, detector_factories, recording, tmp_path: Path) -> None:
    """Checks that context runs reproduce the per-context reference windows within CONTEXT_TOLERANCE."""
    path = recording(name)
    detector = _detector(detector_factories, name, context_s=CONTEXT_S[name], block_pad_s=PAD_S[name], max_memory_gb=8.0)
    produced = detector.predict_single_file(path, tmp_path / "out", scored=True, save_windows=True)
    assert produced is not None and _processing(produced)["mode"] == "contexts"
    windows = load_window_probs_npz(produced.windows_npz)
    reference = _context_reference(detector, path)
    assert list(windows) == list(reference)
    differences = []
    for channel, expected in reference.items():
        got = windows[channel]
        # Same windows (centers from global sample indices) and probabilities within the padding tolerance
        np.testing.assert_array_equal(got["center_sec"].to_numpy(), expected["center_sec"].to_numpy())
        differences.append(np.abs(got["prob"].to_numpy() - expected["prob"].to_numpy()))
    differences = np.concatenate(differences)
    max_fraction, max_difference = CONTEXT_TOLERANCE[name]
    assert np.mean(differences > 1e-6) <= max_fraction
    assert differences.max() <= max_difference


def test_envelope_contexts_match_the_whole_run(detector_factories, recording, tmp_path: Path) -> None:
    """Checks that Envelope context runs give the candidates and events of the whole run away from the edges.
    """
    path = recording("envelope")
    whole = _detector(detector_factories, "envelope", max_memory_gb=64.0)
    expected = whole.predict_single_file(path, tmp_path / "whole", scored=True)
    blocks = _detector(detector_factories, "envelope", context_s=CONTEXT_S["envelope"], block_pad_s=PAD_S["envelope"], max_memory_gb=8.0)
    produced = blocks.predict_single_file(path, tmp_path / "blocks", scored=True)
    assert _processing(produced)["mode"] == "contexts"

    # The Hilbert envelope wraps around the analysed signal: the whole recording in one run, the
    # padded block in the other. Near the recording start and end the two differ by construction
    # (an edge artifact of both, B20); away from them the candidates and ratios agree.
    def interior(frame: pd.DataFrame) -> pd.DataFrame:
        """Keeps the rows at least EDGE_S from the recording start and end, sorted by channel and onset.

        Args:
            frame: Event or candidate table.

        Returns:
            The interior rows with a fresh index.
        """
        keep = frame["onset"].between(EDGE_S, CROP_S["envelope"] - EDGE_S)
        return frame[keep].sort_values(["channel", "onset"]).reset_index(drop=True)

    a = interior(pd.read_parquet(expected.scores_parquet))
    b = interior(pd.read_parquet(produced.scores_parquet))
    pd.testing.assert_frame_equal(a.drop(columns="prob"), b.drop(columns="prob"))
    np.testing.assert_allclose(b["prob"].to_numpy(), a["prob"].to_numpy(), rtol=2e-3)
    events = [interior(pd.read_csv(p.events_tsv, sep="\t")) for p in (expected, produced)]
    pd.testing.assert_frame_equal(events[1], events[0])


def test_interrupted_run_resumes_from_partial_units(detector_factories, recording, tmp_path: Path) -> None:
    """Checks that a rerun reuses the completed units and channel groups of an interrupted run."""
    path = recording("lgbm")
    detector = _detector(detector_factories, "lgbm", context_s=CONTEXT_S["lgbm"], block_pad_s=PAD_S["lgbm"], max_memory_gb=8.0)
    calls: list[str] = []
    original = detector.score_unit

    def failing(file_path, unit, mode, out_path):
        """Scores a unit and raises on the third call, simulating an interruption.

        Args:
            file_path: Source recording.
            unit: Unit to score.
            mode: Processing mode.
            out_path: Destination of the partial file.

        Returns:
            The result of the original score_unit.

        Raises:
            RuntimeError: On the third call.
        """
        calls.append(unit.name)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return original(file_path, unit, mode, out_path)

    detector.score_unit = failing
    assert detector.predict_single_file(path, tmp_path / "out", scored=True) is None
    partial = tmp_path / "out" / "detections" / detector.model_name / PARTIAL_DIR
    done = sorted(p.stem for p in partial.rglob("unit-*.npz"))
    assert done == calls[:2]

    # The rerun has less memory, so a fresh plan would split the channels; it keeps the units of the
    # interrupted run (channel groups do not change the scores) and scores only the missing ones
    calls.clear()
    header = mne.io.read_raw(path, preload=False, verbose="ERROR")
    detector.max_memory_gb = _budget_gb(detector, 2.5, int(30 * header.info["sfreq"]), header.info["sfreq"])
    assert len(detector.plan_processing(header.n_times, header.info["sfreq"], list(header.ch_names)).groups) > 1
    paths = detector.predict_single_file(path, tmp_path / "out", scored=True)
    assert paths is not None and paths.all_exist(scored=True)
    assert set(calls).isdisjoint(done) and len(calls) == _processing(paths)["n_units"] - len(done)
    assert _processing(paths)["n_channel_groups"] == 1
    assert not partial.exists()

    fresh = _detector(detector_factories, "lgbm", context_s=CONTEXT_S["lgbm"], block_pad_s=PAD_S["lgbm"], max_memory_gb=8.0)
    expected = fresh.predict_single_file(path, tmp_path / "fresh", scored=True)
    _assert_same_outputs(paths, expected)
