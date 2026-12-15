"""Tests of the long-recording pipeline (ieddet.utils.blocks) and BaseIEDDetector.plan_processing.

Covers block planning, partial files, merged scores, memory estimates and the processing plan.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ieddet.detectors.cnn import CNNResNetDetector
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.blocks import (
    PLAN_FILE,
    BlockSpec,
    MergedScores,
    channel_groups,
    memory_budget_bytes,
    plan_contexts,
    prepare_partials,
    read_range,
    read_unit_channel,
    remove_partials,
    window_grid_samples,
    write_unit_scores,
)
from ieddet.utils.prep import SourceRateError
from ieddet.utils.scores import ChannelScores


def test_single_context_below_twice_the_context_length() -> None:
    """Checks that recordings shorter than 2 * context_s, or context_s None, give one context."""
    sfreq = 1000.0
    assert plan_contexts(int(359.9 * sfreq), sfreq, 180.0, 48) == [(0, 359900)]
    assert plan_contexts(int(3600 * sfreq), sfreq, None, 48) == [(0, 3600000)]


def test_last_context_absorbs_the_remainder() -> None:
    """Checks that the last context absorbs the remainder."""
    contexts = plan_contexts(400000, 1000.0, 180.0, 48)
    assert contexts == [(0, 180000), (180000, 400000)]
    contexts = plan_contexts(1000000, 1000.0, 180.0, 48)
    assert [b - a for a, b in contexts] == [180000] * 4 + [280000]


@pytest.mark.parametrize("sfreq, grid", [(1000.0, 48), (512.0, 3072), (512.0, 6144), (1000.0, 999)])
def test_context_boundaries_lie_on_the_grid(sfreq: float, grid: int) -> None:
    """Checks that context boundaries lie on the grid and contexts tile the recording."""
    contexts = plan_contexts(int(8 * 3600 * sfreq), sfreq, 180.0, grid)
    assert all(start % grid == 0 for start, _ in contexts)
    assert contexts[0][0] == 0 and contexts[-1][1] == int(8 * 3600 * sfreq)
    assert all(a[1] == b[0] for a, b in zip(contexts[:-1], contexts[1:]))
    assert all(abs((b - a) / sfreq - 180.0) <= grid / sfreq for a, b in contexts[:-1])


def test_window_grid_keeps_resampled_and_window_grids_aligned() -> None:
    """Checks that the block grid keeps resampled samples and window steps aligned."""
    # LGBM: 0.25 s windows at 250 Hz, step 12 samples; CNN: 0.5 s windows, step 24 samples
    assert window_grid_samples(1000.0, 250.0, 12) == 48
    assert window_grid_samples(512.0, 250.0, 12) == 3072
    assert window_grid_samples(512.0, 250.0, 24) == 6144
    assert window_grid_samples(250.0, 250.0, 12) == 12
    for sfreq, step in ((1000.0, 12), (512.0, 12), (512.0, 24)):
        grid = window_grid_samples(sfreq, 250.0, step)
        out = grid * 250.0 / sfreq
        assert out == int(out) and int(out) % step == 0


def test_detector_grids_follow_their_window_steps() -> None:
    """Checks the block grids of the three detectors and the refusal of a source slower than the LGBM model."""
    # LGBM at 250 Hz: 0.25 s windows of 62 samples, step 12 samples (resampling grid)
    assert LGBMDetector(model_name="g", target_fs=250.0).block_grid_samples(1000.0) == 48
    assert LGBMDetector(model_name="g", target_fs=250.0).block_grid_samples(512.0) == 3072
    # LGBM at the default 1 kHz: windows of 250 samples, step 50 samples (not the 49 of int(250 * (1.0 - 0.8)))
    assert LGBMDetector(model_name="g").window_step_samples(250) == 50
    assert LGBMDetector(model_name="g", target_fs=500.0).window_step_samples(125) == 25
    assert LGBMDetector(model_name="g", target_fs=250.0).window_step_samples(62) == 12
    assert LGBMDetector(model_name="g").block_grid_samples(1000.0) == 50
    assert LGBMDetector(model_name="g").block_grid_samples(1024.0) == window_grid_samples(1024.0, 1000.0, 50) == 256
    with pytest.raises(SourceRateError, match="512 Hz"):
        LGBMDetector(model_name="g").block_grid_samples(512.0)
    cnn = CNNResNetDetector(model_name="g", device="cpu")
    assert cnn.block_grid_samples(1000.0) == window_grid_samples(1000.0, 250.0, max(1, int(125 * (1.0 - 0.8))))
    env = EnvelopeDetector(model_name="g")
    assert env.block_grid_samples(1000.0) == int(int(5.0 * 1000.0) * (1.0 - 0.8))


def test_read_range_pads_and_clips_at_the_edges() -> None:
    """Checks the padded read range, clipped at the edges with a start on the grid."""
    assert read_range((0, 1000), 5000, 300, 48) == (0, 1300)
    assert read_range((2400, 3600), 5000, 300, 48) == (2064, 3900)
    assert read_range((4032, 5000), 5000, 300, 48) == (3696, 5000)


def test_channel_groups_are_contiguous_and_balanced() -> None:
    """Checks that channel groups are contiguous and differ in size by at most one."""
    channels = [f"c{i}" for i in range(10)]
    groups = channel_groups(channels, 4)
    assert [len(g) for g in groups] == [4, 3, 3]
    assert [ch for g in groups for ch in g] == channels
    assert channel_groups(channels, 20) == [tuple(channels)]


def test_memory_budget_splits_over_workers() -> None:
    """Checks the memory budget per worker, with the worker process footprint subtracted."""
    assert memory_budget_bytes(2.0, 1) == 2 * 1024 ** 3
    assert memory_budget_bytes(2.0, 4) == 2 * 1024 ** 3 // 4
    assert memory_budget_bytes(None, 1) > 0
    # Worker processes hold the interpreter and libraries; a single job runs in the calling process
    assert memory_budget_bytes(2.0, 1, 512 * 1024 ** 2) == 2 * 1024 ** 3
    assert memory_budget_bytes(2.0, 2, 512 * 1024 ** 2) == 512 * 1024 ** 2
    assert memory_budget_bytes(1.0, 4, 512 * 1024 ** 2) == 0


def test_block_spec_converts_times_to_samples() -> None:
    """Checks the sample conversions and the core ownership of BlockSpec."""
    spec = BlockSpec(offset_s=170.0, core_s=(180.0, 360.0))
    assert spec.offset_samples(250.0) == 42500
    assert spec.core_samples(250.0) == (2500, 47500)
    assert spec.owns(np.array([179.999, 180.0, 359.999, 360.0])).tolist() == [False, True, True, False]


def _window_scores(times: np.ndarray, seed: int) -> ChannelScores:
    """Builds random window scores with aligned times.

    Args:
        times: Window centers in seconds.
        seed: Seed of the scores and offsets.

    Returns:
        The channel scores.
    """
    rng = np.random.default_rng(seed)
    return ChannelScores(kind="window", times=times, scores=rng.random(times.size), window_s=0.25, fs=250.0,
                         aligned=times + rng.uniform(-0.1, 0.1, times.size))


def test_unit_file_round_trip(tmp_path: Path) -> None:
    """Checks that window, peak and empty channel scores round-trip through a unit file."""
    window = _window_scores(np.arange(10) * 0.048 + 0.125, 0)
    peak = ChannelScores(kind="peak", times=np.array([1.0, 2.5]), scores=np.array([3.0, 4.5]))
    empty = ChannelScores(kind="window", times=np.empty(0), scores=np.empty(0), window_s=0.25)
    path = tmp_path / "unit-0000-000.npz"
    write_unit_scores(path, {"A-B": window, "C D": peak, "E": empty})
    loaded = read_unit_channel(path, "A-B")
    assert loaded.kind == "window" and loaded.window_s == 0.25 and loaded.fs == 250.0
    np.testing.assert_array_equal(loaded.times, window.times)
    np.testing.assert_array_equal(loaded.scores, window.scores)
    np.testing.assert_array_equal(loaded.aligned, window.aligned)
    loaded_peak = read_unit_channel(path, "C D")
    assert loaded_peak.kind == "peak" and loaded_peak.aligned is None
    np.testing.assert_array_equal(loaded_peak.scores, peak.scores)
    assert read_unit_channel(path, "E").times.size == 0
    assert not path.with_name(path.name + ".tmp").exists()


def test_merged_scores_concatenate_units_in_context_order(tmp_path: Path) -> None:
    """Checks that MergedScores concatenates the units of a channel in context order."""
    first = _window_scores(np.arange(5) * 0.048 + 0.125, 1)
    second = _window_scores(np.arange(5, 9) * 0.048 + 0.125, 2)
    other = _window_scores(np.arange(3) * 0.048 + 0.125, 3)
    write_unit_scores(tmp_path / "unit-0000-000.npz", {"A": first, "B": other})
    write_unit_scores(tmp_path / "unit-0001-000.npz", {"A": second, "B": other})
    merged = MergedScores(["A", "B"], {
        "A": [tmp_path / "unit-0000-000.npz", tmp_path / "unit-0001-000.npz"],
        "B": [tmp_path / "unit-0000-000.npz"],
    })
    assert list(merged) == ["A", "B"] and len(merged) == 2
    a = merged["A"]
    np.testing.assert_array_equal(a.times, np.concatenate([first.times, second.times]))
    np.testing.assert_array_equal(a.scores, np.concatenate([first.scores, second.scores]))
    np.testing.assert_array_equal(a.aligned, np.concatenate([first.aligned, second.aligned]))
    np.testing.assert_array_equal(merged["B"].times, other.times)
    with pytest.raises(KeyError):
        merged["missing"]


def test_partials_are_reused_only_for_the_same_record(tmp_path: Path) -> None:
    """Checks that partial units are reused for the same record, even regrouped, and discarded otherwise."""
    directory = tmp_path / ".partial" / "sub-01_task-x"
    record = {"layout": {"mode": "contexts", "contexts": [[0, 10], [10, 25]]}, "run_params": {"k": 1}}
    units = [{"context": 0, "group": 0}, {"context": 1, "group": 0}]
    assert prepare_partials(directory, record, units) == (set(), units)
    assert json.loads((directory / PLAN_FILE).read_text()) == {"record": record, "units": units}
    write_unit_scores(directory / "unit-0000-000.npz", {"A": _window_scores(np.arange(3) * 0.1, 0)})
    # Another channel grouping (another memory budget) keeps the stored units and their files
    regrouped = [{"context": 0, "group": 0}, {"context": 0, "group": 1}]
    assert prepare_partials(directory, record, regrouped) == ({"unit-0000-000"}, units)
    # Another record (layout, parameters or source) discards them
    assert prepare_partials(directory, {**record, "run_params": {"k": 2}}, units) == (set(), units)
    assert not (directory / "unit-0000-000.npz").exists()
    remove_partials(directory)
    assert not directory.exists() and not directory.parent.exists()


def test_a_plan_takes_the_units_of_an_earlier_run() -> None:
    """Checks that with_units restores the units and channel groups of an earlier plan."""
    detector = LGBMDetector(model_name="p", max_memory_gb=8.0)
    channels = [f"c{i}" for i in range(6)]
    plan = detector.plan_processing(int(600 * 1000.0), 1000.0, channels)
    detector.max_memory_gb = _budget_gb(detector, 2.5, max(u.read[1] - u.read[0] for u in plan.units), 1000.0)
    regrouped = detector.plan_processing(int(600 * 1000.0), 1000.0, channels)
    assert regrouped.layout() == plan.layout() and len(regrouped.groups) == 3 and len(plan.groups) == 1
    resumed = regrouped.with_units(plan.unit_records())
    assert resumed.units == plan.units and resumed.groups == plan.groups


# Peak memory (MB) of whole-mode inference of the default detectors on 1 kHz recordings of the annotated dataset
# (tracemalloc and sampled resident memory, scripts/benchmark_inference.py, removed on 2026-10-28 and kept in the
# git history), measured on 2026-10-14, LGBM on 2026-10-28 at its default 1 kHz: detector, channels, seconds, peak
MEASURED_PEAKS: list[tuple[str, int, float, float]] = [
    ("envelope", 63, 60.0, 66.9), ("envelope", 32, 60.0, 52.3), ("envelope", 8, 30.0, 36.1),
    ("lgbm", 63, 60.0, 695.4), ("lgbm", 32, 60.0, 355.2), ("lgbm", 63, 30.0, 348.7),
    ("cnn", 2, 180.0, 450.5), ("cnn", 2, 60.0, 195.3), ("cnn", 32, 30.0, 151.3), ("cnn", 8, 30.0, 142.8),
]


@pytest.mark.parametrize("name, n_channels, seconds, peak_mb", MEASURED_PEAKS)
def test_memory_estimates_exceed_the_measured_peaks(name: str, n_channels: int, seconds: float, peak_mb: float) -> None:
    """Checks that the memory estimates lie between the measured peak and four times it."""
    detector = {
        "envelope": lambda: EnvelopeDetector(model_name="m"),
        "lgbm": lambda: LGBMDetector(model_name="m"),
        "cnn": lambda: CNNResNetDetector(model_name="m", device="cpu"),
    }[name]()
    estimate_mb = detector.estimate_memory_bytes(n_channels, int(seconds * 1000), 1000.0) / 1024 ** 2
    assert peak_mb <= estimate_mb <= 4 * peak_mb


def test_plan_whole_when_the_recording_fits() -> None:
    """Checks the whole mode when the recording fits the budget."""
    detector = LGBMDetector(model_name="p", max_memory_gb=8.0)
    plan = detector.plan_processing(60_000, 1000.0, [f"c{i}" for i in range(10)])
    assert plan.mode == "whole" and plan.units == ()
    assert plan.to_dict()["n_contexts"] == 1


def _budget_gb(detector, n_channels: float, n_samples: int, sfreq: float) -> float:
    """Returns the budget in GiB holding a number of channels.

    Args:
        detector: Detector whose memory model is used.
        n_channels: Number of channels (fractional values fall between two channel counts).
        n_samples: Number of input samples.
        sfreq: Sampling frequency in Hz.

    Returns:
        The budget in GiB.
    """
    one = detector.estimate_memory_bytes(1, n_samples, sfreq)
    per_channel = detector.estimate_memory_bytes(2, n_samples, sfreq) - one
    return (one + (n_channels - 1) * per_channel) / 1024 ** 3


def test_plan_channel_groups_when_channels_do_not_fit() -> None:
    """Checks the channel groups mode when the channels do not fit."""
    detector = LGBMDetector(model_name="p")
    channels = [f"c{i}" for i in range(10)]
    detector.max_memory_gb = _budget_gb(detector, 3.5, 60_000, 1000.0)
    plan = detector.plan_processing(60_000, 1000.0, channels)
    assert plan.mode == "channel_groups"
    assert [len(g) for g in plan.groups] == [3, 3, 2, 2]
    assert [ch for g in plan.groups for ch in g] == channels
    assert all(u.read == (0, 60_000) and u.core == (0, 60_000) for u in plan.units)
    assert all(detector.estimate_memory_bytes(len(g), 60_000, 1000.0) <= detector.max_memory_gb * 1024 ** 3 for g in plan.groups)


def test_plan_contexts_for_long_recordings() -> None:
    """Checks the contexts mode of a one-hour recording and the padded read ranges."""
    detector = LGBMDetector(model_name="p", max_memory_gb=8.0)
    plan = detector.plan_processing(int(3600 * 1024.0), 1024.0, ["a", "b"])
    assert plan.mode == "contexts" and len(plan.contexts) == 20 and plan.grid_samples == 256
    assert [u.core for u in plan.units] == list(plan.contexts)
    pad = int(np.ceil(detector.block_pad_s * 1024.0))
    for unit in plan.units:
        assert unit.read[0] % plan.grid_samples == 0
        assert unit.read[0] <= max(0, unit.core[0] - pad) and unit.read[1] == min(plan.n_times, unit.core[1] + pad)


def test_plan_refuses_when_one_channel_does_not_fit() -> None:
    """Checks that MemoryError is raised when one channel does not fit."""
    detector = LGBMDetector(model_name="p", max_memory_gb=1e-4)
    with pytest.raises(MemoryError, match="max_memory_gb"):
        detector.plan_processing(60_000, 1000.0, ["a", "b"])


def test_subject_zscore_cannot_split_channels() -> None:
    """Checks that subject_zscore refuses channel groups."""
    detector = CNNResNetDetector(model_name="p", device="cpu", norm_mode="subject_zscore")
    detector.max_memory_gb = _budget_gb(detector, 1.5, 60_000, 1000.0)
    with pytest.raises(MemoryError, match="subject_zscore"):
        detector.plan_processing(60_000, 1000.0, ["a", "b", "c"])
