"""Block-wise processing of recordings that are long or do not fit in memory.

BaseIEDDetector.predict_single_file chooses one of three processing modes per recording:

    whole           the recording is loaded and scored in one call (the original code path).
    channel_groups  one normalization context, but the channels do not fit in the memory budget:
                    channels are scored in groups over the whole recording, without padding.
                    Every detector normalizes per channel, so the scores equal those of a whole
                    run.
    contexts        recordings of at least 2 * context_s seconds: the recording is split into
                    normalization contexts of context_s seconds (the last one absorbs the
                    remainder), each read with pad_s seconds on both sides (clipped at the
                    recording edges) and scored on its own; normalization statistics come from
                    the context only, as for the training clips of about 3 minutes.

A unit is one context times one channel group. Each unit is read lazily from the source file
(mne get_data over its padded range), preprocessed and scored by the detector, restricted to the
scores it owns (window centers or candidate peaks inside its core), and written atomically as a
partial file. A rerun with the same plan layout, run parameters and source file keeps the units
of an interrupted run (channel groups included) and scores only the missing ones. MergedScores
concatenates the partial files of one channel on access, so the outputs are written once per
recording by BaseIEDDetector.write_outputs while only one channel is held in memory.

Block starts lie on a grid of input samples given by the detector (block_grid_samples), so the
resampled samples and the sliding windows of every block coincide with those of a whole run, and
times are computed from global sample indices. The design is documented in
docs/ARCHITECTURE.md, Long recordings.
"""
import json
import math
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import mne
import numpy as np
import psutil

from ieddet.utils.io import _atomic_write, write_json_atomic
from ieddet.utils.scores import ChannelScores

# Fraction of the available memory used by a run when max_memory_gb is not set
MEMORY_FRACTION: float = 0.5

# Name of the folder holding the partial files of interrupted or running block runs
PARTIAL_DIR: str = ".partial"
PLAN_FILE: str = "plan.json"

ProcessingMode = Literal["whole", "channel_groups", "contexts"]


def resampling_ratio(sfreq: float, target_fs: float) -> tuple[int, int]:
    """Returns the up and down factors of the rational resampling from sfreq to target_fs.

    Args:
        sfreq: Input sampling frequency in Hz.
        target_fs: Output sampling frequency in Hz.

    Returns:
        The pair (up, down) with sfreq * up / down == target_fs (within 1e-6 Hz).

    Raises:
        ValueError: If no ratio with a denominator up to 10000 gives target_fs within 1e-6 Hz.
    """
    ratio = Fraction(target_fs / sfreq).limit_denominator(10000)
    if abs(sfreq * ratio.numerator / ratio.denominator - target_fs) > 1e-6:
        raise ValueError(f"No rational resampling ratio from {sfreq} Hz to {target_fs} Hz.")
    return ratio.numerator, ratio.denominator


def window_grid_samples(sfreq_in: float, fs_out: float, step_out: int) -> int:
    """Returns the smallest block-start spacing that keeps a block aligned with a whole-recording run.

    The spacing, in input samples, is a multiple of the down factor of the resampling (so the
    resampled sample grid coincides) and corresponds to a multiple of step_out output samples (so
    the sliding-window grid coincides).

    Args:
        sfreq_in: Input sampling frequency in Hz.
        fs_out: Sampling frequency of the scored signal in Hz (no resampling when it is not lower
            than sfreq_in).
        step_out: Sliding-window step in output samples.

    Returns:
        Block-start spacing in input samples.
    """
    up, down = resampling_ratio(sfreq_in, fs_out) if fs_out < sfreq_in else (1, 1)
    return down * step_out // math.gcd(up, step_out)


@dataclass(frozen=True)
class BlockSpec:
    """Position of a processed block in its recording, passed to predict_scores.

    Attributes:
        offset_s: Time from recording start of the first sample of the block; offset_s times the
            sampling rate of the preprocessed block is an integer (block starts lie on the
            detector grid).
        core_s: Interval [start, stop) in seconds from recording start of the scores owned by the
            block.
    """
    offset_s: float
    core_s: tuple[float, float]

    def offset_samples(self, fs: float) -> int:
        """Returns the global index of the first sample of the block.

        Args:
            fs: Sampling rate in Hz.

        Returns:
            round(offset_s * fs).
        """
        return int(round(self.offset_s * fs))

    def core_samples(self, fs: float) -> tuple[int, int]:
        """Returns the local sample range of the core.

        Args:
            fs: Sampling rate in Hz.

        Returns:
            The range [start, stop) of the core in samples from the first sample of the block.
        """
        offset = self.offset_samples(fs)
        return int(round(self.core_s[0] * fs)) - offset, int(round(self.core_s[1] * fs)) - offset

    def owns(self, times: np.ndarray) -> np.ndarray:
        """Tests which times fall inside the core of the block.

        Args:
            times: Times in seconds from recording start.

        Returns:
            Boolean mask, True for the times in [core_s[0], core_s[1]).
        """
        times = np.asarray(times, dtype=float)
        return (times >= self.core_s[0]) & (times < self.core_s[1])


@dataclass(frozen=True)
class Unit:
    """One context times one channel group of a recording processed in blocks.

    Attributes:
        context: Index of the normalization context.
        group: Index of the channel group within the context.
        channels: Channels of the group.
        core: Input sample range [start, stop) whose scores the unit owns.
        read: Input sample range [start, stop) read from the source (core plus padding).
        sfreq: Sampling frequency of the source in Hz.
    """
    context: int
    group: int
    channels: tuple[str, ...]
    core: tuple[int, int]
    read: tuple[int, int]
    sfreq: float

    @property
    def name(self) -> str:
        """File stem of the unit: unit-<context>-<group>, zero-padded to 4 and 3 digits."""
        return f"unit-{self.context:04d}-{self.group:03d}"

    def spec(self) -> BlockSpec:
        """Returns the block specification of the unit in seconds.

        Returns:
            BlockSpec with the start of the read range as offset and the core interval.
        """
        return BlockSpec(offset_s=self.read[0] / self.sfreq, core_s=(self.core[0] / self.sfreq, self.core[1] / self.sfreq))


@dataclass(frozen=True)
class ProcessingPlan:
    """Processing mode of one recording, with its contexts, channel groups, units and memory figures.

    Attributes:
        mode: "whole", "channel_groups" or "contexts".
        sfreq: Sampling frequency of the source in Hz.
        n_times: Number of samples of the source.
        channels: Channels to score.
        context_s: Normalization context length in seconds, or None for one context.
        pad_s: Padding in seconds read on each side of a context.
        grid_samples: Block-start grid in input samples (block_grid_samples of the detector).
        contexts: Input sample ranges [start, stop) of the contexts.
        groups: Channel groups.
        memory_estimate_bytes: Estimated memory of a whole run.
        memory_budget_bytes: Memory available to the data of one worker.
        n_jobs: Number of worker processes.
        units: Units (context x channel group) to process; empty in whole mode.
    """
    mode: ProcessingMode
    sfreq: float
    n_times: int
    channels: tuple[str, ...]
    context_s: float | None
    pad_s: float
    grid_samples: int
    contexts: tuple[tuple[int, int], ...]
    groups: tuple[tuple[str, ...], ...]
    memory_estimate_bytes: int
    memory_budget_bytes: int
    n_jobs: int
    units: tuple[Unit, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        """Summarizes the plan for the provenance JSON.

        Returns:
            JSON-compatible mapping with the mode, the contexts in seconds, the padding (contexts mode
            only), the grid, the channel group sizes, the unit count, the worker count and the memory
            estimate and budget in GiB.
        """
        return {
            "mode": self.mode,
            "context_s": self.context_s,
            "n_contexts": len(self.contexts),
            "contexts_s": [[round(a / self.sfreq, 6), round(b / self.sfreq, 6)] for a, b in self.contexts],
            "block_pad_s": self.pad_s if self.mode == "contexts" else None,
            "grid_samples": self.grid_samples,
            "n_channel_groups": len(self.groups),
            "channels_per_group": [len(g) for g in self.groups],
            "n_units": max(1, len(self.units)),
            "n_jobs": self.n_jobs,
            "memory_estimate_gb": round(self.memory_estimate_bytes / 1024 ** 3, 3),
            "memory_budget_gb": round(self.memory_budget_bytes / 1024 ** 3, 3),
        }

    def layout(self) -> dict[str, Any]:
        """Returns the part of plan.json that partial files must share to be reused.

        Returns:
            Everything except the channel groups: mode, sfreq, n_times, channels, context_s, pad_s,
            grid_samples and contexts.
        """
        return {
            "mode": self.mode, "sfreq": self.sfreq, "n_times": self.n_times, "channels": list(self.channels),
            "context_s": self.context_s, "pad_s": self.pad_s, "grid_samples": self.grid_samples,
            "contexts": [list(c) for c in self.contexts],
        }

    def unit_records(self) -> list[dict[str, Any]]:
        """Returns the units as JSON-compatible dictionaries, as stored in plan.json."""
        return [{**asdict(u), "channels": list(u.channels), "core": list(u.core), "read": list(u.read)} for u in self.units]

    def with_units(self, records: list[dict[str, Any]]) -> "ProcessingPlan":
        """Returns the same plan with the units (and channel groups) of an earlier run of the same layout.

        A resumed run keeps the channel groups of the interrupted run, which do not change the scores.

        Args:
            records: Units as stored in plan.json (unit_records).

        Returns:
            A copy of the plan with these units and the channel groups of its first context.
        """
        units = tuple(
            Unit(context=int(r["context"]), group=int(r["group"]), channels=tuple(r["channels"]),
                 core=tuple(r["core"]), read=tuple(r["read"]), sfreq=float(r["sfreq"]))
            for r in records
        )
        groups = tuple(u.channels for u in units if u.context == 0)
        return replace(self, units=units, groups=groups)


def memory_budget_bytes(max_memory_gb: float | None, n_jobs: int = 1, worker_process_bytes: float = 0.0) -> int:
    """Returns the memory available to the data of one worker.

    The run memory is max_memory_gb, or MEMORY_FRACTION of the currently available memory when
    max_memory_gb is None. When n_jobs > 1, the footprint of the worker processes (interpreter and
    libraries, worker_process_bytes each) is subtracted and the remainder split over the workers. A
    run with n_jobs = 1 works in the calling process.

    Args:
        max_memory_gb: Memory of the whole run in GiB, or None.
        n_jobs: Number of worker processes.
        worker_process_bytes: Import footprint of one worker process in bytes.

    Returns:
        Budget in bytes, at least 0.
    """
    total = max_memory_gb * 1024 ** 3 if max_memory_gb is not None else psutil.virtual_memory().available * MEMORY_FRACTION
    if n_jobs > 1:
        total -= n_jobs * worker_process_bytes
    return max(0, int(total / max(1, n_jobs)))


def plan_contexts(n_times: int, sfreq: float, context_s: float | None, grid: int) -> list[tuple[int, int]]:
    """Splits a recording into normalization contexts.

    A single context covers the recording when context_s is None or the recording is shorter than
    2 * context_s. Otherwise contexts of context_s seconds (rounded to a multiple of grid) start at
    0 and the last one absorbs the remainder, so every context lasts between context_s and
    2 * context_s.

    Args:
        n_times: Number of input samples.
        sfreq: Input sampling frequency in Hz.
        context_s: Context length in seconds, or None.
        grid: Block-start grid in input samples.

    Returns:
        Input sample ranges [start, stop) of the contexts, in order.
    """
    if context_s is None or n_times < 2 * context_s * sfreq:
        return [(0, n_times)]
    length = max(grid, int(round(context_s * sfreq / grid)) * grid)
    n_contexts = max(1, n_times // length)
    bounds = [k * length for k in range(n_contexts)] + [n_times]
    return list(zip(bounds[:-1], bounds[1:]))


def read_range(core: tuple[int, int], n_times: int, pad_samples: int, grid: int) -> tuple[int, int]:
    """Returns the padded input sample range of a core.

    Args:
        core: Core sample range [start, stop).
        n_times: Number of samples of the recording.
        pad_samples: Padding in samples on each side.
        grid: Block-start grid in samples; the start is rounded down onto it.

    Returns:
        The range [start, stop) clipped to the recording, with a start on the grid.
    """
    start = max(0, (core[0] - pad_samples) // grid * grid)
    return start, min(n_times, core[1] + pad_samples)


def channel_groups(channels: list[str], max_per_group: int) -> list[tuple[str, ...]]:
    """Splits channels into contiguous groups of at most max_per_group channels.

    Args:
        channels: Channels in order.
        max_per_group: Maximum group size (at least 1 is used).

    Returns:
        Non-empty groups whose sizes differ by at most one.
    """
    n_groups = max(1, math.ceil(len(channels) / max(1, max_per_group)))
    return [tuple(part) for part in np.array_split(np.asarray(channels, dtype=object), n_groups) if len(part)]


def read_unit(file_path: str | Path, unit: Unit) -> mne.io.RawArray:
    """Reads the samples of a unit lazily from the source file.

    Args:
        file_path: Source recording (any format read by mne.io.read_raw).
        unit: Unit to read.

    Returns:
        The channels of the unit over its padded read range, as a RawArray carrying the channel
        information of the source.
    """
    raw = mne.io.read_raw(file_path, preload=False, verbose="ERROR")
    try:
        picks = [raw.ch_names.index(ch) for ch in unit.channels]
        data = raw.get_data(picks=picks, start=unit.read[0], stop=unit.read[1])
        info = mne.pick_info(raw.info, picks)
    finally:
        raw.close()
    return mne.io.RawArray(data, info, verbose="ERROR")


def write_unit_scores(path: str | Path, scores: Mapping[str, ChannelScores]) -> str:
    """Writes the scores of one unit as a partial NPZ file, atomically.

    For every channel of index i in the 'channels' array, the arrays c<i>__times, c<i>__scores and,
    for window scores with aligned times, c<i>__aligned are stored; 'meta' holds the kind, window
    length and sampling rate of every channel as JSON.

    Args:
        path: Destination NPZ path.
        scores: Scores of the unit's channels (signal detached, see detach_signal).

    Returns:
        The destination path as a string.
    """
    channels = list(scores)
    arrays: dict[str, np.ndarray] = {"channels": np.asarray(channels, dtype=str)}
    meta = {}
    for i, ch in enumerate(channels):
        cs = scores[ch]
        arrays[f"c{i}__times"] = np.asarray(cs.times, dtype=np.float64)
        arrays[f"c{i}__scores"] = np.asarray(cs.scores)
        if cs.aligned is not None:
            arrays[f"c{i}__aligned"] = np.asarray(cs.aligned, dtype=np.float64)
        meta[ch] = {"kind": cs.kind, "window_s": cs.window_s, "fs": cs.fs}
    arrays["meta"] = np.asarray(json.dumps(meta))
    return _atomic_write(path, lambda f: np.savez(f, **arrays), mode="wb")


def read_unit_channel(path: str | Path, channel: str) -> ChannelScores:
    """Reads the scores of one channel from a partial unit file.

    Args:
        path: Partial NPZ written by write_unit_scores.
        channel: Channel name.

    Returns:
        The scores of the channel within the unit.

    Raises:
        ValueError: If the channel is not in the file.
    """
    with np.load(path, allow_pickle=False) as data:
        channels = [str(c) for c in data["channels"]]
        i = channels.index(channel)
        meta = json.loads(str(data["meta"]))[channel]
        aligned_key = f"c{i}__aligned"
        return ChannelScores(
            kind=meta["kind"], times=data[f"c{i}__times"], scores=data[f"c{i}__scores"],
            window_s=meta["window_s"], fs=meta["fs"],
            aligned=data[aligned_key] if aligned_key in data.files else None,
        )


class MergedScores(Mapping[str, ChannelScores]):
    """Channel scores of a recording scored in units, read from the partial files on access.

    The scores of a channel are the concatenation of its units in context order. Only the accessed
    channel is held in memory, so a RecordingScores built on this mapping can be written for
    recordings that do not fit in memory.
    """

    def __init__(self, channels: list[str], files: dict[str, list[Path]]) -> None:
        """Initializes the mapping.

        Args:
            channels: Channels of the recording, in output order.
            files: Mapping from channel to its partial unit files, in context order.
        """
        self._channels = list(channels)
        self._files = {ch: list(files.get(ch, [])) for ch in self._channels}

    def __getitem__(self, channel: str) -> ChannelScores:
        """Loads and concatenates the unit scores of one channel.

        Args:
            channel: Channel name.

        Returns:
            The scores of the channel over the whole recording; aligned times are kept only when every
            unit has them.

        Raises:
            KeyError: If the channel is unknown or has no partial file.
        """
        if channel not in self._files:
            raise KeyError(channel)
        parts = [read_unit_channel(path, channel) for path in self._files[channel]]
        if not parts:
            raise KeyError(f"No partial scores for channel {channel!r}.")
        first = parts[0]
        aligned = None
        if all(p.aligned is not None for p in parts):
            aligned = np.concatenate([p.aligned for p in parts])
        return ChannelScores(
            kind=first.kind,
            times=np.concatenate([p.times for p in parts]),
            scores=np.concatenate([p.scores for p in parts]),
            window_s=first.window_s, fs=first.fs, aligned=aligned,
        )

    def __iter__(self) -> Iterator[str]:
        """Iterates over the channels in output order."""
        return iter(self._channels)

    def __len__(self) -> int:
        """Returns the number of channels."""
        return len(self._channels)


def prepare_partials(directory: Path, record: dict[str, Any], units: list[dict[str, Any]]) -> tuple[set[str], list[dict[str, Any]]]:
    """Prepares the partial folder of a recording.

    When the stored plan.json has the same record, its units are kept (a resumed run keeps the
    channel groups of the interrupted run, chosen under the memory budget of that run) and the names
    of the completed units are returned so they are not recomputed. Otherwise the folder is emptied
    and plan.json written.

    Args:
        directory: Partial folder of the recording (detections/<model>/.partial/<prefix>).
        record: Everything the partial files depend on (plan layout, run parameters, source file),
            JSON-serializable.
        units: Planned units (ProcessingPlan.unit_records).

    Returns:
        The names of the completed units and the units of the run.
    """
    plan_path = directory / PLAN_FILE
    record = json.loads(json.dumps(record))
    if plan_path.exists():
        try:
            stored = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = None
        if isinstance(stored, dict) and stored.get("record") == record and stored.get("units"):
            return {p.stem for p in directory.glob("unit-*.npz")}, stored["units"]
    remove_partials(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json_atomic(plan_path, {"record": record, "units": units})
    return set(), units


def remove_partials(directory: Path) -> None:
    """Deletes the partial folder of a recording.

    The parent .partial folder is removed as well when it is left empty.

    Args:
        directory: Partial folder of the recording.
    """
    if directory.exists():
        shutil.rmtree(directory)
    parent = directory.parent
    if parent.name == PARTIAL_DIR and parent.exists() and not any(parent.iterdir()):
        parent.rmdir()
