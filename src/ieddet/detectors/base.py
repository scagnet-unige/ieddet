"""Base class of every IED detector and the per-file inference pipeline.

BaseIEDDetector holds the shared hyperparameters (model name, threshold, window, NMS distance,
notch, device, score floor, epoch length, block settings) and implements predict_single_file and
predict_dataset: discovery of BIDS recordings (find_recordings), output paths that keep the BIDS
entities of the source (get_output_paths, OutputPaths), the processing plan of long recordings
(whole, channel groups or contexts, src/ieddet/utils/blocks.py), loading, preprocessing, scoring, and
the writing of every output. A recording is skipped only when its outputs exist and the run
parameters agree with the params.json of the model's detections folder; otherwise
RunParametersMismatchError is raised (unless overwrite is set). Subclasses implement train,
preprocess and predict_scores. The BIDS naming of the recordings (discovery, suffixes, entities)
lives in ieddet.utils.bids.
"""
import inspect
import json
import math
import os
import pickle
import sys
import traceback
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import mne
import pandas as pd

from ieddet.utils import bids
from ieddet.utils.bids import BIDS_DATATYPES, RECORDING_EXTENSIONS, RECORDING_SUFFIXES, strip_data_suffix
from ieddet.utils.blocks import (
    PARTIAL_DIR, BlockSpec, MergedScores, ProcessingPlan, Unit, channel_groups, memory_budget_bytes, plan_contexts,
    prepare_partials, read_range, read_unit, remove_partials, write_unit_scores
)
from ieddet.utils.schemas import EventFrame, ScoredEventFrame
from ieddet.utils.io import (
    create_epochs_sidecar_json, create_events_sidecar_json, epoch_scores_to_npz, events_to_json, events_to_tsv,
    scored_events_to_parquet, window_probs_to_npz, write_json_atomic
)
from ieddet.utils.prep import SourceRateError, resolve_line_frequency
from ieddet.utils.provenance import environment_info, source_info, write_provenance_json
from ieddet.utils.postprocess import DEFAULT_NMS_MIN_DISTANCE_S, DEFAULT_PEAK_SEARCH_S, EVENT_TIME_RULE, nms_aligned_peaks, threshold_scored_events
from ieddet.utils.scores import DEFAULT_EPOCH_S, RecordingScores, ScoreKind, detach_signal, pool_epoch_scores


BIDS_VERSION = "1.8.0"

# Normalization context of long recordings (s): the length of the training clips (about 3 min)
DEFAULT_CONTEXT_S: float = 180.0
# Signal read on each side of a context processed as a block (s)
DEFAULT_BLOCK_PAD_S: float = 30.0

# Run parameters that locate files, select hardware or only set how a recording is read, and do
# not change the outputs; they are left out when a run is compared with the params.json already
# stored in its output folder
RUN_PARAMS_NOT_COMPARED: tuple[str, ...] = (
    "checkpoint_dir", "weights_path", "device", "block_pad_s", "max_memory_gb", "n_jobs"
)

# Thread-count variables set to 1 in the worker processes of parallel block runs
_THREAD_VARIABLES: tuple[str, ...] = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

# Detector of a worker process of a parallel block run (set by _init_unit_worker)
_WORKER_DETECTOR: Any = None


class RunParametersMismatchError(RuntimeError):
    """Raised when a run would write into an output folder produced with different parameters."""


@dataclass(frozen=True)
class OutputPaths:
    """Output locations for one recording processed by one model.

    events_tsv and events_sidecar belong to the BIDS derivative dataset
    (output_root/derivatives/<model_name>/), mirroring the subject, session and datatype folders of
    the source recording. detections_json is the flat per-channel detections file used for
    validation and testing (output_root/detections/<model_name>/). scores_parquet, epochs_npz and
    epochs_sidecar sit next to it and are written only in scored mode; windows_npz only when window
    probabilities are requested (see BaseIEDDetector.predict_single_file). provenance_json records
    the source file, preprocessing and environment of the run; it is written in every mode and is
    not required by all_exist.

    Attributes:
        derivative_root: Root of the BIDS derivative dataset of the model.
        detections_root: Flat detections folder of the model.
        events_tsv: BIDS events TSV of the recording.
        events_sidecar: JSON sidecar of the events TSV.
        detections_json: Per-channel detections JSON.
        scores_parquet: Scored candidate events (scored mode).
        epochs_npz: Epoch scores (scored mode).
        epochs_sidecar: JSON sidecar of the epoch scores (scored mode).
        windows_npz: Raw window probabilities (scored mode with save_windows).
        provenance_json: Provenance document of the recording.
    """
    derivative_root: Path
    detections_root: Path
    events_tsv: Path
    events_sidecar: Path
    detections_json: Path
    scores_parquet: Path
    epochs_npz: Path
    epochs_sidecar: Path
    windows_npz: Path
    provenance_json: Path

    def all_exist(self, scored: bool = False, windows: bool = False) -> bool:
        """Tells whether the outputs of a run are complete.

        Args:
            scored: Whether the scored outputs (scored events, epoch scores and their sidecar) are
                required as well.
            windows: Whether the window probabilities are required as well.

        Returns:
            True when the thresholded outputs (events TSV, its sidecar and the detections JSON) and the
            requested additional outputs all exist.
        """
        thresholded = self.events_tsv.exists() and self.events_sidecar.exists() and self.detections_json.exists()
        if scored:
            thresholded = thresholded and self.scores_parquet.exists() and self.epochs_npz.exists() and self.epochs_sidecar.exists()
        if windows:
            thresholded = thresholded and self.windows_npz.exists()
        return thresholded


class BaseIEDDetector(ABC):
    """Abstract base class of every IED detection algorithm.

    Provides BIDS-compliant input and output, run-parameter checks and schema enforcement.
    Inference is split in two steps. predict_scores computes the continuous score of every channel
    (the core output); candidate_events and events_at_threshold turn scores into events at a
    threshold. predict chains them at prob_threshold and is all a default run needs; scored runs
    also write the scores themselves (scored events and epoch scores) so that every threshold can be
    evaluated from one inference.

    Attributes:
        SUPPORTED_EXTENSIONS: Recording formats discovered by find_recordings.
        SCORE_NAME: Name of the score returned by predict_scores ('probability' or
            'envelope_ratio').
        SCORE_KIND: Layout of the score ("window" or "peak", see ieddet.utils.scores).
        EVENT_DURATION_S: Duration in seconds assigned to events derived from window scores.
        SUPPORTS_BLOCKS: Whether predict_scores accepts a block (normalization contexts and channel
            groups, see ieddet.utils.blocks); detectors without it are always processed whole.
        MEMORY_BYTES_PER_INPUT_SAMPLE: Memory model coefficient per channel and input sample.
        MEMORY_BYTES_PER_SCORED_SAMPLE: Memory model coefficient per channel and sample at the
            scoring rate (all channels at once).
        MEMORY_BYTES_CHANNEL_TRANSIENT: Memory model coefficient per sample at the scoring rate of
            the one channel processed at a time.
        MEMORY_BYTES_FIXED: Fixed overhead of the memory model.
        MEMORY_BYTES_WORKER_PROCESS: Resident memory of a worker process of a parallel block run
            after importing the detector.
    """

    # Recording formats discovered by find_recordings
    SUPPORTED_EXTENSIONS: tuple[str, ...] = RECORDING_EXTENSIONS

    # Name and layout of the score returned by predict_scores ("window" or "peak", see ieddet.utils.scores)
    SCORE_NAME: str = "probability"
    SCORE_KIND: ScoreKind = "window"

    # Duration assigned to events derived from window scores
    EVENT_DURATION_S: float = 0.05

    # Whether predict_scores accepts a block (normalization contexts and channel groups, see
    # ieddet.utils.blocks); detectors without it are always processed whole
    SUPPORTS_BLOCKS: bool = False

    # Memory model of one scoring call (estimate_memory_bytes), in bytes: per channel and input
    # sample, per channel and sample at the scoring rate (all channels at once), per sample at the
    # scoring rate of the one channel processed at a time, and a fixed overhead
    MEMORY_BYTES_PER_INPUT_SAMPLE: float = 64.0
    MEMORY_BYTES_PER_SCORED_SAMPLE: float = 0.0
    MEMORY_BYTES_CHANNEL_TRANSIENT: float = 0.0
    MEMORY_BYTES_FIXED: float = 256 * 1024 ** 2
    # Resident memory of a worker process of a parallel block run after importing the detector
    MEMORY_BYTES_WORKER_PROCESS: float = 640 * 1024 ** 2

    def __init__(
        self,
        model_name: str,
        prob_threshold: float = 0.8,
        window_s: float = 0.5,
        nms_min_distance_s: float = DEFAULT_NMS_MIN_DISTANCE_S,
        peak_search_s: float = DEFAULT_PEAK_SEARCH_S,
        apply_notch: bool = True,
        notch_hz: float = 50.0,
        checkpoint_dir: str | Path | None = None,
        device: str = "auto",
        score_floor: float = 0.05,
        epoch_s: float = DEFAULT_EPOCH_S,
        context_s: float | None = DEFAULT_CONTEXT_S,
        block_pad_s: float = DEFAULT_BLOCK_PAD_S,
        max_memory_gb: float | None = None,
        n_jobs: int = 1,
        **kwargs
    ):
        """Stores the shared hyperparameters.

        Unrecognized keyword arguments are ignored with a warning, so misspelled parameters (of a
        package, a configuration or a call) are reported rather than silently dropped.

        Args:
            model_name: Name of the model, used for the output folders.
            prob_threshold: Score threshold of the thresholded outputs.
            window_s: Sliding-window length in seconds.
            nms_min_distance_s: Minimum spacing in seconds of kept peaks in sliding-window NMS; unused
                by detectors without NMS.
            peak_search_s: Radius in seconds of the search for the largest absolute sample that times
                every event (capped at window_s / 2 for window scores).
            apply_notch: Whether the line frequency and its harmonics are notch filtered.
            notch_hz: Fallback line frequency in Hz when the BIDS sidecar gives none.
            checkpoint_dir: Folder or file of the model weights, or None.
            device: Inference device ('auto', 'cpu', 'cuda', ...).
            score_floor: Lowest score kept as a candidate event in scored runs; event curves are exact
                at or above it.
            epoch_s: Epoch length in seconds of the epoch scores written by scored runs.
            context_s: Normalization context in seconds of recordings of at least 2 * context_s
                seconds; None normalizes over the whole recording.
            block_pad_s: Seconds read on each side of a context processed as a block.
            max_memory_gb: Memory available to a run (all workers) in GiB; None uses MEMORY_FRACTION of
                the available memory.
            n_jobs: Worker processes scoring the units of one recording.
            **kwargs: Unrecognized parameters, ignored with a warning.

        Raises:
            ValueError: If context_s is not positive, block_pad_s is negative, n_jobs is below 1 or
                max_memory_gb is not positive.
        """
        if kwargs:
            warnings.warn(
                f"{type(self).__name__} '{model_name}' ignored unrecognized parameters: {sorted(kwargs)}",
                stacklevel=2
            )
        if context_s is not None and context_s <= 0:
            raise ValueError(f"context_s must be positive or None, got {context_s}.")
        if block_pad_s < 0 or n_jobs < 1 or (max_memory_gb is not None and max_memory_gb <= 0):
            raise ValueError("block_pad_s must be non-negative, n_jobs at least 1 and max_memory_gb positive or None.")

        self.model_name = model_name
        self.prob_threshold = prob_threshold
        self.window_s = window_s
        # Minimum spacing of kept peaks in sliding-window NMS; unused by detectors without NMS
        self.nms_min_distance_s = nms_min_distance_s
        # Radius of the search for the largest absolute sample that times every event (capped at window_s / 2 for window scores)
        self.peak_search_s = peak_search_s
        self.apply_notch = apply_notch
        # Fallback line frequency when the BIDS sidecar gives none
        self.notch_hz = notch_hz
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.device = device
        # Lowest score kept as a candidate event in scored runs; event curves are exact at or above it
        self.score_floor = score_floor
        # Epoch length of the epoch scores written by scored runs
        self.epoch_s = epoch_s
        # Normalization context of recordings of at least 2 * context_s seconds (None: whole recording)
        self.context_s = context_s
        # Seconds read on each side of a context processed as a block
        self.block_pad_s = block_pad_s
        # Memory available to a run (all workers); None: MEMORY_FRACTION of the available memory
        self.max_memory_gb = max_memory_gb
        # Worker processes scoring the units of one recording
        self.n_jobs = n_jobs

    @abstractmethod
    def train(self, dataset_dir: str | Path, **kwargs) -> None:
        """Fits the model on a training dataset.

        Unsupervised detectors implement this as a no-op (EnvelopeDetector); detectors trained
        outside the class raise NotImplementedError naming their trainer (CNNResNetDetector,
        trained by ieddet.training.cnn).

        Args:
            dataset_dir: Training dataset (the annotated BIDS root for LGBMDetector).
            **kwargs: Detector-specific training options (e.g. the subjects to train on).
        """
        pass

    @abstractmethod
    def preprocess(self, raw: mne.io.BaseRaw, file_path: str | Path | None = None) -> Any:
        """Transforms a raw MNE recording into the input of predict_scores and predict.

        The raw object is owned by the pipeline and may be modified in place.

        Args:
            raw: Loaded recording.
            file_path: Source file, used to read BIDS sidecar metadata such as the line frequency.

        Returns:
            The detector-specific preprocessed data; it must carry the sampling frequency, channel
            names and the signal used for peak alignment.
        """
        pass

    def predict_scores(self, preprocessed_data: Any, block: BlockSpec | None = None) -> RecordingScores:
        """Computes the continuous score of every channel of the output of preprocess.

        Scores are sliding-window probabilities for SCORE_KIND "window" and candidate-peak scores for
        "peak", returned with the recording duration. Sampling frequency, channel names and the signal
        used for peak alignment must all be taken from preprocessed_data.

        With block (detectors with SUPPORTS_BLOCKS), preprocessed_data is a block of a longer recording
        starting at block.offset_s. Normalization statistics are then computed over the core of the
        block (block.core_s, the normalization context), only the scores owned by the core are returned
        (windows centered in it, peaks inside it), and every time is in seconds from recording start,
        computed from global sample indices; window channels carry
        signal_offset = block.offset_samples(fs).

        Detectors without a continuous score do not implement this method; they override predict
        instead and cannot run in scored mode.

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Returns:
            The scores of every channel with the recording duration.

        Raises:
            NotImplementedError: If the detector produces no continuous score.
        """
        raise NotImplementedError(f"{type(self).__name__} does not produce continuous scores.")

    @property
    def event_merge_s(self) -> float | None:
        """Burst-merging distance in seconds applied by events_at_threshold (None: no merging)."""
        return None

    def candidate_events(self, scores: RecordingScores, threshold: float) -> list[dict]:
        """Derives the candidate events with score >= threshold.

        The selection must be nested: the candidates at a higher threshold are the lower-threshold
        candidates whose score reaches it. The default handles window scores with peak-aligned NMS
        (nms_aligned_peaks), which is nested, and gives every event the duration EVENT_DURATION_S.

        Args:
            scores: Scores of the recording.
            threshold: Score threshold.

        Returns:
            One dictionary per candidate with the ScoredEventFrame keys (channel, onset rounded to 4
            decimals, duration, is_IED, is_HFO, and the score under 'prob').

        Raises:
            NotImplementedError: If a channel holds scores of another kind than "window" (detectors
                with peak scores override this method).
        """
        events: list[dict] = []
        for channel, cs in scores.channels.items():
            if cs.kind != "window":
                raise NotImplementedError(f"{type(self).__name__} must implement candidate_events for '{cs.kind}' scores.")
            if cs.times.size == 0:
                continue
            peaks = nms_aligned_peaks(
                cs.frame(), cs.signal, cs.fs, cs.window_s, threshold, self.nms_min_distance_s, self.peak_search_s,
                aligned_times=cs.aligned, sample_offset=cs.signal_offset
            )
            events.extend(
                {
                    "channel": channel, "onset": round(peak_time, 4), "duration": self.EVENT_DURATION_S,
                    "is_IED": True, "is_HFO": False, "prob": prob
                }
                for peak_time, prob in peaks
            )
        return events

    def candidate_frame(self, scores: RecordingScores, threshold: float) -> pd.DataFrame:
        """Builds the candidate events of every channel as a ScoredEventFrame, channel by channel.

        candidate_events runs on one channel at a time, so that only one channel of a long recording is
        held in memory. The frame equals ScoredEventFrame.build of candidate_events on all channels.

        Args:
            scores: Scores of the recording (possibly MergedScores of a block run).
            threshold: Score threshold.

        Returns:
            The candidate events of every channel, in channel order.
        """
        frames = []
        for channel, cs in scores.channels.items():
            events = self.candidate_events(RecordingScores(channels={channel: cs}, duration_s=scores.duration_s), threshold)
            if events:
                frames.append(ScoredEventFrame.build(events))
        if not frames:
            return ScoredEventFrame.build(None)
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    def events_at_threshold(self, scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Derives the events at a threshold from candidate events obtained at any lower threshold.

        Applies threshold_scored_events with the event_merge_s of this detector.

        Args:
            scored: Candidate events (ScoredEventFrame).
            threshold: Score threshold, not below the threshold of the candidates.

        Returns:
            The events at the threshold.
        """
        return threshold_scored_events(scored, threshold, self.event_merge_s)

    def predict(self, preprocessed_data: Any) -> list[dict]:
        """Runs detection on the output of preprocess.

        Chains predict_scores, candidate_events and events_at_threshold at prob_threshold. Detectors
        without predict_scores override this method.

        Args:
            preprocessed_data: Output of preprocess.

        Returns:
            One dictionary per event, with the column names of the EventFrame schema.
        """
        return self.events_from_scores(self.predict_scores(preprocessed_data))

    def events_from_scores(self, scores: RecordingScores) -> list[dict]:
        """Derives the events at prob_threshold from scores, as predict returns them.

        Args:
            scores: Scores of the recording.

        Returns:
            One dictionary per event, with the column names of the EventFrame schema.
        """
        scored = self.candidate_frame(scores, self.prob_threshold)
        events = self.events_at_threshold(scored, self.prob_threshold)
        return EventFrame.build(events.to_dict("records") if len(events) else None).to_dict("records")

    def scoring_info(self) -> dict[str, Any]:
        """Returns the parameters needed to rebuild events from the scored outputs.

        The block is recorded in params.json and in the epochs sidecar.

        Returns:
            Mapping with score_name, score_kind, threshold, score_floor (the lower of score_floor and
            prob_threshold), event_merge_s, nms_min_distance_s (window scores only), peak_search_s,
            event_time_rule (EVENT_TIME_RULE) and epoch_s.
        """
        return {
            "score_name": self.SCORE_NAME,
            "score_kind": self.SCORE_KIND,
            "threshold": self.prob_threshold,
            "score_floor": min(self.score_floor, self.prob_threshold),
            "event_merge_s": self.event_merge_s,
            "nms_min_distance_s": self.nms_min_distance_s if self.SCORE_KIND == "window" else None,
            "peak_search_s": self.peak_search_s,
            "event_time_rule": EVENT_TIME_RULE,
            "epoch_s": self.epoch_s,
        }

    def get_run_params(self) -> dict[str, Any]:
        """Returns the content of params.json.

        Returns:
            Mapping with the detector class name under 'detector', every entry of get_params() and the
            scoring block (scoring_info) under 'scoring'.
        """
        return {"detector": type(self).__name__, **self.get_params(), "scoring": self.scoring_info()}

    def get_params(self) -> dict[str, Any]:
        """Returns the JSON-serializable hyperparameters of this detector instance.

        Every public attribute is included; paths are converted to POSIX strings and tuples to lists,
        and values that are not JSON-serializable are skipped.

        Returns:
            Mapping from attribute name to value.
        """
        params = {}
        for key, value in vars(self).items():
            if key.startswith("_"):
                continue
            if isinstance(value, Path):
                value = value.as_posix()
            elif isinstance(value, tuple):
                value = list(value)
            try:
                json.dumps(value)
            except TypeError:
                continue
            params[key] = value
        return params

    def get_output_paths(self, file_path: str | Path, output_root: str | Path) -> OutputPaths:
        """Resolves where the outputs of a recording are written.

        The output file prefix is the source file stem without its trailing data suffix (_ieeg or
        _eeg), so every BIDS entity (sub, ses, task, acq, run, desc) is preserved. The derivative tree
        mirrors the subject, session and datatype folders of the source (datatype 'ieeg' when the
        parent folder is not a BIDS datatype).

        Args:
            file_path: Source recording.
            output_root: Root receiving the derivatives/ and detections/ trees.

        Returns:
            The output locations of the recording.

        Raises:
            ValueError: If the file name has no 'sub-' entity.
        """
        file_path = Path(file_path)
        output_root = Path(output_root)

        stem = strip_data_suffix(file_path.stem)

        entities = dict(token.split("-", 1) for token in stem.split("_") if "-" in token)
        if "sub" not in entities:
            raise ValueError(f"Cannot resolve the BIDS subject of {file_path.name}: missing 'sub-' entity.")

        rel_dir = Path(f"sub-{entities['sub']}")
        if "ses" in entities:
            rel_dir = rel_dir / f"ses-{entities['ses']}"
        datatype = file_path.parent.name if file_path.parent.name in BIDS_DATATYPES else "ieeg"
        rel_dir = rel_dir / datatype

        derivative_root = output_root / "derivatives" / self.model_name
        detections_root = output_root / "detections" / self.model_name
        events_tsv = derivative_root / rel_dir / f"{stem}_events.tsv"

        return OutputPaths(
            derivative_root=derivative_root,
            detections_root=detections_root,
            events_tsv=events_tsv,
            events_sidecar=events_tsv.with_suffix(".json"),
            detections_json=detections_root / f"{stem}_detections.json",
            scores_parquet=detections_root / f"{stem}_scores.parquet",
            epochs_npz=detections_root / f"{stem}_epochs.npz",
            epochs_sidecar=detections_root / f"{stem}_epochs.json",
            windows_npz=detections_root / f"{stem}_windows.npz",
            provenance_json=detections_root / f"{stem}_provenance.json",
        )

    def outputs_complete(self, paths: OutputPaths, scored: bool = False, save_windows: bool = False) -> bool:
        """Tells whether every output requested by a run exists.

        Args:
            paths: Output locations of the recording.
            scored: Whether the run is in scored mode.
            save_windows: Whether the run writes window probabilities; they exist only for window
                scores.

        Returns:
            True when every requested output exists.
        """
        return paths.all_exist(scored, windows=scored and save_windows and self.SCORE_KIND == "window")

    @staticmethod
    def _flatten_run_params(run_params: dict[str, Any]) -> dict[str, Any]:
        """Flattens run parameters for comparison.

        Args:
            run_params: Content of a params.json (get_run_params).

        Returns:
            The parameters with the scoring block expanded to "scoring.<key>" entries and the keys of
            RUN_PARAMS_NOT_COMPARED removed.
        """
        flat = {k: v for k, v in run_params.items() if k != "scoring" and k not in RUN_PARAMS_NOT_COMPARED}
        flat.update({f"scoring.{k}": v for k, v in (run_params.get("scoring") or {}).items()})
        return flat

    def run_params_differences(self, detections_root: str | Path) -> dict[str, tuple[Any, Any]]:
        """Compares the parameters of this detector with the params.json stored in a detections folder.

        Only keys present in both are compared (RUN_PARAMS_NOT_COMPARED and keys written by the
        pipelines, such as cv_scheme, excluded), so folders written before a key existed stay
        compatible. The scoring block is compared key by key.

        Args:
            detections_root: Detections folder of the model.

        Returns:
            Mapping from parameter name to (stored value, current value) for every difference; empty
            when the folder has no params.json or every shared parameter agrees.
        """
        params_path = Path(detections_root) / "params.json"
        if not params_path.exists():
            return {}
        with open(params_path, "r", encoding="utf-8") as f:
            stored = self._flatten_run_params(json.load(f))
        current = self._flatten_run_params(json.loads(json.dumps(self.get_run_params())))
        return {key: (stored[key], current[key]) for key in sorted(stored.keys() & current.keys()) if stored[key] != current[key]}

    def check_run_compatible(self, detections_root: str | Path, overwrite: bool = False) -> None:
        """Refuses a run whose parameters differ from those of the outputs already in a folder.

        Such outputs would otherwise be skipped as complete or mixed with new ones.

        Args:
            detections_root: Detections folder of the model.
            overwrite: Whether differences are accepted (the outputs will be replaced).

        Raises:
            RunParametersMismatchError: If parameters differ and overwrite is not set.
        """
        if overwrite:
            return
        differences = self.run_params_differences(detections_root)
        if differences:
            listed = "; ".join(f"{key}: stored {old!r}, current {new!r}" for key, (old, new) in differences.items())
            raise RunParametersMismatchError(
                f"Model '{self.model_name}' has outputs in {detections_root} produced with different parameters ({listed}). "
                "Use another model_name, or overwrite=True to replace them."
            )

    def write_run_metadata(self, paths: OutputPaths, overwrite: bool = False, extra_params: dict[str, Any] | None = None) -> None:
        """Writes the derivative dataset_description.json and the detections params.json.

        params.json holds get_run_params() updated with extra_params. Existing files are kept unless
        overwrite is set, so they keep describing the run that produced the outputs already on disk.

        Args:
            paths: Output locations of a recording of the run.
            overwrite: Whether existing files are replaced.
            extra_params: Entries added to params.json (e.g. the cross-validation scheme).
        """
        description_path = paths.derivative_root / "dataset_description.json"
        if overwrite or not description_path.exists():
            paths.derivative_root.mkdir(parents=True, exist_ok=True)
            description = {
                "Name": f"IED detections: {self.model_name}",
                "BIDSVersion": BIDS_VERSION,
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": type(self).__name__, "Description": self.model_name}]
            }
            write_json_atomic(description_path, description)

        params_path = paths.detections_root / "params.json"
        if overwrite or not params_path.exists():
            paths.detections_root.mkdir(parents=True, exist_ok=True)
            write_json_atomic(params_path, {**self.get_run_params(), **(extra_params or {})})

    def preprocessing_info(self, file_path: str | Path, source: dict[str, Any], sfreq_after: float) -> dict[str, Any]:
        """Builds the preprocessing block of the provenance JSON.

        Args:
            file_path: Source recording, used to resolve the line frequency.
            source: Source file description (ieddet.utils.provenance.source_info).
            sfreq_after: Sampling frequency of the output of preprocess in Hz.

        Returns:
            Mapping with apply_notch, the line frequency and its origin (BIDS sidecar or default; None
            without notch) and the sampling frequency before and after preprocessing.
        """
        line_hz, line_origin = resolve_line_frequency(file_path, self.notch_hz)
        return {
            "apply_notch": self.apply_notch,
            "line_frequency_hz": line_hz if self.apply_notch else None,
            "line_frequency_origin": line_origin if self.apply_notch else None,
            "sfreq_before": source["sfreq"],
            "sfreq_after": float(sfreq_after),
        }

    def write_outputs(
        self,
        paths: OutputPaths,
        source: dict[str, Any],
        preprocessing: dict[str, Any],
        scores: RecordingScores | None = None,
        events: list[dict] | None = None,
        save_windows: bool = False,
        overwrite: bool = False,
        extra_params: dict[str, Any] | None = None,
        processing: dict[str, Any] | None = None
    ) -> None:
        """Writes every output of one recording.

        Writes the run metadata (write_run_metadata), the BIDS events TSV and sidecar, the detections
        JSON and the provenance JSON. Exactly one of scores and events is given. With scores (scored
        mode), the candidate events at min(score_floor, prob_threshold) are written as
        <prefix>_scores.parquet, the epoch scores as <prefix>_epochs.npz with its sidecar, and the
        thresholded events are events_at_threshold of the candidates at prob_threshold, identical to
        predict; save_windows adds the window probabilities of window scores. With events (the output
        of predict), only the thresholded outputs are written.

        Args:
            paths: Output locations of the recording (get_output_paths).
            source: Source file description (ieddet.utils.provenance.source_info).
            preprocessing: Preprocessing description recorded in the provenance JSON.
            scores: Output of predict_scores (or the merged scores of a block run), for scored mode.
            events: Event dictionaries (EventFrame keys), for unscored mode.
            save_windows: Whether scored mode also writes the window probabilities.
            overwrite: Whether to replace an existing dataset_description.json and params.json.
            extra_params: Entries added to params.json (e.g. the cross-validation scheme).
            processing: Processing plan recorded in the provenance JSON (ProcessingPlan.to_dict).

        Raises:
            ValueError: If both or neither of scores and events are given.
        """
        if (scores is None) == (events is None):
            raise ValueError("write_outputs takes exactly one of scores and events.")
        scored = scores is not None

        if scored:
            scoring = self.scoring_info()
            df_scored = self.candidate_frame(scores, scoring["score_floor"])
            thresholded = self.events_at_threshold(df_scored, self.prob_threshold)
            events = thresholded.to_dict("records") if len(thresholded) else []

        # Schema Enforcement and Export
        df_events = EventFrame.build(events)
        if df_events.empty:
            print("-> No events found. Writing empty outputs.")

        self.write_run_metadata(paths, overwrite=overwrite, extra_params=extra_params)
        windows = scored and save_windows and self.SCORE_KIND == "window"
        if scored:
            run_info = {"detector": type(self).__name__, "model_name": self.model_name, **scoring}
            epochs = pool_epoch_scores(scores, self.epoch_s, self.SCORE_NAME, peak_search_s=self.peak_search_s)
            scored_events_to_parquet(df_scored, paths.scores_parquet)
            epoch_scores_to_npz(epochs, paths.epochs_npz)
            create_epochs_sidecar_json(paths.epochs_sidecar, epochs, run_info)
            if windows:
                window_probs_to_npz(scores.window_frames(), paths.windows_npz)
        paths.events_tsv.parent.mkdir(parents=True, exist_ok=True)
        events_to_tsv(df_events, paths.events_tsv)
        create_events_sidecar_json(paths.events_sidecar)
        events_to_json(df_events, paths.detections_json)
        provenance = {
            "run": {
                "detector": type(self).__name__, "model_name": self.model_name,
                "scored": scored, "save_windows": windows,
                "params_file": "params.json",
            },
            "source": source,
            "preprocessing": preprocessing,
        }
        if processing is not None:
            provenance["processing"] = processing
        write_provenance_json(paths.provenance_json, {**provenance, "environment": environment_info()})

    def scoring_fs(self, sfreq: float) -> float:
        """Returns the sampling rate of the output of preprocess for a recording at sfreq.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            The scoring rate in Hz (default: sfreq, unchanged).
        """
        return float(sfreq)

    def scored_duration_s(self, n_times: int, sfreq: float) -> float:
        """Returns the duration of the preprocessed recording, as predict_scores reports it on a whole run.

        The duration is the number of samples after resampling (mne: round(n_times * ratio), at least 1)
        at the scoring rate.

        Args:
            n_times: Number of input samples.
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            Duration in seconds.
        """
        fs = self.scoring_fs(sfreq)
        if fs == sfreq:
            return n_times / sfreq
        return max(int(round(fs / sfreq * n_times)), 1) / fs

    def block_grid_samples(self, sfreq: float) -> int:
        """Returns the spacing in input samples of the possible block starts.

        The spacing is chosen so that the samples and the score grid of a block coincide with those of
        a whole run (detectors with SUPPORTS_BLOCKS override it).

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            The spacing in input samples (default 1).
        """
        return 1

    def channel_pooling(self) -> str | None:
        """Explains why the scores of a channel depend on the other channels.

        Such a dependency forbids channel groups.

        Returns:
            The reason, or None when every channel is scored on its own. The default declares no
            independence.
        """
        return "the detector does not declare that its channels are scored independently"

    def uses_cuda(self) -> bool:
        """Tells whether inference runs on a CUDA device (parallel units are then refused).

        Returns:
            False for the base class.
        """
        return False

    def estimate_memory_bytes(self, n_channels: int, n_samples: int, sfreq: float) -> int:
        """Estimates conservatively the peak memory of loading, preprocessing and scoring a block.

        The estimate is a linear model with the class coefficients MEMORY_BYTES_* (peaks measured on
        2026-10-14 times a safety factor; tests/unit/test_blocks.py keeps every estimate between 1 and
        4 times the measured peaks).

        Args:
            n_channels: Number of channels scored together.
            n_samples: Number of input samples.
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            The estimate in bytes.
        """
        n_scored = n_samples * self.scoring_fs(sfreq) / sfreq
        per_channel = self.MEMORY_BYTES_PER_INPUT_SAMPLE * n_samples + self.MEMORY_BYTES_PER_SCORED_SAMPLE * n_scored
        return int(self.MEMORY_BYTES_FIXED + n_channels * per_channel + self.MEMORY_BYTES_CHANNEL_TRANSIENT * n_scored)

    def plan_processing(self, n_times: int, sfreq: float, channels: list[str]) -> ProcessingPlan:
        """Chooses the processing mode of a recording (ieddet.utils.blocks).

            whole           one normalization context (shorter than 2 * context_s) whose memory
                            estimate for all channels fits the budget of one process
            channel_groups  one context, channels scored in groups that fit the budget of a worker
            contexts        recordings of at least 2 * context_s seconds: contexts of context_s
                            seconds, each read with block_pad_s on both sides, in channel groups
                            when needed

        The mode and the contexts depend only on the recording and on context_s; the memory budget
        (max_memory_gb, n_jobs) only decides the channel groups, which do not change the scores.

        Args:
            n_times: Number of input samples.
            sfreq: Sampling frequency of the source in Hz.
            channels: Channels to score.

        Returns:
            The processing plan, with its units in channel_groups and contexts modes.

        Raises:
            MemoryError: If a single channel of the longest unit exceeds the budget of a worker, the
                channels cannot be scored separately (channel_pooling), or the detector cannot process
                blocks and the recording does not fit.
        """
        channels = [str(ch) for ch in channels]
        n_times, sfreq = int(n_times), float(sfreq)
        gib = 1024 ** 3
        long = self.SUPPORTS_BLOCKS and self.context_s is not None and n_times >= 2 * self.context_s * sfreq
        whole_estimate = self.estimate_memory_bytes(len(channels), n_times, sfreq)
        whole_budget = memory_budget_bytes(self.max_memory_gb, 1)
        if not long and whole_estimate <= whole_budget:
            return ProcessingPlan(
                mode="whole", sfreq=sfreq, n_times=n_times, channels=tuple(channels), context_s=self.context_s,
                pad_s=self.block_pad_s, grid_samples=1, contexts=((0, n_times),), groups=(tuple(channels),),
                memory_estimate_bytes=whole_estimate, memory_budget_bytes=whole_budget, n_jobs=1,
            )
        if not self.SUPPORTS_BLOCKS:
            raise MemoryError(
                f"{type(self).__name__} needs about {whole_estimate / gib:.2f} GB for this recording, above the budget of "
                f"{whole_budget / gib:.2f} GB, and cannot process it in blocks; raise max_memory_gb."
            )

        grid = self.block_grid_samples(sfreq)
        contexts = plan_contexts(n_times, sfreq, self.context_s, grid) if long else [(0, n_times)]
        pad = int(math.ceil(self.block_pad_s * sfreq)) if len(contexts) > 1 else 0
        reads = [read_range(core, n_times, pad, grid) for core in contexts]
        longest = max(stop - start for start, stop in reads)
        budget = memory_budget_bytes(self.max_memory_gb, self.n_jobs, self.MEMORY_BYTES_WORKER_PROCESS)
        fitting = [k for k in range(1, len(channels) + 1) if self.estimate_memory_bytes(k, longest, sfreq) <= budget]
        if not fitting:
            raise MemoryError(
                f"One channel of {longest / sfreq:.0f} s needs about {self.estimate_memory_bytes(1, longest, sfreq) / gib:.2f} GB, "
                f"above the budget of {budget / gib:.2f} GB per worker; raise max_memory_gb, lower n_jobs or lower context_s."
            )
        per_group = max(fitting)
        pooling = self.channel_pooling()
        if per_group < len(channels) and pooling is not None:
            raise MemoryError(
                f"The {len(channels)} channels of {longest / sfreq:.0f} s need about "
                f"{self.estimate_memory_bytes(len(channels), longest, sfreq) / gib:.2f} GB, above the budget of "
                f"{budget / gib:.2f} GB per worker, and cannot be split into channel groups: {pooling}. "
                "Raise max_memory_gb, lower n_jobs or lower context_s."
            )
        groups = channel_groups(channels, per_group)
        units = tuple(
            Unit(context=c, group=g, channels=group, core=core, read=read, sfreq=sfreq)
            for c, (core, read) in enumerate(zip(contexts, reads)) for g, group in enumerate(groups)
        )
        return ProcessingPlan(
            mode="contexts" if len(contexts) > 1 else "channel_groups", sfreq=sfreq, n_times=n_times,
            channels=tuple(channels), context_s=self.context_s, pad_s=self.block_pad_s, grid_samples=grid,
            contexts=tuple(contexts), groups=tuple(groups),
            memory_estimate_bytes=self.estimate_memory_bytes(len(channels), longest, sfreq),
            memory_budget_bytes=budget, n_jobs=self.n_jobs, units=units,
        )

    def score_unit(self, file_path: str | Path, unit: Unit, mode: str, out_path: str | Path) -> None:
        """Scores one unit of a block run and writes its partial file.

        The unit is read from the source file (read_unit), preprocessed and scored (with its block in
        contexts mode; as a whole recording of its channels in channel_groups mode), and window channels
        keep the aligned time of every window instead of the signal (detach_signal).

        Args:
            file_path: Source recording.
            unit: Unit to score.
            mode: Processing mode of the plan ("channel_groups" or "contexts").
            out_path: Destination of the partial NPZ.
        """
        prep = self.preprocess(read_unit(file_path, unit), file_path=file_path)
        scores = self.predict_scores(prep, block=unit.spec()) if mode == "contexts" else self.predict_scores(prep)
        write_unit_scores(out_path, {ch: detach_signal(cs, self.peak_search_s) for ch, cs in scores.channels.items()})

    def _score_units(
        self, file_path: Path, plan: ProcessingPlan, paths: OutputPaths, source: dict[str, Any]
    ) -> tuple[RecordingScores, ProcessingPlan]:
        """Scores every pending unit of a block run and merges the scores of the recording.

        Units completed by an earlier run of the same layout, run parameters and source file are
        skipped; the others are scored in n_jobs worker processes when n_jobs exceeds 1.

        Args:
            file_path: Source recording.
            plan: Processing plan of the recording.
            paths: Output locations of the recording.
            source: Source file description (size and modification time identify the file).

        Returns:
            The merged scores of the recording and the plan actually used: a resumed run keeps the
            units, and so the channel groups, of the interrupted run.

        Raises:
            ValueError: If n_jobs > 1 on a CUDA device.
        """
        directory = partial_directory(paths)
        record = {
            "layout": plan.layout(),
            "run_params": self._flatten_run_params(json.loads(json.dumps(self.get_run_params()))),
            "source": {"size_bytes": source["size_bytes"], "mtime": source["mtime"]},
        }
        done, units = prepare_partials(directory, record, plan.unit_records())
        if units != plan.unit_records():
            plan = plan.with_units(units)
        pending = [unit for unit in plan.units if unit.name not in done]
        if pending:
            print(f"-> {plan.mode}: {len(plan.units)} units ({len(plan.contexts)} contexts x {len(plan.groups)} channel groups), "
                  f"{len(pending)} to score")
        if self.n_jobs > 1 and len(pending) > 1:
            if self.uses_cuda():
                raise ValueError("Parallel units (n_jobs > 1) are not supported on CUDA; use n_jobs=1.")
            payload = pickle.dumps(self)
            with ProcessPoolExecutor(max_workers=min(self.n_jobs, len(pending)), initializer=_init_unit_worker, initargs=(payload,)) as pool:
                futures = [
                    pool.submit(_score_unit_in_worker, str(file_path), unit, plan.mode, str(directory / f"{unit.name}.npz"))
                    for unit in pending
                ]
                for future in futures:
                    future.result()
        else:
            for unit in pending:
                self.score_unit(file_path, unit, plan.mode, directory / f"{unit.name}.npz")
        files = {ch: [directory / f"{u.name}.npz" for u in plan.units if ch in u.channels] for ch in plan.channels}
        merged = MergedScores(list(plan.channels), files)
        return RecordingScores(channels=merged, duration_s=self.scored_duration_s(plan.n_times, plan.sfreq)), plan

    def predict_single_file(
        self,
        file_path: str | Path,
        output_root: str | Path,
        overwrite: bool = False,
        scored: bool = False,
        save_windows: bool = False
    ) -> OutputPaths | None:
        """Runs the full inference pipeline on one recording and writes its outputs.

        The BIDS events TSV, its sidecar and the detections JSON are always written. With scored set,
        predict_scores runs once and its output is written as well: <prefix>_scores.parquet (candidate
        events down to min(score_floor, prob_threshold), with their score in 'prob'),
        <prefix>_epochs.npz (one score per channel and epoch_s epoch) and its sidecar
        <prefix>_epochs.json. The thresholded outputs are events_at_threshold of the candidates at
        prob_threshold, identical to predict. save_windows additionally writes the raw window
        probabilities (<prefix>_windows.npz) of detectors with window scores. The formats are
        documented in docs/OUTPUTS.md.

        The processing mode comes from plan_processing (docs/ARCHITECTURE.md, Long recordings): a recording shorter
        than 2 * context_s that fits the memory budget is loaded and scored in one call; otherwise it is
        scored in units (normalization contexts times channel groups) read lazily from the source file,
        saved as partial files under detections/<model_name>/.partial/ (reused by a rerun with the same
        plan) and merged, so the outputs are written once per recording. The mode is recorded in the
        'processing' block of the provenance JSON.

        Args:
            file_path: Source recording.
            output_root: Root receiving the derivatives/ and detections/ trees.
            overwrite: Whether existing outputs are recomputed and parameter differences accepted.
            scored: Whether the scored outputs are written.
            save_windows: Whether scored runs also write the raw window probabilities.

        Returns:
            The OutputPaths of the recording (existing or newly written), or None on failure
            (including a recording that does not fit the memory budget or is sampled below the
            rate of the model, SourceRateError).

        Raises:
            RunParametersMismatchError: If the detections folder of model_name holds a params.json
                whose parameters differ from this detector's and overwrite is not set.
        """
        file_path = Path(file_path)

        try:
            paths = self.get_output_paths(file_path, output_root)
        except ValueError as path_err:
            print(f"Error processing {file_path.name}: {path_err}")
            return None

        self.check_run_compatible(paths.detections_root, overwrite)

        if self.outputs_complete(paths, scored, save_windows) and not overwrite:
            print(f"Skipping {file_path.name}: Outputs already exist in {paths.derivative_root}.")
            return paths

        print(f"\nProcessing File [{self.model_name}]: {file_path.name}")

        try:
            # Processing Plan from the header and the memory budget
            header = mne.io.read_raw(file_path, preload=False, verbose='ERROR')
            try:
                source = source_info(file_path, header)
                plan = self.plan_processing(header.n_times, float(header.info["sfreq"]), list(header.ch_names))
            finally:
                header.close()
            processing = plan.to_dict()

            if plan.mode == "whole":
                # Standardized Loading and Subclass Delegation
                raw = mne.io.read_raw(file_path, preload=True, verbose='ERROR')
                preprocessed_data = self.preprocess(raw, file_path=file_path)
                preprocessing = self.preprocessing_info(file_path, source, float(getattr(preprocessed_data, "info", raw.info)["sfreq"]))
                if scored:
                    self.write_outputs(paths, source, preprocessing, scores=self.predict_scores(preprocessed_data),
                                       save_windows=save_windows, overwrite=overwrite, processing=processing)
                else:
                    self.write_outputs(paths, source, preprocessing, events=self.predict(preprocessed_data),
                                       overwrite=overwrite, processing=processing)
                # Partial units of an earlier block run of this recording are no longer needed
                remove_partials(partial_directory(paths))
                return paths

            # Block Processing: units scored into partial files, then merged into one output set
            if overwrite:
                remove_partials(partial_directory(paths))
            scores, plan = self._score_units(file_path, plan, paths, source)
            processing = plan.to_dict()
            preprocessing = self.preprocessing_info(file_path, source, self.scoring_fs(plan.sfreq))
            if scored:
                self.write_outputs(paths, source, preprocessing, scores=scores, save_windows=save_windows,
                                   overwrite=overwrite, processing=processing)
            else:
                self.write_outputs(paths, source, preprocessing, events=self.events_from_scores(scores),
                                   overwrite=overwrite, processing=processing)
            remove_partials(partial_directory(paths))
            return paths

        except (MemoryError, SourceRateError) as refusal:
            # Refused by the memory budget or by the rate of the model: the message is enough
            print(f"Error processing {file_path.name}: {refusal}")
            return None
        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")
            traceback.print_exc()
            return None

    @classmethod
    def find_recordings(cls, bids_root: str | Path, subjects: list[str] | None = None) -> list[Path]:
        """Discovers the iEEG and EEG recordings of a BIDS dataset (ieddet.utils.bids.find_recordings).

        A recording is a file with an extension of SUPPORTED_EXTENSIONS whose stem ends in a suffix of
        RECORDING_SUFFIXES, anywhere under a sub-* folder; the derivatives folder is excluded.

        Args:
            bids_root: Root directory of the BIDS dataset.
            subjects: Optional subject filter, accepting either "01" or "sub-01" notation.

        Returns:
            Sorted list of recording paths.
        """
        return bids.find_recordings(bids_root, subjects, cls.SUPPORTED_EXTENSIONS)

    def predict_dataset(
        self,
        bids_root: str | Path,
        output_root: str | Path,
        overwrite: bool = False,
        subjects: list[str] | None = None,
        scored: bool = False,
        save_windows: bool = False
    ) -> dict[str, list[Path]]:
        """Runs predict_single_file on every recording of a BIDS dataset.

        Args:
            bids_root: Root directory of the BIDS dataset.
            output_root: Root receiving the derivatives/ and detections/ trees.
            overwrite: Whether to recompute recordings that already have outputs.
            subjects: Optional subject filter (e.g. held-out test subjects).
            scored: Whether to also write the scored events and epoch scores (see
                predict_single_file).
            save_windows: Whether scored runs also write the raw window probabilities.

        Returns:
            Dictionary mapping "processed", "skipped" and "failed" to recording paths.

        Raises:
            RunParametersMismatchError: If the run parameters differ from the stored params.json and
                overwrite is not set.
        """
        recordings = self.find_recordings(bids_root, subjects)
        summary: dict[str, list[Path]] = {"processed": [], "skipped": [], "failed": []}

        if not recordings:
            print(f"No recordings (suffixes {RECORDING_SUFFIXES}, extensions {self.SUPPORTED_EXTENSIONS}) found in {bids_root}.")
            return summary

        print(f"Found {len(recordings)} recordings in {bids_root}.")

        for idx, file_path in enumerate(recordings, start=1):
            print(f"\n[{idx}/{len(recordings)}]", end=" ")
            try:
                paths = self.get_output_paths(file_path, output_root)
                already_done = self.outputs_complete(paths, scored, save_windows) and not overwrite
            except ValueError:
                already_done = False

            result = self.predict_single_file(file_path, output_root, overwrite=overwrite, scored=scored, save_windows=save_windows)

            if result is None:
                summary["failed"].append(file_path)
            elif already_done:
                summary["skipped"].append(file_path)
            else:
                summary["processed"].append(file_path)

        print(
            f"\n[{self.model_name}] Dataset Summary: "
            f"{len(summary['processed'])} processed, "
            f"{len(summary['skipped'])} skipped, "
            f"{len(summary['failed'])} failed."
        )
        for file_path in summary["failed"]:
            print(f"  Failed: {file_path.name}")

        return summary


def partial_directory(paths: OutputPaths) -> Path:
    """Returns the folder of the partial unit files of a recording processed in blocks.

    Args:
        paths: Output locations of the recording.

    Returns:
        detections/<model_name>/.partial/<prefix>.
    """
    prefix = paths.detections_json.name[: -len("_detections.json")]
    return paths.detections_root / PARTIAL_DIR / prefix


def _init_unit_worker(payload: bytes) -> None:
    """Initializes a worker process of a parallel block run.

    The thread-count variables are set to 1 before the detector modules are imported by
    unpickling, then the detector is stored in _WORKER_DETECTOR (and torch limited to one thread
    when loaded).

    Args:
        payload: Pickled detector.
    """
    global _WORKER_DETECTOR
    for variable in _THREAD_VARIABLES:
        os.environ[variable] = "1"
    _WORKER_DETECTOR = pickle.loads(payload)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)


def _score_unit_in_worker(file_path: str, unit: Unit, mode: str, out_path: str) -> str:
    """Scores one unit in a worker process with the detector received by _init_unit_worker.

    Args:
        file_path: Source recording.
        unit: Unit to score.
        mode: Processing mode of the plan.
        out_path: Destination of the partial NPZ.

    Returns:
        The name of the unit.
    """
    _WORKER_DETECTOR.score_unit(file_path, unit, mode, out_path)
    return unit.name


def constructor_params(cls: type[BaseIEDDetector]) -> set[str]:
    """Returns the keyword arguments accepted by the constructors of a detector class and its bases.

    Args:
        cls: Detector class.

    Returns:
        Names of the named constructor parameters over the MRO (self, *args and **kwargs excluded).
    """
    names: set[str] = set()
    for klass in cls.__mro__:
        if "__init__" not in vars(klass):
            continue
        for name, param in inspect.signature(klass.__init__).parameters.items():
            if name != "self" and param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                names.add(name)
    return names
