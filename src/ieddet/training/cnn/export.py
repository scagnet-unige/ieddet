"""Export of the outputs of the CNN trainer (ieddet.training.cnn) as scored detector runs.

The trainer writes raw sliding-window probabilities only: for every unit (band, tf_mode,
norm_mode, loss) and fold k, the fold model scores the recordings of its validation subjects
(runs/<unit>/fold_<k>/val_probs.parquet) and of its held-out subjects
(fold_<k>/test_probs.parquet). The aggregated copies in results/ hold the same rows with the unit
and fold as columns. This module turns them into the event and score formats of the detector
pipeline:

    load_bench_results       configuration, tables and per-unit probabilities of a run
    preprocessed_signals     signal used for peak alignment, as preprocessed by the trainer
    recording_scores         RecordingScores of one recording, as
                             CNNResNetDetector.predict_scores
    scored_events            candidate events (CNNResNetDetector.candidate_events) per fold and
                             recording
    cached_scored_events     scored_events of one unit and split, cached as Parquet

Leave-one-subject-out runs (split scheme 'loso') hold one fold per subject:
fold_<k>/test_probs.parquet is the held-out subject scored by its model and
fold_<k>/val_probs.parquet the inner validation subjects of the fold, the reference of the
calibration of that model; runs/<unit>/final/ holds the deployment model and the probabilities of
its own inner validation subjects.

    export_loso_unit         held-out scores of every fold model as one scored run (raw
                             probabilities)
    loso_rate_transforms     detection-rate transform of every fold model, fitted on the
                             candidates of its inner validation subjects, by held-out subject
    final_rate_transform     the same for the deployment model
    export_loso_rate_run     the raw run mapped to the detection-rate scale
                             (ieddet.calibration.write_rate_run)
    cnn_fold_file            the folds and deployment split of the run, as a fold file of
                             ieddet.training.folds (the folds LightGBM is trained on)

ieddet-calibrate cnn runs export_loso_unit, loso_rate_transforms and export_loso_rate_run;
ieddet-package cnn uses final_rate_transform.

Event extraction goes through a weightless CNNResNetDetector carrying the unit parameters
(bench_detector), so the bench analysis applies the same event-time rule as the pipeline.
"""
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from ieddet.calibration import write_rate_run
from ieddet.detectors.base import BaseIEDDetector, OutputPaths
from ieddet.detectors.cnn import CNNResNetDetector
from ieddet.ensemble.transform import RateTransform, common_floor, fit_reference_transform
from ieddet.utils.bids import validate_raters
from ieddet.utils.bids import recording_key
from ieddet.utils.cnn_unit import Band, Unit, base_tf_mode
from ieddet.utils.io import EVENT_COLUMNS, write_json_atomic
from ieddet.utils.postprocess import EVENT_TIME_RULE
from ieddet.utils.provenance import source_info
from ieddet.utils.scores import ChannelScores, RecordingScores


UNIT_KEYS: list[str] = ["band", "tf_mode", "norm_mode", "loss"]
PROB_SPLITS: tuple[str, ...] = ("val", "test")
TABLES: tuple[str, ...] = ("summary", "fold_metrics", "fold_histories", "folds", "windows", "cost")

# Fold label of the probabilities of the final model (final stage in mode inner_val)
FINAL_FOLD: int = -1

# Lowest probability kept as a candidate event (bottom of the 0.01-0.99 threshold grid)
DEFAULT_FLOOR: float = 0.01


def unit_rater(unit: Unit) -> str:
    """Returns the rater name of a unit: '<tf_mode>|<norm_mode>|<loss>' (the band is constant in the grid).

    Args:
        unit: Bench unit.

    Returns:
        The rater name.
    """
    return f"{unit.tf_mode}|{unit.norm_mode}|{unit.loss}"


def unit_slug(unit: Unit) -> str:
    """Returns a file-name-safe identifier of a unit ('/' replaced by '__').

    Args:
        unit: Bench unit.

    Returns:
        The identifier.
    """
    return unit.id.replace("/", "__")


def recording_prefix(path: str | Path) -> str:
    """Returns the BIDS file name without the _ieeg suffix and extension, as in the bench 'recording' column.

    Args:
        path: Recording file.

    Returns:
        The prefix.
    """
    return Path(path).name.rsplit("_ieeg", 1)[0]


@dataclass(frozen=True)
class BenchResults:
    """One benchmark run: the resolved configuration, the result tables and the probability location.

    Probabilities are read per unit (probs), from the per-fold files under runs_dir when present,
    otherwise from the aggregated Parquet files in results_dir.

    Attributes:
        root: Work directory (or results folder) of the run.
        results_dir: Folder of the result tables.
        runs_dir: Folder of the per-fold runs, or None.
        config: Resolved bench configuration (config_resolved.yaml).
        tables: Result tables of TABLES that exist, by name.
    """
    root: Path
    results_dir: Path
    runs_dir: Path | None
    config: dict[str, Any]
    tables: dict[str, pd.DataFrame]

    @property
    def window_s(self) -> float:
        """Window length of the benchmark in seconds."""
        return float(self.config["window_s"])

    @property
    def overlap(self) -> float:
        """Overlap fraction of consecutive windows."""
        return float(self.config["overlap"])

    @property
    def scheme(self) -> str:
        """Fold scheme of the run: 'kfold' (runs before the key existed included) or 'loso'."""
        return str(self.config.get("scheme", "kfold"))

    @property
    def n_folds(self) -> int:
        """Number of cross-validation folds (in the 'loso' scheme, the held-out subjects of folds.csv)."""
        if self.scheme == "loso":
            return len(self.loso_folds())
        return int(self.config["n_folds"])

    def loso_folds(self) -> dict[int, dict[str, list[str]]]:
        """Returns the subjects of every fold of a leave-one-subject-out run.

        Returns:
            Mapping from fold to {'test': [held-out subject], 'val': inner validation subjects}, from
            results/folds.csv.

        Raises:
            ValueError: If the run is not leave-one-subject-out, or a fold does not hold out exactly
                one subject.
        """
        if self.scheme != "loso":
            raise ValueError(f"{self.root} is a '{self.scheme}' run, not a leave-one-subject-out run.")
        folds = self.tables["folds"]
        out: dict[int, dict[str, list[str]]] = {}
        for (fold, role), group in folds.groupby(["fold", "role"]):
            out.setdefault(int(fold), {"test": [], "val": []})[str(role)] = sorted(group["subject"].astype(str))
        bad = [fold for fold, roles in out.items() if len(roles["test"]) != 1]
        if bad:
            raise ValueError(f"Folds {bad} of {self.root} do not hold out exactly one subject.")
        return dict(sorted(out.items()))

    def final_metrics(self, unit: Unit) -> dict[str, Any]:
        """Reads the metrics.json of the final model of a unit.

        Args:
            unit: Bench unit.

        Returns:
            Its contents.

        Raises:
            FileNotFoundError: Without runs_dir or final metrics.
        """
        path = self._final_dir(unit) / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"No final model metrics: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def final_probs(self, unit: Unit) -> pd.DataFrame:
        """Reads the probabilities of the final model on its inner validation subjects (final mode inner_val).

        Args:
            unit: Bench unit.

        Returns:
            Table with the columns of _prob_table, fold FINAL_FOLD.

        Raises:
            FileNotFoundError: Without runs_dir or final/val_probs.parquet.
        """
        path = self._final_dir(unit) / "val_probs.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"No final validation probabilities: {path}")
        return _prob_table(pd.read_parquet(path).assign(fold=FINAL_FOLD))

    def final_weights(self, unit: Unit) -> Path:
        """Returns the weights file of the final model of a unit.

        Args:
            unit: Bench unit.

        Returns:
            runs/<unit>/final/model.pth.

        Raises:
            FileNotFoundError: Without runs_dir or final weights (downloads without weights).
        """
        path = self._final_dir(unit) / "model.pth"
        if not path.is_file():
            raise FileNotFoundError(f"No final model weights: {path}")
        return path

    def _final_dir(self, unit: Unit) -> Path:
        """Returns the final folder of a unit.

        Args:
            unit: Bench unit.

        Returns:
            runs/<unit>/final.

        Raises:
            FileNotFoundError: Without runs_dir.
        """
        if self.runs_dir is None:
            raise FileNotFoundError(f"{self.root} has no runs/ folder.")
        return self.runs_dir / unit.band.id / unit.tf_mode / unit.norm_mode / unit.loss / "final"

    @property
    def bands(self) -> dict[str, Band]:
        """Bands of the grid by id ('1-100Hz')."""
        bands = (Band(float(b["fmin"]), float(b["fmax"])) for b in self.config["bands"])
        return {band.id: band for band in bands}

    def units(self) -> list[Unit]:
        """Returns the units listed in summary.csv, in file order."""
        summary = self.tables["summary"]
        return [
            Unit(self.bands[row.band], row.tf_mode, row.norm_mode, row.loss)
            for row in summary[UNIT_KEYS].itertuples(index=False)
        ]

    def unit(self, name: str) -> Unit:
        """Finds a unit by rater name ('cwt|legacy|bce') or id ('1-100Hz/cwt/legacy/bce').

        Args:
            name: Rater name or unit id.

        Returns:
            The unit.

        Raises:
            KeyError: If no unit matches.
        """
        for unit in self.units():
            if name in (unit.id, unit_rater(unit)):
                return unit
        raise KeyError(f"No unit '{name}' in {self.results_dir / 'summary.csv'}.")

    def fold_files(self, unit: Unit, split: str) -> list[tuple[int, Path]]:
        """Lists the per-fold probability files of a unit.

        Args:
            unit: Bench unit.
            split: 'val' or 'test'.

        Returns:
            (fold, path) pairs; empty without runs_dir.
        """
        if self.runs_dir is None:
            return []
        unit_dir = self.runs_dir / unit.band.id / unit.tf_mode / unit.norm_mode / unit.loss
        return [(fold, unit_dir / f"fold_{fold}" / f"{split}_probs.parquet") for fold in range(1, self.n_folds + 1)]

    def probs(self, unit: Unit, split: str) -> pd.DataFrame:
        """Reads the window probabilities of one unit on one split.

        Rows keep the stored window order within each (fold, recording, channel).

        Args:
            unit: Bench unit.
            split: 'val' (out of fold) or 'test' (every fold model on the test subjects).

        Returns:
            Table with the columns fold (int), recording, subject and channel (str),
            center_s (float64) and prob (float32, from the stored float16 or float32).

        Raises:
            ValueError: If split is unknown.
            FileNotFoundError: If a per-fold file of the unit is missing.
        """
        if split not in PROB_SPLITS:
            raise ValueError(f"split must be one of {PROB_SPLITS}, got {split!r}.")
        files = self.fold_files(unit, split)
        if files:
            missing = [path.as_posix() for _, path in files if not path.exists()]
            if missing:
                raise FileNotFoundError(f"Missing probability files of {unit.id}: {missing}")
            frames = [pd.read_parquet(path).assign(fold=fold) for fold, path in files]
            table = pd.concat(frames, ignore_index=True)
        else:
            filters = [(key, "==", value) for key, value in zip(UNIT_KEYS, (unit.band.id, unit.tf_mode, unit.norm_mode, unit.loss))]
            table = pq.read_table(self.results_dir / f"{split}_probs.parquet", filters=filters).to_pandas()
        return _prob_table(table)


def _prob_table(table: pd.DataFrame) -> pd.DataFrame:
    """Normalizes a probability table to the columns fold, recording, subject, channel, center_s and prob.

    Args:
        table: Rows of a probability file with a fold column.

    Returns:
        fold (int), recording, subject and channel (str), center_s (float64) and prob (float32, from
        the stored float16 or float32), sorted by fold, recording, channel and center_s (stable).
    """
    out = pd.DataFrame({
        "fold": table["fold"].astype(int),
        "recording": table["recording"].astype(str),
        "subject": table["subject"].astype(str),
        "channel": table["channel"].astype(str),
        "center_s": table["center_s"].astype(np.float64),
        "prob": table["prob"].astype(np.float32),
    })
    return out.sort_values(["fold", "recording", "channel", "center_s"], kind="stable").reset_index(drop=True)


def load_bench_results(bench_dir: str | Path) -> BenchResults:
    """Loads a benchmark run.

    The source is its work directory (holding results/ and runs/) or a results folder alone (e.g.
    the smoke example). The tables of TABLES are read when present (summary gains a 'rater'
    column); probabilities are read on demand by BenchResults.probs.

    Args:
        bench_dir: Work directory or results folder.

    Returns:
        The benchmark run.
    """
    bench_dir = Path(bench_dir)
    if (bench_dir / "results").is_dir():
        results_dir = bench_dir / "results"
        runs_dir = bench_dir / "runs" if (bench_dir / "runs").is_dir() else None
    else:
        results_dir, runs_dir = bench_dir, None
    with open(results_dir / "config_resolved.yaml", "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    tables = {name: pd.read_csv(results_dir / f"{name}.csv") for name in TABLES if (results_dir / f"{name}.csv").exists()}
    if "summary" in tables:
        summary = tables["summary"]
        summary.insert(0, "rater", summary["tf_mode"] + "|" + summary["norm_mode"] + "|" + summary["loss"])
    return BenchResults(root=bench_dir, results_dir=results_dir, runs_dir=runs_dir, config=config, tables=tables)


@dataclass
class RecordingSignal:
    """Preprocessed signal of one recording, as used by the server, with its provenance blocks.

    Attributes:
        path: Source recording.
        fs: Sampling frequency of the preprocessed signal in Hz.
        ch_names: Channel names, in row order.
        signal: Preprocessed signal (n_channels, n_samples), float64 rounded through float32.
        source: Source file description (ieddet.utils.provenance.source_info).
        preprocessing: Preprocessing block of the provenance JSON.
    """
    path: Path
    fs: float
    ch_names: list[str]
    signal: np.ndarray
    source: dict[str, Any]
    preprocessing: dict[str, Any]

    @property
    def duration_s(self) -> float:
        """Duration of the preprocessed signal in seconds."""
        return self.signal.shape[1] / self.fs


def bench_detector(
    results: BenchResults,
    unit: Unit,
    model_name: str = "bench",
    prob_threshold: float = 0.5,
    score_floor: float = DEFAULT_FLOOR
) -> CNNResNetDetector:
    """Builds a weightless CNNResNetDetector carrying the parameters of a unit.

    The parameters are the band, TF technique and its parameters, normalization, window, overlap
    and batch size of the run (the loss and the other training settings are recorded in the run's
    configuration, not in the detector). The detector is used to extract events and write
    outputs with the pipeline rules; it cannot predict.

    Args:
        results: Benchmark run.
        unit: Bench unit.
        model_name: Model name of the outputs.
        prob_threshold: Threshold of the thresholded outputs.
        score_floor: Lowest probability kept as a candidate.

    Returns:
        The detector, on CPU.
    """
    config = results.config
    params = dict((config.get("tf_params") or {}).get(unit.tf_mode) or {})
    params.pop("base", None)
    if "nv" in params:
        params["cwt_nv"] = int(params.pop("nv"))
    if "superlet_ord" in params:
        params["superlet_ord"] = tuple(params["superlet_ord"])
    return CNNResNetDetector(
        model_name=model_name,
        prob_threshold=prob_threshold,
        score_floor=score_floor,
        window_s=float(config["window_s"]),
        overlap=float(config["overlap"]),
        apply_notch=bool(config["apply_notch"]),
        fmin=unit.band.fmin,
        fmax=unit.band.fmax,
        tf_mode=base_tf_mode(config.get("tf_params") or {}, unit.tf_mode),
        norm_mode=unit.norm_mode,
        batch_size=int(config["batch_size"]),
        device="cpu",
        **params,
    )


def preprocessed_signals(
    bids_root: str | Path,
    band: Band,
    recordings: list[str] | None = None,
    apply_notch: bool = True
) -> dict[str, RecordingSignal]:
    """Preprocesses the signal used for peak alignment of every recording, as on the server.

    The preprocessing is CNNResNetDetector(fmin, fmax).preprocess (notch filtering and resampling
    to 2.5 * fmax), rounded through float32 as stored in the bench cache (signal.npy). On the
    annotated dataset this reproduces the cached server signal bit for bit.

    Args:
        bids_root: BIDS dataset classified by the bench.
        band: Band of the units (only fmax matters for the preprocessing).
        recordings: Recording prefixes to load (bench 'recording' column); all when None.
        apply_notch: Notch setting of the bench configuration.

    Returns:
        Mapping from recording prefix to RecordingSignal.

    Raises:
        FileNotFoundError: If a requested recording is absent from the dataset.
    """
    paths = {recording_prefix(p): p for p in BaseIEDDetector.find_recordings(bids_root)}
    wanted = sorted(paths) if recordings is None else list(recordings)
    missing = sorted(set(wanted) - set(paths))
    if missing:
        raise FileNotFoundError(f"Recordings absent from {bids_root}: {missing}")
    detector = CNNResNetDetector(model_name="bench_signal", fmin=band.fmin, fmax=band.fmax, apply_notch=apply_notch, device="cpu")

    signals: dict[str, RecordingSignal] = {}
    for recording in wanted:
        path = paths[recording]
        raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
        source = source_info(path, raw)
        preprocessed = detector.preprocess(raw, file_path=path)
        fs = float(preprocessed.info["sfreq"])
        signals[recording] = RecordingSignal(
            path=path, fs=fs, ch_names=list(preprocessed.ch_names),
            signal=preprocessed.get_data().astype(np.float32).astype(np.float64),
            source=source, preprocessing=detector.preprocessing_info(path, source, fs),
        )
    return signals


def recording_scores(probs: pd.DataFrame, signal: RecordingSignal, window_s: float) -> RecordingScores:
    """Builds the RecordingScores of one recording from the window probabilities of one fold.

    The fold may be the ensemble. Channels follow the order of the signal, as
    CNNResNetDetector.predict_scores returns them; channels without windows get empty scores.

    Args:
        probs: Probabilities of one fold and recording.
        signal: Preprocessed signal of the recording.
        window_s: Window length in seconds.

    Returns:
        The scores of the recording.

    Raises:
        ValueError: If the table holds several folds or recordings, or channels absent from the
            signal.
    """
    for column in ("fold", "recording"):
        if probs[column].nunique() > 1:
            raise ValueError(f"recording_scores expects one {column}, got {sorted(probs[column].unique())}.")
    unknown = sorted(set(probs["channel"]) - set(signal.ch_names))
    if unknown:
        raise ValueError(f"Channels absent from the preprocessed signal of {signal.path.name}: {unknown}")
    by_channel = {ch: g for ch, g in probs.groupby("channel", sort=False)}
    channels: dict[str, ChannelScores] = {}
    for idx, ch in enumerate(signal.ch_names):
        g = by_channel.get(ch)
        if g is None or g.empty:
            channels[ch] = ChannelScores(kind="window", times=np.empty(0), scores=np.empty(0), window_s=window_s)
            continue
        g = g.sort_values("center_s", kind="stable")
        channels[ch] = ChannelScores(
            kind="window", times=g["center_s"].to_numpy(dtype=np.float64), scores=g["prob"].to_numpy(dtype=np.float64),
            window_s=window_s, signal=signal.signal[idx], fs=signal.fs,
        )
    return RecordingScores(channels=channels, duration_s=signal.duration_s)


def scored_events(
    probs: pd.DataFrame,
    signals: dict[str, RecordingSignal],
    detector: CNNResNetDetector,
    rater: str,
    floor: float = DEFAULT_FLOOR
) -> pd.DataFrame:
    """Extracts the candidate events of every (fold, recording) of a probability table.

    Events at or above floor are extracted by detector.candidate_events (peak-aligned NMS of the
    pipeline). Because NMS is nested, the events at any threshold t >= floor are the rows with
    prob >= t.

    Args:
        probs: Probability table.
        signals: Preprocessed signal of every recording.
        detector: Detector of bench_detector.
        rater: Rater name of the events.
        floor: Lowest probability of a candidate.

    Returns:
        Event table of ieddet.evaluation.loading (EVENT_COLUMNS, recording as recording_key) plus the
        fold, sorted by recording, channel and onset.
    """
    frames = []
    for (fold, recording), g in probs.groupby(["fold", "recording"], sort=True):
        signal = signals[recording]
        events = detector.candidate_events(recording_scores(g, signal, detector.window_s), floor)
        if not events:
            continue
        df = pd.DataFrame(events)
        frames.append(pd.DataFrame({
            "rater": rater, "recording": recording_key(recording), "subject": g["subject"].iloc[0],
            "channel": df["channel"].astype(str), "onset": df["onset"].astype(float), "duration": df["duration"].astype(float),
            "prob": df["prob"].astype(float), "is_IED": df["is_IED"].astype(bool), "is_HFO": df["is_HFO"].astype(bool),
            "fold": int(fold),
        }))
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in EVENT_COLUMNS + ["fold"]})
    return pd.concat(frames, ignore_index=True).sort_values(["recording", "channel", "onset"], kind="stable").reset_index(drop=True)


def cached_scored_events(
    results: BenchResults,
    unit: Unit,
    split: str,
    signals: dict[str, RecordingSignal],
    cache_dir: str | Path | None = None,
    floor: float = DEFAULT_FLOOR
) -> pd.DataFrame:
    """Returns the scored_events of one unit on one split, cached as Parquet.

    The events are read from cache_dir/peaks/<unit>_<split>.parquet when its sidecar records the
    same extraction settings (floor, NMS distance, peak search radius, event-time rule, window and
    bench root), and computed and cached otherwise. Without cache_dir they are computed every time.

    Args:
        results: Benchmark run.
        unit: Bench unit.
        split: 'val' (validation subjects of every fold) or 'test' (held-out subjects).
        signals: Preprocessed signal of every recording.
        cache_dir: Cache folder, or None for no cache.
        floor: Lowest probability of a candidate.

    Returns:
        The candidate events with their fold.
    """
    detector = bench_detector(results, unit, score_floor=floor)
    if cache_dir is None:
        return scored_events(results.probs(unit, split), signals, detector, unit_rater(unit), floor)
    settings = {
        "bench_root": results.root.as_posix(), "unit": unit.id, "split": split, "floor": floor,
        "window_s": detector.window_s, "nms_min_distance_s": detector.nms_min_distance_s,
        "peak_search_s": detector.peak_search_s, "event_time_rule": EVENT_TIME_RULE,
    }
    peaks_dir = Path(cache_dir) / "peaks"
    data_path = peaks_dir / f"{unit_slug(unit)}_{split}.parquet"
    sidecar_path = data_path.with_suffix(".json")
    if data_path.exists() and sidecar_path.exists():
        with open(sidecar_path, "r", encoding="utf-8") as fh:
            if json.load(fh) == settings:
                return pd.read_parquet(data_path)

    events = scored_events(results.probs(unit, split), signals, detector, unit_rater(unit), floor)
    peaks_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = data_path.with_name(data_path.name + ".tmp")
    events.to_parquet(tmp_path, index=False, engine="pyarrow")
    os.replace(tmp_path, data_path)
    write_json_atomic(sidecar_path, settings)
    return events


def loso_scheme(results: BenchResults) -> str:
    """Returns the cv_scheme label of a leave-one-subject-out run, e.g. 'loso25_inner4'.

    Args:
        results: Leave-one-subject-out benchmark run.

    Returns:
        'loso<folds>_inner<inner validation subjects per fold>'.
    """
    return f"loso{results.n_folds}_inner{int(results.config['inner_val_subjects'])}"


def loso_fold_params(results: BenchResults) -> dict[str, dict[str, Any]]:
    """Returns the fold and inner validation subjects of every held-out subject, for params.json.

    Args:
        results: Leave-one-subject-out benchmark run.

    Returns:
        Mapping from held-out subject to {'fold', 'inner_val'}.
    """
    return {roles["test"][0]: {"fold": fold, "inner_val": roles["val"]} for fold, roles in results.loso_folds().items()}


def export_loso_unit(
    results: BenchResults,
    unit: Unit,
    signals: dict[str, RecordingSignal],
    output_root: str | Path,
    model_name: str,
    prob_threshold: float,
    score_floor: float = DEFAULT_FLOOR,
    overwrite: bool = False
) -> list[OutputPaths]:
    """Writes the held-out scores of a leave-one-subject-out unit as one scored run (raw probabilities).

    Every subject is scored by the model of the fold that held it out (fold_<k>/test_probs.parquet),
    and every recording is written through write_outputs of a bench_detector (thresholded events at
    prob_threshold, candidate events down to score_floor, epoch scores and provenance).
    params.json also records cv_scheme (loso_scheme), the bench root, the unit, an empty list of test
    subjects (every subject is a calibration subject of the nested thresholds) and the fold and inner
    validation subjects of every subject (loso_folds). Recordings with complete outputs are skipped
    unless overwrite is set.

    Args:
        results: Leave-one-subject-out benchmark run.
        unit: Bench unit.
        signals: Preprocessed signal of every recording.
        output_root: Root receiving the derivatives/ and detections/ trees.
        model_name: Model name of the run.
        prob_threshold: Threshold of the thresholded outputs.
        score_floor: Lowest probability kept as a candidate.
        overwrite: Whether existing outputs are replaced.

    Returns:
        The output paths of every recording.

    Raises:
        ValueError: If the run is not leave-one-subject-out, or the held-out probabilities of a fold
            hold another subject than its held-out subject.
    """
    folds = results.loso_folds()
    test = results.probs(unit, "test")
    for fold, roles in folds.items():
        subjects = sorted(test.loc[test["fold"] == fold, "subject"].unique())
        if subjects != roles["test"]:
            raise ValueError(f"Fold {fold} of {unit.id} scores {subjects}, not its held-out subject {roles['test']}.")
    detector = bench_detector(results, unit, model_name=model_name, prob_threshold=prob_threshold, score_floor=score_floor)
    extra_params = {
        "cv_scheme": loso_scheme(results),
        "bench_root": results.root.as_posix(),
        "bench_unit": unit.id,
        "test_subjects": [],
        "loso_folds": loso_fold_params(results),
    }
    if results.config.get("channel_mask"):
        extra_params["channel_mask"] = results.config["channel_mask"]

    written: list[OutputPaths] = []
    for recording, g in test.groupby("recording", sort=True):
        signal = signals[recording]
        paths = detector.get_output_paths(signal.path, output_root)
        detector.check_run_compatible(paths.detections_root, overwrite)
        if detector.outputs_complete(paths, scored=True) and not overwrite:
            written.append(paths)
            continue
        scores = recording_scores(g, signal, detector.window_s)
        detector.write_outputs(paths, signal.source, signal.preprocessing, scores=scores, overwrite=overwrite, extra_params=extra_params)
        written.append(paths)
    return written


def _valid_candidates(events: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """Keeps the candidate events of inventoried recordings and channels that are not flagged as HFO.

    Args:
        events: Scored events (scored_events).
        inventory: Recording inventory.

    Returns:
        The kept events, as the evaluation loads a scored run (ieddet.utils.io.load_scores_file,
        ieddet.utils.bids.validate_raters).
    """
    events = events[~events["is_HFO"].astype(bool)]
    return events.drop(index=validate_raters(events, inventory).index)


def loso_rate_transforms(
    results: BenchResults,
    unit: Unit,
    signals: dict[str, RecordingSignal],
    inventory: pd.DataFrame,
    cache_dir: str | Path | None = None,
    floor: float = DEFAULT_FLOOR
) -> dict[str, RateTransform]:
    """Fits the detection-rate transform of every fold model of a leave-one-subject-out unit.

    The transform of fold k is fitted on the candidate events of its inner validation subjects
    scored by its model (fold_<k>/val_probs.parquet), down to floor, and their inventoried
    channel-minutes (ieddet.ensemble.transform.fit_reference_transform). It never uses the held-out subject of
    the fold nor any annotation.

    Args:
        results: Leave-one-subject-out benchmark run.
        unit: Bench unit.
        signals: Preprocessed signal of every recording.
        inventory: Recording inventory of the dataset.
        cache_dir: Cache folder of the scored events (cached_scored_events), or None.
        floor: Score floor of the candidates.

    Returns:
        Mapping from held-out subject to the transform of the model that scores it.
    """
    candidates = _valid_candidates(cached_scored_events(results, unit, "val", signals, cache_dir, floor), inventory)
    return {
        roles["test"][0]: fit_reference_transform(candidates[candidates["fold"] == fold], inventory, roles["val"], floor)
        for fold, roles in results.loso_folds().items()
    }


def final_rate_transform(
    results: BenchResults,
    unit: Unit,
    signals: dict[str, RecordingSignal],
    inventory: pd.DataFrame,
    floor: float = DEFAULT_FLOOR
) -> RateTransform:
    """Fits the detection-rate transform of the final model of a unit (final stage in mode inner_val).

    Args:
        results: Benchmark run with a final model in mode inner_val.
        unit: Bench unit.
        signals: Preprocessed signal of every recording.
        inventory: Recording inventory of the dataset.
        floor: Score floor of the candidates.

    Returns:
        The transform fitted on the candidates of the final model on its inner validation subjects.

    Raises:
        ValueError: If the final model was not trained in mode inner_val.
    """
    metrics = results.final_metrics(unit)
    if metrics.get("mode") != "inner_val":
        raise ValueError(f"The final model of {unit.id} was not trained with inner validation subjects.")
    detector = bench_detector(results, unit, score_floor=floor)
    events = scored_events(results.final_probs(unit), signals, detector, unit_rater(unit), floor)
    return fit_reference_transform(_valid_candidates(events, inventory), inventory, list(metrics["val_subjects"]), floor)


def export_loso_rate_run(
    results: BenchResults,
    transforms: Mapping[str, RateTransform],
    output_root: str | Path,
    source_name: str,
    model_name: str,
    threshold: float,
    overwrite: bool = False
) -> list[Path]:
    """Writes an exported leave-one-subject-out run on the detection-rate scale.

    Every subject is mapped through the transform of its fold model (loso_rate_transforms) and
    clipped at the common floor of the fold models (ieddet.ensemble.transform.common_floor); the run inherits the
    params.json of the source run (scheme, folds) with the calibration block of
    calibration.write_rate_run.

    Args:
        results: Leave-one-subject-out benchmark run of the source run.
        transforms: Transform of every held-out subject.
        output_root: Root holding the derivatives/ and detections/ trees.
        source_name: Name of the run written by export_loso_unit.
        model_name: Name of the calibrated run.
        threshold: Threshold in z of the thresholded outputs.
        overwrite: Whether an existing calibrated run is replaced.

    Returns:
        The scored events files written.

    Raises:
        ValueError: If the transforms do not cover the held-out subjects of the run.
    """
    held_out = sorted(roles["test"][0] for roles in results.loso_folds().values())
    if sorted(transforms) != held_out:
        raise ValueError(f"The transforms cover {sorted(transforms)}, not the held-out subjects {held_out}.")
    return write_rate_run(output_root, source_name, model_name, transforms, common_floor(transforms), threshold,
                          extra_params={"reference": "inner validation subjects of the fold model of every subject"},
                          overwrite=overwrite)


def cnn_fold_file(results: BenchResults, unit: Unit) -> dict[str, Any]:
    """Returns the folds and the deployment split of a leave-one-subject-out run as a fold file.

    The held-out and inner validation subjects of every fold are those of results/folds.csv
    (BenchResults.loso_folds), the training subjects the others; the deployment split is that of
    the final model of the unit (final/metrics.json, mode inner_val). LightGBM trained on this file
    (ieddet-train lgbm, loso.folds) uses the subjects of the CNN in every fold.

    Args:
        results: Leave-one-subject-out benchmark run.
        unit: Bench unit of the final model.

    Returns:
        The contents of the fold file (ieddet.training.folds.write_fold_file).

    Raises:
        ValueError: If the final model was not trained with inner validation subjects.
    """
    folds = results.loso_folds()
    subjects = sorted({s for roles in folds.values() for s in roles["test"]})
    final = results.final_metrics(unit)
    if final.get("mode") != "inner_val":
        raise ValueError(f"The final model of {unit.id} was not trained with inner validation subjects.")
    return {
        "source": f"folds of the leave-one-subject-out CNN run {results.root.name} (unit {unit.id}): results/folds.csv "
                  "and the final model. Fold k holds out the k-th subject in sorted order.",
        "folds": [
            {"train": [s for s in subjects if s not in roles["val"] and s not in roles["test"]], "val": roles["val"], "test": roles["test"]}
            for _, roles in sorted(folds.items())
        ],
        "final": {"train": sorted(final["train_subjects"]), "val": sorted(final["val_subjects"])},
    }
