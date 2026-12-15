"""Writers and readers of the pipeline outputs (formats in docs/OUTPUTS.md).

Covers the BIDS events TSV and sidecar, the detections JSON, the scored candidate events
(Parquet), the epoch scores (NPZ and sidecar), the raw window probabilities (NPZ), and
converters of the manual annotations. Every file is written to a temporary name and moved into
place (_atomic_write), so an interrupted run never leaves a truncated file that would count as
complete.

The events JSON (detections or manual annotations) and the scored events are also read into the
long event table of the evaluation (load_events_json, load_scores_file): one row per event with the
columns of EVENT_COLUMNS and the source name in the 'rater' column. The pipelines read their
inputs with them, and ieddet.evaluation.loading re-exports them.
"""
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import IO, Any, Callable

from ieddet.utils.bids import parse_entities, recording_key
from ieddet.utils.schemas import EventFrame, ScoredEventFrame
from ieddet.utils.scores import EpochScores

# Columns of the long event table: one row per event of a rater (a detector run or the annotations)
EVENT_COLUMNS: list[str] = ["rater", "recording", "subject", "channel", "onset", "duration", "prob", "is_IED", "is_HFO"]


def _atomic_write(path: str | Path, writer: Callable[[IO], None], mode: str = "w", newline: str | None = None) -> str:
    """Writes a file through a temporary sibling and os.replace.

    The target is either absent (or the previous complete file) or fully written: a crash or an
    error in writer never leaves a truncated file counted as an output. The temporary file
    '<name>.tmp' is removed on error and the error is re-raised.

    Args:
        path: Destination path.
        writer: Callable receiving the open temporary file (binary when mode contains "b", UTF-8
            text otherwise) and writing the content.
        mode: Open mode of the temporary file ("w" or "wb").
        newline: Newline translation of text mode (see open()); ignored in binary mode.

    Returns:
        The destination path as a string.
    """
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        if "b" in mode:
            with open(tmp_path, mode) as f:
                writer(f)
        else:
            with open(tmp_path, mode, encoding="utf-8", newline=newline) as f:
                writer(f)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return str(path)


def write_json_atomic(path: str | Path, content: Any, indent: int = 4) -> str:
    """Writes a JSON document atomically (see _atomic_write).

    Args:
        path: Destination path.
        content: JSON-serializable content.
        indent: Indentation of the JSON output.

    Returns:
        The destination path as a string.
    """
    return _atomic_write(path, lambda f: json.dump(content, f, indent=indent))


def manual_annotations_to_json(tsv_path: str | Path, out_path: str | Path) -> str:
    """Converts a manual annotation TSV into the per-channel events JSON format.

    Every annotated onset (time_in_sec) becomes one IED event of 0.05 s on each channel of its
    space-separated chans field; rows without channels are skipped. Onsets are rounded to 4
    decimals and sorted per channel.

    Args:
        tsv_path: Interpretation TSV with the columns time_in_sec and chans.
        out_path: Destination JSON path.

    Returns:
        The destination path as a string.
    """
    df = pd.read_csv(tsv_path, sep='\t')
    json_dict = {}
    
    for _, row in df.iterrows():
        onset = float(row['time_in_sec'])
        if pd.isna(row['chans']): continue
            
        chans_str = str(row['chans']).strip()
        if not chans_str: continue
            
        channels = chans_str.split()
        for chan in channels:
            if chan not in json_dict:
                json_dict[chan] = []
                
            json_dict[chan].append({
                "Onset_S": round(onset, 4), 
                "duration_s": 0.05, 
                "is_IED": True,
                "is_HFO": False
            })
            
    for chan in json_dict:
        json_dict[chan] = sorted(json_dict[chan], key=lambda x: x["Onset_S"])
            
    return write_json_atomic(out_path, json_dict)

def events_to_tsv(df_events: pd.DataFrame, out_path: str | Path) -> str:
    """Saves an events table as a BIDS events TSV (onset and duration first).

    Missing values are written as 'n/a'; an empty table gives a TSV holding only the EventFrame
    header.

    Args:
        df_events: Events table following EventFrame.
        out_path: Destination TSV path.

    Returns:
        The destination path as a string.
    """
    if df_events.empty:
        df_events = EventFrame.build()
    return _atomic_write(out_path, lambda f: df_events.to_csv(f, sep='	', index=False, na_rep='n/a'), newline="")

def events_to_json(df_events: pd.DataFrame, out_path: str | Path) -> str:
    """Saves an events table as a per-channel detections JSON.

    Args:
        df_events: Events table following EventFrame.
        out_path: Destination JSON path.

    Returns:
        The destination path as a string. The document maps every channel to its events
        ({Onset_S, duration_s, is_IED, is_HFO}, times rounded to 4 decimals); an empty table gives
        an empty object.
    """
    json_dict = {}
    for channel, group in df_events.groupby("channel"):
        json_dict[str(channel)] = [
            {
                "Onset_S": round(float(row["onset"]), 4), 
                "duration_s": round(float(row["duration"]), 4),
                "is_IED": bool(row["is_IED"]),
                "is_HFO": bool(row["is_HFO"])
            }
            for _, row in group.iterrows()
        ]

    return write_json_atomic(out_path, json_dict)

def scored_events_to_parquet(df_scored: pd.DataFrame, out_path: str | Path) -> str:
    """Saves scored candidate events to Parquet.

    The table (candidate events down to the score floor, each with its 'prob') is normalized to
    ScoredEventFrame and sorted by channel and onset. The column layout is documented in
    docs/OUTPUTS.md.

    Args:
        df_scored: Candidate events with a 'prob' column.
        out_path: Destination Parquet path.

    Returns:
        The destination path as a string.
    """
    df = ScoredEventFrame.build(df_scored.to_dict("records") if len(df_scored) else None)
    df = df.sort_values(["channel", "onset"], kind="stable").reset_index(drop=True)
    return _atomic_write(out_path, lambda f: df.to_parquet(f, index=False), mode="wb")


def load_scored_events(path: str | Path) -> pd.DataFrame:
    """Reads a scored events file as a ScoredEventFrame.

    Args:
        path: Parquet file written by scored_events_to_parquet.

    Returns:
        The candidate events with their scores.
    """
    return ScoredEventFrame.build(pd.read_parquet(path).to_dict("records"))


def read_params(model_dir: str | Path) -> dict:
    """Reads the params.json of a detections folder.

    Args:
        model_dir: Detections folder of a run.

    Returns:
        Its contents, or an empty mapping when absent.
    """
    params_path = Path(model_dir) / "params.json"
    if not params_path.exists():
        return {}
    with open(params_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def empty_events() -> pd.DataFrame:
    """Returns an empty event table with the columns of EVENT_COLUMNS and their dtypes."""
    return pd.DataFrame({
        "rater": pd.Series(dtype="str"), "recording": pd.Series(dtype="str"),
        "subject": pd.Series(dtype="str"), "channel": pd.Series(dtype="str"),
        "onset": pd.Series(dtype="float64"), "duration": pd.Series(dtype="float64"),
        "prob": pd.Series(dtype="float64"), "is_IED": pd.Series(dtype="bool"),
        "is_HFO": pd.Series(dtype="bool"),
    })


def load_events_json(path: str | Path, rater: str, exclude_hfo: bool = True) -> pd.DataFrame:
    """Loads one per-channel events JSON into a long event table.

    The file may be a detections JSON or a manual annotation JSON. Both 'Onset_S' and 'onset'
    onset keys are accepted (events without an onset are skipped); a missing probability is stored
    as NaN.

    Args:
        path: Events JSON ({channel: [event, ...]}).
        rater: Name stored in the 'rater' column.
        exclude_hfo: Whether events flagged as HFO are dropped.

    Returns:
        Event table (EVENT_COLUMNS) sorted by channel and onset.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    recording = recording_key(path.name)
    subject = f"sub-{parse_entities(path.name)['sub']}"
    rows = []
    for channel, events in data.items():
        for ev in events:
            onset = ev.get("Onset_S", ev.get("onset"))
            if onset is None:
                continue
            rows.append({
                "rater": rater, "recording": recording, "subject": subject, "channel": str(channel),
                "onset": float(onset), "duration": float(ev.get("duration_s", ev.get("duration", np.nan))),
                "prob": float(ev["prob"]) if ev.get("prob") is not None else np.nan,
                "is_IED": bool(ev.get("is_IED", True)), "is_HFO": bool(ev.get("is_HFO", False)),
            })

    if not rows:
        return empty_events()
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    if exclude_hfo:
        df = df[~df["is_HFO"]]
    return df.sort_values(["channel", "onset"], kind="stable").reset_index(drop=True)


def load_scores_file(path: str | Path, rater: str, exclude_hfo: bool = True) -> pd.DataFrame:
    """Loads one scored events file into a long event table.

    Args:
        path: '*_scores.parquet' (scored_events_to_parquet).
        rater: Name stored in the 'rater' column.
        exclude_hfo: Whether events flagged as HFO are dropped.

    Returns:
        Event table (EVENT_COLUMNS) sorted by channel and onset; 'prob' holds the detector score of
        every candidate event.
    """
    path = Path(path)
    scored = load_scored_events(path)
    if scored.empty:
        return empty_events()
    df = pd.DataFrame({
        "rater": rater, "recording": recording_key(path.name), "subject": f"sub-{parse_entities(path.name)['sub']}",
        "channel": scored["channel"].astype(str), "onset": scored["onset"].astype(float),
        "duration": scored["duration"].astype(float), "prob": scored["prob"].astype(float),
        "is_IED": scored["is_IED"].astype(bool), "is_HFO": scored["is_HFO"].astype(bool),
    }, columns=EVENT_COLUMNS)
    if exclude_hfo:
        df = df[~df["is_HFO"]]
    return df.sort_values(["channel", "onset"], kind="stable").reset_index(drop=True)


def epoch_scores_to_npz(epochs: EpochScores, out_path: str | Path) -> str:
    """Saves epoch scores to a compressed NPZ archive.

    The archive holds the arrays channels, score (float32), peak_time (float64), epoch_s,
    duration_s and score_name (layout in docs/OUTPUTS.md).

    Args:
        epochs: Epoch scores of one recording.
        out_path: Destination NPZ path.

    Returns:
        The destination path as a string.
    """
    return _atomic_write(
        out_path,
        lambda f: np.savez_compressed(
            f,
            channels=np.asarray(epochs.channels, dtype=str),
            score=epochs.score.astype(np.float32),
            peak_time=epochs.peak_time.astype(np.float64),
            epoch_s=np.float64(epochs.epoch_s),
            duration_s=np.float64(epochs.duration_s),
            score_name=np.asarray(epochs.score_name, dtype=str),
        ),
        mode="wb",
    )


def load_epoch_scores_npz(path: str | Path) -> EpochScores:
    """Reads an archive written by epoch_scores_to_npz.

    Args:
        path: NPZ path.

    Returns:
        The epoch scores of the recording.
    """
    with np.load(path, allow_pickle=False) as archive:
        return EpochScores(
            channels=[str(ch) for ch in archive["channels"]],
            epoch_s=float(archive["epoch_s"]),
            duration_s=float(archive["duration_s"]),
            score=archive["score"],
            peak_time=archive["peak_time"],
            score_name=str(archive["score_name"]),
        )


def create_epochs_sidecar_json(out_path: str | Path, epochs: EpochScores, run_info: dict) -> str:
    """Writes the JSON sidecar of an epochs NPZ.

    The sidecar describes the epoch grid, the meaning of every array, the pooling rule of the
    detector kind ('window' or 'peak'; both when the kind is unknown) and the scoring parameters
    of the run.

    Args:
        out_path: Destination JSON path.
        epochs: Epoch scores described by the sidecar.
        run_info: Scoring parameters of the run (detector, model_name, score_name, score_kind,
            threshold, score_floor, event_merge_s, ...), stored under 'Run'.

    Returns:
        The destination path as a string.
    """
    pooling = {
        "window": (
            "Maximum over the epoch of the piecewise-linear interpolation of window probability "
            "versus window center (window centers inside the epoch plus interpolated values at "
            "both epoch edges). An epoch is scored when it holds a window center or its left edge "
            "lies within the span of the window centers; other epochs are NaN."
        ),
        "peak": (
            "Maximum score of the candidate peaks inside the epoch; 0 for epochs without candidates. "
            "Every epoch of a scored channel is scored."
        ),
    }
    sidecar = {
        "Description": "Detector score pooled on a fixed epoch grid, one value per (channel, epoch).",
        "EpochGrid": {
            "epoch_s": epochs.epoch_s,
            "n_epochs": epochs.n_epochs,
            "duration_s": epochs.duration_s,
            "Definition": "Epoch e covers [e * epoch_s, (e + 1) * epoch_s) seconds from recording start; n_epochs = ceil(duration_s / epoch_s).",
        },
        "Arrays": {
            "channels": {"Description": "Channel names, in the row order of score and peak_time.", "Shape": [len(epochs.channels)]},
            "score": {
                "Description": f"Epoch score ({epochs.score_name}). NaN marks an epoch that was not scored (recording edges, channels too short to score).",
                "Shape": list(epochs.score.shape), "DType": "float32",
            },
            "peak_time": {
                "Description": "Time of the strongest evidence in the epoch: aligned peak of the best window centered in the epoch, or the best candidate peak. NaN when the epoch holds none.",
                "Units": "s", "Shape": list(epochs.peak_time.shape), "DType": "float64",
            },
            "epoch_s": {"Description": "Epoch length.", "Units": "s"},
            "duration_s": {"Description": "Duration of the scored recording.", "Units": "s"},
            "score_name": {"Description": "Name of the score: 'probability' (LGBM, CNN) or 'envelope_ratio' (Envelope)."},
        },
        "Pooling": pooling.get(run_info.get("score_kind", ""), pooling),
        "Run": run_info,
    }
    return write_json_atomic(out_path, sidecar)

def window_probs_to_npz(window_probs: dict[str, pd.DataFrame], out_path: str | Path) -> str:
    """Saves per-channel sliding-window probabilities to a compressed NPZ archive.

    Every channel contributes the arrays '<channel>__center_sec' (float64) and '<channel>__prob'
    (float32).

    Args:
        window_probs: Mapping from channel to a DataFrame with the columns center_sec and prob.
        out_path: Destination NPZ path.

    Returns:
        The destination path as a string.
    """
    arrays = {}
    for channel, df in window_probs.items():
        arrays[f"{channel}__center_sec"] = df["center_sec"].to_numpy(dtype=np.float64)
        arrays[f"{channel}__prob"] = df["prob"].to_numpy(dtype=np.float32)
    return _atomic_write(out_path, lambda f: np.savez_compressed(f, **arrays), mode="wb")

def load_window_probs_npz(path: str | Path) -> dict[str, pd.DataFrame]:
    """Reads an archive written by window_probs_to_npz.

    Args:
        path: NPZ path.

    Returns:
        Mapping from channel (sorted) to a DataFrame with the columns center_sec and prob
        (float64).
    """
    archive = np.load(path)
    channels = sorted({key.rsplit("__", 1)[0] for key in archive.files})
    return {
        ch: pd.DataFrame({"center_sec": archive[f"{ch}__center_sec"], "prob": archive[f"{ch}__prob"].astype(np.float64)})
        for ch in channels
    }

def create_events_sidecar_json(out_path: str | Path, onset_desc: str = "Onset time of the detected event.", duration_desc: str = "Duration of the detected event.") -> str:
    """Writes the BIDS sidecar JSON describing every column of the events TSV.

    Args:
        out_path: Destination JSON path.
        onset_desc: Description of the onset column.
        duration_desc: Description of the duration column.

    Returns:
        The destination path as a string.
    """
    sidecar_dict = {
        "onset": {"Description": onset_desc, "Units": "s"},
        "duration": {"Description": duration_desc, "Units": "s"},
        "channel": {"Description": "Name of the channel where the event was detected."},
        "is_IED": {"Description": "Boolean flag indicating an Interictal Epileptiform Discharge."},
        "is_HFO": {"Description": "Boolean flag indicating a High-Frequency Oscillation."}
    }

    return write_json_atomic(out_path, sidecar_dict)


def scores_files(model_dir: str | Path) -> list[Path]:
    """Lists the scored events files of a model folder.

    Args:
        model_dir: Detections folder of a model.

    Returns:
        The sorted '*_scores.parquet' files.
    """
    return sorted(Path(model_dir).glob("*_scores.parquet"))
