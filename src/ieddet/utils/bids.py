"""BIDS naming and metadata of recordings: discovery, entities, sidecars and inventories.

Every BIDS access of the package goes through this module: the detectors (output paths and
discovery of BaseIEDDetector), the pipelines, the ensemble and the evaluation. It imports no other subpackage of ieddet, so the utilities
never depend on the layers above them (tests/unit/test_import_isolation.py).

    find_recordings       recordings of a dataset: sub-*/**/*{_ieeg,_eeg}.{edf,fif}, derivatives
                          excluded
    strip_data_suffix     output prefix of a recording (its stem without _ieeg or _eeg)
    parse_entities        key-value entities of a file name
    recording_key         identifier of a recording from its sub, ses, task and run entities, shared
                          by every file of the recording whatever its desc or acq
    read_sidecar          JSON sidecar of a recording
    read_channels         channel names of its *_channels.tsv
    recording_inventory   duration, sampling rate and channels of every recording of a dataset
"""
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Recording formats discovered by find_recordings (BaseIEDDetector.SUPPORTED_EXTENSIONS)
RECORDING_EXTENSIONS: tuple[str, ...] = (".edf", ".fif")
# Datatype folders mirrored by the output paths of a recording
BIDS_DATATYPES: tuple[str, ...] = ("ieeg", "eeg", "meg")
# BIDS suffixes of the recordings discovered by find_recordings (iEEG and scalp EEG)
RECORDING_SUFFIXES: tuple[str, ...] = ("_ieeg", "_eeg")
# Entities identifying a recording; desc and acq are ignored so that, for example,
# sub-01_task-sleep_events.json and sub-01_task-sleep_desc-bipolar_detections.json align
RECORDING_ENTITIES: tuple[str, ...] = ("sub", "ses", "task", "run")


def strip_data_suffix(stem: str) -> str:
    """Removes the trailing data suffix (RECORDING_SUFFIXES) from a file stem.

    Every BIDS entity of the stem is kept, so the result is the output prefix of the recording.

    Args:
        stem: File stem, e.g. 'sub-01_task-sleep_ieeg'.

    Returns:
        The stem without '_ieeg' or '_eeg' (e.g. 'sub-01_task-sleep'); other stems are
        returned unchanged.
    """
    for suffix in RECORDING_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def find_recordings(
    bids_root: str | Path,
    subjects: list[str] | None = None,
    extensions: tuple[str, ...] = RECORDING_EXTENSIONS
) -> list[Path]:
    """Discovers the iEEG and EEG recordings of a BIDS dataset.

    A recording is a file with one of extensions whose stem ends in a suffix of RECORDING_SUFFIXES,
    anywhere under a sub-* folder; the derivatives folder is excluded.

    Args:
        bids_root: Root directory of the BIDS dataset.
        subjects: Optional subject filter, accepting either "01" or "sub-01" notation.
        extensions: File extensions of the recordings (lower case, with the dot).

    Returns:
        Sorted list of recording paths.
    """
    bids_root = Path(bids_root)
    wanted = {s if s.startswith("sub-") else f"sub-{s}" for s in subjects} if subjects else None
    recordings = []
    for subj_dir in sorted(bids_root.glob("sub-*")):
        if not subj_dir.is_dir() or (wanted is not None and subj_dir.name not in wanted):
            continue
        recordings.extend(
            p for p in subj_dir.rglob("*")
            if p.suffix.lower() in extensions and p.stem.endswith(RECORDING_SUFFIXES)
        )
    return sorted(recordings)


def parse_entities(name: str) -> dict[str, str]:
    """Parses the BIDS key-value entities of a file name.

    Args:
        name: File name or path; the extension and the suffix are ignored.

    Returns:
        Mapping from entity key to value (e.g. {'sub': '01', 'task': 'sleep'}).
    """
    stem = Path(name).name.split(".")[0]
    return dict(token.split("-", 1) for token in stem.split("_") if "-" in token)


def recording_key(name: str) -> str:
    """Builds the recording identifier from the sub, ses, task and run entities of a file name.

    desc and acq are ignored, so the outputs of one recording align whatever their description.

    Args:
        name: File name or path.

    Returns:
        The key, e.g. 'sub-01_task-sleep'.

    Raises:
        ValueError: If the name carries no 'sub-' entity.
    """
    entities = parse_entities(name)
    if "sub" not in entities:
        raise ValueError(f"Cannot resolve the BIDS subject of {name}: missing 'sub-' entity.")
    return "_".join(f"{key}-{entities[key]}" for key in RECORDING_ENTITIES if key in entities)


def read_sidecar(recording_path: str | Path) -> dict:
    """Reads the JSON sidecar of a recording.

    Args:
        recording_path: Recording file; its sidecar has the same stem with the extension '.json'.

    Returns:
        The sidecar contents, or an empty mapping when absent.
    """
    sidecar = Path(recording_path).with_suffix(".json")
    if not sidecar.exists():
        return {}
    with open(sidecar, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_channels(recording_path: str | Path) -> list[str] | None:
    """Reads the channel names of a recording from its BIDS *_channels.tsv.

    Args:
        recording_path: Recording file.

    Returns:
        The 'name' column of the channels table, or None when the table is absent.
    """
    recording_path = Path(recording_path)
    stem = recording_path.stem
    prefix = next((stem[: -len(s)] for s in RECORDING_SUFFIXES if stem.endswith(s)), stem)
    channels_tsv = recording_path.with_name(f"{prefix}_channels.tsv")
    if not channels_tsv.exists():
        return None
    return pd.read_csv(channels_tsv, sep="\t")["name"].astype(str).tolist()


def recording_inventory(bids_root: str | Path, subjects: list[str] | None = None) -> pd.DataFrame:
    """Builds the inventory of the recordings of a BIDS dataset.

    Duration (RecordingDuration) and sampling frequency come from the sidecar, the channels from
    *_channels.tsv; missing metadata is read from the file header. The inventory is the channel
    universe of every metric of the evaluation.

    Args:
        bids_root: Root of the BIDS dataset.
        subjects: Optional subject filter ("01" or "sub-01").

    Returns:
        One row per recording with the columns recording, subject, session, path, duration_s,
        sfreq, n_channels and channels.
    """
    rows = []
    for path in find_recordings(bids_root, subjects):
        sidecar = read_sidecar(path)
        channels = read_channels(path)
        duration = sidecar.get("RecordingDuration")
        sfreq = sidecar.get("SamplingFrequency")
        if duration is None or sfreq is None or channels is None:
            raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
            sfreq = sfreq if sfreq is not None else raw.info["sfreq"]
            duration = duration if duration is not None else raw.n_times / raw.info["sfreq"]
            channels = channels if channels is not None else list(raw.ch_names)
        entities = parse_entities(path.name)
        rows.append({
            "recording": recording_key(path.name),
            "subject": f"sub-{entities['sub']}",
            "session": entities.get("ses", ""),
            "path": path,
            "duration_s": float(duration),
            "sfreq": float(sfreq),
            "n_channels": len(channels),
            "channels": channels,
        })
    return pd.DataFrame(rows)


def validate_raters(events: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """Lists the events whose recording or channel is absent from the recording inventory.

    Args:
        events: Event table with 'recording' and 'channel' columns (any number of raters).
        inventory: Recording inventory of recording_inventory.

    Returns:
        The offending rows of events with an added 'issue' column: 'unknown_recording' when the
        recording is not inventoried, 'unknown_channel' when the recording is inventoried but the
        channel is not one of its channels. Empty when every event is valid.
    """
    known_recordings = set(inventory["recording"])
    known_channels = set(channel_universe(inventory)[["recording", "channel"]].itertuples(index=False, name=None))
    pairs = list(zip(events["recording"], events["channel"].astype(str)))
    unknown_recording = np.array([rec not in known_recordings for rec, _ in pairs], dtype=bool)
    unknown_channel = np.array([pair not in known_channels for pair in pairs], dtype=bool) & ~unknown_recording
    issues = events[unknown_recording | unknown_channel].copy()
    issues["issue"] = np.where(unknown_recording[unknown_recording | unknown_channel], "unknown_recording", "unknown_channel")
    return issues


def channel_universe(inventory: pd.DataFrame) -> pd.DataFrame:
    """Expands an inventory into one row per (recording, channel).

    Args:
        inventory: Recording inventory.

    Returns:
        Table with the columns recording, subject, channel and duration_s.
    """
    cols = ["recording", "subject", "channel", "duration_s"]
    if inventory.empty:
        return pd.DataFrame(columns=cols)
    out = inventory[["recording", "subject", "channels", "duration_s"]].explode("channels")
    return out.rename(columns={"channels": "channel"})[cols].reset_index(drop=True)
