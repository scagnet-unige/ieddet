"""Collapse of channel events into onsets, shared by the onset outputs and the onset views.

An onset is an event of the recording, wherever it was seen. Events of all channels are grouped by
greedy anchoring (onset_clusters): in decreasing score order, the highest unclaimed event becomes
an anchor and claims every unclaimed event, on any channel, whose onset lies within merge_s of the
anchor onset (no chaining through claimed events). The onset event (collapse_predictions) keeps the
anchor onset and score, channel ONSET_CHANNEL, and the number of distinct channels of its members
(n_channels); requiring n_channels >= k keeps only onsets seen on at least k channels.

The rule is shared by the onset files of the classified recordings (write_onset_files, used by
ieddet.pipelines.classify and ieddet.ensemble.package) and by the onset views of the evaluation
(ieddet.evaluation.onsets, which adds the collapsed reference, the onset inventory, the nested onset
scores and the epoch view).
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ieddet.utils.io import EVENT_COLUMNS, _atomic_write, write_json_atomic

ONSET_CHANNEL: str = "ANY"
DEFAULT_ONSET_MERGE_S: float = 0.1
ONSET_COLUMNS: list[str] = EVENT_COLUMNS + ["n_channels", "channels"]
# Columns of the onset events TSV of a classified recording
ONSET_TSV_COLUMNS: list[str] = ["onset", "duration", "prob", "n_channels", "channels"]

_EPS_S: float = 1e-9


def _anchor_recording(onset: np.ndarray, prob: np.ndarray, merge_s: float) -> np.ndarray:
    """Assigns every event of one recording to its anchor under greedy anchoring.

    Args:
        onset: Onsets in seconds.
        prob: Scores (anchors are visited in decreasing score, ties in input order).
        merge_s: Claiming distance in seconds.

    Returns:
        Row position of the anchor of every event.
    """
    n = onset.size
    by_prob = np.argsort(-prob, kind="stable")
    by_onset = np.argsort(onset, kind="stable")
    sorted_onsets = onset[by_onset]
    lo = np.searchsorted(sorted_onsets, onset - merge_s - _EPS_S, side="left")
    hi = np.searchsorted(sorted_onsets, onset + merge_s + _EPS_S, side="right")
    anchor = np.full(n, -1, dtype=np.int64)
    for a in by_prob:
        if anchor[a] >= 0:
            continue
        members = by_onset[lo[a]:hi[a]]
        anchor[members[anchor[members] < 0]] = a
    return anchor


def onset_clusters(events: pd.DataFrame, merge_s: float = DEFAULT_ONSET_MERGE_S) -> np.ndarray:
    """Labels every row of an event table with its onset cluster.

    Clusters are computed per recording (and per rater when the column exists); missing scores
    count as 0.

    Args:
        events: Event table in any order, with the columns recording, onset and prob.
        merge_s: Claiming distance in seconds.

    Returns:
        The positional index of the anchor of every row in events.
    """
    labels = np.full(len(events), -1, dtype=np.int64)
    keys = [c for c in ("rater", "recording") if c in events.columns]
    onset = events["onset"].to_numpy(dtype=float)
    prob = events["prob"].fillna(0.0).to_numpy(dtype=float)
    for _, rows in events.reset_index(drop=True).groupby(keys, sort=False).indices.items():
        rows = np.asarray(rows)
        labels[rows] = rows[_anchor_recording(onset[rows], prob[rows], merge_s)]
    return labels


def collapse_clusters(events: pd.DataFrame, labels: np.ndarray, min_channels: int, score: str, with_channels: bool) -> pd.DataFrame:
    """Builds the onset events of clustered events.

    Args:
        events: Event table.
        labels: Cluster label of every row (onset_clusters).
        min_channels: Minimum number of distinct channels of a kept onset.
        score: 'anchor' (the anchor score, collapse_predictions) or 'kth' (the min_channels-th
            largest channel maximum of the cluster, the nested onset scores of
            ieddet.evaluation.onsets.onset_scores).
        with_channels: Whether the space-separated member channels are built (slow).

    Returns:
        Onset events (ONSET_COLUMNS) on ONSET_CHANNEL, sorted by rater, recording and onset.
    """
    if events.empty:
        return pd.DataFrame(columns=ONSET_COLUMNS)
    events = events.reset_index(drop=True)
    channel_max = (
        pd.DataFrame({"anchor": labels, "channel": events["channel"].astype(str).to_numpy(), "prob": events["prob"].fillna(0.0).to_numpy()})
        .groupby(["anchor", "channel"], sort=False)["prob"].max().reset_index()
        .sort_values(["anchor", "prob"], ascending=[True, False], kind="stable")
    )
    channel_max["rank"] = channel_max.groupby("anchor").cumcount()
    n_channels = channel_max.groupby("anchor").size()
    n_channels = n_channels[n_channels >= min_channels]
    onsets = events.loc[n_channels.index.to_numpy()].copy()
    onsets["n_channels"] = n_channels.to_numpy()
    if with_channels:
        members = channel_max[channel_max["anchor"].isin(n_channels.index)].sort_values(["anchor", "channel"], kind="stable")
        onsets["channels"] = members.groupby("anchor")["channel"].agg(" ".join).reindex(n_channels.index).to_numpy()
    if score == "kth":
        kth = channel_max[channel_max["rank"] == min_channels - 1].set_index("anchor")["prob"]
        onsets["prob"] = kth.reindex(n_channels.index).to_numpy()
    onsets["channel"] = ONSET_CHANNEL
    for col in ONSET_COLUMNS:
        if col not in onsets.columns:
            onsets[col] = np.nan
    sort_keys = [c for c in ("rater", "recording") if c in onsets.columns] + ["onset"]
    return onsets.sort_values(sort_keys, kind="stable").reset_index(drop=True)


def collapse_predictions(
    events: pd.DataFrame,
    merge_s: float = DEFAULT_ONSET_MERGE_S,
    min_channels: int = 1,
    with_channels: bool = True
) -> pd.DataFrame:
    """Collapses a predicted event table into onset events (see the module docstring).

    Args:
        events: Predicted events of any number of recordings (and raters).
        merge_s: Claiming distance in seconds.
        min_channels: Minimum number of distinct channels of a kept onset.
        with_channels: Whether the member channels are listed.

    Returns:
        Onset events with the anchor onset and score, channel ONSET_CHANNEL, n_channels and, with
        with_channels, the space-separated member channels (NaN otherwise), restricted to onsets
        seen on at least min_channels channels.
    """
    return collapse_clusters(events, onset_clusters(events, merge_s), min_channels, score="anchor", with_channels=with_channels)


def write_onset_files(
    events: pd.DataFrame,
    tsv_path: str | Path,
    sidecar_path: str | Path,
    point_name: str,
    point: dict[str, Any],
    threshold: float,
    score_name: str
) -> Path:
    """Writes the onset events of one classified recording and their sidecar.

    The events at the threshold of an onset operating point are collapsed across channels within
    point['merge_s'] and kept when seen on at least point['min_channels'] channels
    (collapse_predictions). The TSV holds the columns of ONSET_TSV_COLUMNS; the sidecar describes
    them and the operating point.

    Args:
        events: Channel events of the recording at the threshold of the operating point.
        tsv_path: Onset events TSV (<prefix>_onsets.tsv).
        sidecar_path: Its sidecar JSON (<prefix>_onsets.json).
        point_name: Name of the operating point.
        point: Onset operating point with at least merge_s and min_channels.
        threshold: Threshold of the channel events.
        score_name: Name of the score of the events.

    Returns:
        The written TSV path.
    """
    onsets = collapse_predictions(events, float(point["merge_s"]), int(point["min_channels"]))
    table = pd.DataFrame({col: onsets[col].to_numpy() if len(onsets) else [] for col in ONSET_TSV_COLUMNS})
    _atomic_write(tsv_path, lambda f: table.to_csv(f, sep="\t", index=False, float_format="%.4f"), newline="")
    write_json_atomic(sidecar_path, {
        "onset": {"Description": "Onset of the event, in seconds from the recording start: onset of its highest-scoring channel event.", "Units": "s"},
        "duration": {"Description": "Duration of the highest-scoring channel event.", "Units": "s"},
        "prob": {"Description": f"Score of the highest-scoring channel event ({score_name})."},
        "n_channels": {"Description": "Number of distinct channels with an event within merge_s of the onset."},
        "channels": {"Description": "Space-separated channels with an event within merge_s of the onset."},
        "OperatingPoint": {"name": point_name, **point},
        "Threshold": float(threshold),
        "MergeS": float(point["merge_s"]),
        "MinChannels": int(point["min_channels"]),
        "Grouping": "greedy anchoring in decreasing score: the highest unclaimed event claims every unclaimed event "
                    "of any channel within merge_s of its onset (ieddet.utils.onsets.collapse_predictions)",
    })
    return Path(tsv_path)
