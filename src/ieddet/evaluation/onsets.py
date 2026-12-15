"""Onset view of the evaluation, in which the detection channel is ignored.

An onset is an event of the recording, wherever it was seen. Predicted events of all channels
are grouped by the greedy anchoring of ieddet.utils.onsets (onset_clusters, collapse_predictions),
the rule of the onset files of the classified recordings: the onset event keeps the anchor onset and score, channel ONSET_CHANNEL, and the number of distinct
channels of its members (n_channels); requiring n_channels >= k keeps only onsets seen on at least
k channels. The reference is collapsed to its distinct onset times (collapse_reference), and
onset_inventory gives every recording the single pseudo-channel ONSET_CHANNEL, so the count
tables, metrics and nested selection of ieddet.evaluation.metrics apply unchanged and fp_per_min
equals fp_per_rec_min.

Nesting: members of an anchor never score above it, so the clustering of the events kept at a
threshold t is the clustering at the score floor restricted to the kept events. An onset is
kept at t with k channels exactly when the k-th largest channel maximum of its floor cluster
reaches t. onset_scores therefore computes the onset events once at the floor, with that k-th
score, and plain thresholding reproduces collapse_predictions at every threshold. This holds
for runs whose events are the kept candidates (LGBM, CNN); runs that merge candidates into
bursts (Envelope, event_merge_s) collapse the bursts at every threshold instead
(metrics.threshold_counts with event_transform).

The epoch view (collapse_epoch_scores) scores every epoch of a recording by the k-th largest
channel score of that epoch.
"""
import pandas as pd

from ieddet.utils.bids import channel_universe
from ieddet.utils.onsets import (
    DEFAULT_ONSET_MERGE_S, ONSET_CHANNEL, ONSET_COLUMNS, collapse_clusters, onset_clusters,
)


def onset_scores(events: pd.DataFrame, merge_s: float = DEFAULT_ONSET_MERGE_S, min_channels: int = 1) -> pd.DataFrame:
    """Builds the onset events of the candidate events of a run at its score floor.

    Each onset is scored by the min_channels-th largest channel maximum of its cluster, so
    thresholding them at t gives the onsets of collapse_predictions applied to the candidates kept
    at t (runs without burst merging).

    Args:
        events: Candidate events at the score floor.
        merge_s: Claiming distance in seconds.
        min_channels: Minimum number of distinct channels of a kept onset.

    Returns:
        Onset events; onsets with fewer than min_channels channels are dropped.
    """
    return collapse_clusters(events, onset_clusters(events, merge_s), min_channels, score="kth", with_channels=False)


def collapse_reference(ref_df: pd.DataFrame) -> pd.DataFrame:
    """Collapses a reference table to its distinct onsets.

    Onsets are rounded to 4 decimals within a recording (and rater).

    Args:
        ref_df: Reference events (e.g. the annotations, one row per annotated channel).

    Returns:
        One row per distinct onset with channel ONSET_CHANNEL, n_channels = number of channels
        annotated at that onset, and the sorted member channels.
    """
    if ref_df.empty:
        return pd.DataFrame(columns=ONSET_COLUMNS)
    ref = ref_df.assign(_key=ref_df["onset"].round(4))
    keys = [c for c in ("rater", "recording") if c in ref.columns] + ["_key"]
    grouped = ref.groupby(keys, sort=True)
    onsets = grouped.first().reset_index()
    onsets["n_channels"] = grouped["channel"].nunique().to_numpy()
    onsets["channels"] = grouped["channel"].agg(lambda c: " ".join(sorted(set(map(str, c))))).to_numpy()
    onsets["channel"] = ONSET_CHANNEL
    return onsets.drop(columns="_key").reset_index(drop=True)



def onset_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of a recording inventory where every recording has the single channel ONSET_CHANNEL.

    Args:
        inventory: Recording inventory.

    Returns:
        The onset-view inventory (n_channels 1).
    """
    out = inventory.copy()
    out["channels"] = [[ONSET_CHANNEL] for _ in range(len(out))]
    out["n_channels"] = 1
    return out


def collapse_epoch_scores(epoch_scores: pd.DataFrame, min_channels: int = 1, inventory: pd.DataFrame | None = None) -> pd.DataFrame:
    """Computes the onset-view epoch scores.

    Per recording and epoch, the score is the min_channels-th largest channel score, with the peak
    time of that channel, on channel ONSET_CHANNEL. Epochs with fewer scored channels are absent
    (unscored). The epoch length attribute is kept.

    Args:
        epoch_scores: Long epoch table (load_model_epochs).
        min_channels: Rank of the channel score kept.
        inventory: Optional inventory; channels it does not list are ignored first.

    Returns:
        The onset-view epoch table, with the columns of epoch_scores.
    """
    scores = epoch_scores
    if inventory is not None:
        known = set(channel_universe(inventory)[["recording", "channel"]].itertuples(index=False, name=None))
        scores = scores[[pair in known for pair in zip(scores["recording"], scores["channel"])]]
    scores = scores.dropna(subset=["score"])
    keys = [c for c in ("rater", "recording", "subject") if c in scores.columns] + ["epoch"]
    ranked = scores.sort_values(keys + ["score"], ascending=[True] * len(keys) + [False], kind="stable")
    ranked = ranked[ranked.groupby(keys, sort=False).cumcount() == min_channels - 1]
    out = ranked.assign(channel=ONSET_CHANNEL)[epoch_scores.columns].reset_index(drop=True)
    out.attrs = dict(epoch_scores.attrs)
    return out
