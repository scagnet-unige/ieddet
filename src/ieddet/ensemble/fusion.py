"""Score-level fusion of the candidate events of several detectors on the detection-rate scale.

Each member score is mapped through the rate transform of its subject (ieddet.ensemble.transform)
and clipped at the subject's common floor z0, the largest floor_z of the members' transforms; a
member without a candidate in a cluster contributes z0.

Fused candidates (fuse_candidates): per recording and channel, the candidates of all members are
pooled and grouped by greedy anchoring in decreasing z (ieddet.utils.onsets.onset_clusters): the
highest unclaimed candidate claims every unclaimed candidate within merge_s of its onset. The fused
event keeps the anchor onset and duration, and its score combines the largest z of each member in
the cluster by the fusion rule (FUSIONS): the mean, the minimum (every member must score the event
high: a soft AND) or the median (with three members, the second-highest z: two of three must
agree). Anchors are more than merge_s apart, so with merge_s equal to the NMS distance of the
members the anchoring also acts as non-maximum suppression. The fused table is one fixed candidate
set, so thresholding it is nested (no burst merging). Burst merging of a member (Envelope,
event_merge_s) is not applied: its single candidate peaks enter the ensemble.
"""
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
import pandas as pd

from ieddet.ensemble.transform import RateTransform
from ieddet.utils.io import EVENT_COLUMNS
from ieddet.utils.onsets import onset_clusters
from ieddet.utils.postprocess import DEFAULT_NMS_MIN_DISTANCE_S

Fusion = Literal["mean", "min", "median"]
# Reduction over the members (axis 1) of every fusion rule
FUSIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "mean": lambda z: z.mean(axis=1),
    "min": lambda z: z.min(axis=1),
    "median": lambda z: np.median(z, axis=1),
}

_KEY_SEPARATOR: str = "\x1f"


def check_fusion(fusion: str) -> None:
    """Validates the name of a fusion rule.

    Args:
        fusion: Name of the fusion rule.

    Raises:
        ValueError: If the name is not a key of FUSIONS.
    """
    if fusion not in FUSIONS:
        raise ValueError(f"Unknown fusion {fusion!r}; expected one of {sorted(FUSIONS)}.")


def common_floors(transforms: Mapping[str, Mapping[str, RateTransform]]) -> pd.Series:
    """Computes the common floor z0 of every subject: the largest floor_z of the members.

    Args:
        transforms: Mapping from member name to its per-subject transforms.

    Returns:
        Series of z0 indexed by subject (subjects missing a member's transform dropped).
    """
    floors = pd.DataFrame({name: {s: t.floor_z for s, t in per_subject.items()} for name, per_subject in transforms.items()})
    return floors.max(axis=1, skipna=False).dropna()


def calibrated_by_subject(values: pd.Series, subjects: pd.Series, transforms: Mapping[str, RateTransform], z0: pd.Series) -> np.ndarray:
    """Maps scores through the transform of their subject, clipped at the subject's z0.

    Args:
        values: Scores.
        subjects: Subject of every score.
        transforms: Per-subject transforms of the member.
        z0: Common floor of every subject.

    Returns:
        The calibrated scores; NaN for subjects without a transform or floor.
    """
    z = np.full(len(values), np.nan)
    raw = values.to_numpy(dtype=float)
    for subject, rows in subjects.reset_index(drop=True).groupby(subjects.to_numpy()).indices.items():
        if subject in transforms and subject in z0.index:
            z[rows] = transforms[subject].calibrated(raw[rows], z0[subject])
    return z


def fuse_candidates(
    members: Mapping[str, pd.DataFrame],
    transforms: Mapping[str, Mapping[str, RateTransform]],
    name: str,
    merge_s: float = DEFAULT_NMS_MIN_DISTANCE_S,
    fusion: Fusion = "mean"
) -> pd.DataFrame:
    """Fuses the candidate events of the members (see the module docstring).

    Args:
        members: Candidate events of every member (EVENT_COLUMNS, prob = member score), by member
            name, in the order of the fusion.
        transforms: Mapping from member name to its per-subject transforms.
        name: Rater name of the ensemble.
        merge_s: Grouping distance in seconds of the greedy anchoring.
        fusion: Fusion rule of the member scores (a key of FUSIONS).

    Returns:
        EVENT_COLUMNS with the ensemble name as rater and prob = fused calibrated score, plus
        z_<member> (largest calibrated score of each member in the cluster, z0 when absent) and
        n_members (members present). Candidates of subjects without a transform are dropped.

    Raises:
        ValueError: If the fusion rule is unknown.
    """
    check_fusion(fusion)
    z0 = common_floors(transforms)
    names = list(members)
    parts = []
    for member, scored in members.items():
        events = scored[EVENT_COLUMNS].reset_index(drop=True)
        z = calibrated_by_subject(events["prob"], events["subject"], transforms[member], z0)
        parts.append(events.assign(member=member, z=z)[~np.isnan(z)])
    pool = pd.concat(parts, ignore_index=True)
    z_cols = [f"z_{n}" for n in names]
    if pool.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS + z_cols + ["n_members"])

    keys = pd.DataFrame({
        "recording": pool["recording"].astype(str) + _KEY_SEPARATOR + pool["channel"].astype(str),
        "onset": pool["onset"].to_numpy(dtype=float), "prob": pool["z"].to_numpy(dtype=float),
    })
    pool["anchor"] = onset_clusters(keys, merge_s)
    wide = pool.groupby(["anchor", "member"], sort=False)["z"].max().unstack("member").reindex(columns=names)
    fused = pool.loc[wide.index.to_numpy(), EVENT_COLUMNS].copy()
    present = wide.notna()
    floors = z0.reindex(fused["subject"]).to_numpy()
    filled = wide.to_numpy(dtype=float)
    filled = np.where(np.isnan(filled), floors[:, None], filled)
    fused["rater"] = name
    fused["prob"] = FUSIONS[fusion](filled)
    for i, col in enumerate(z_cols):
        fused[col] = filled[:, i]
    fused["n_members"] = present.sum(axis=1).to_numpy()
    return fused.sort_values(["recording", "channel", "onset"], kind="stable").reset_index(drop=True)
