"""Score-level ensembles of scored detector runs, evaluated as ordinary raters.

The members of an ensemble score on different scales, so each member score is first mapped to a
common, label-free scale: its detection rate (ieddet.ensemble.transform). In the evaluation, the
rate transform of every subject is fitted on the candidates and channel-minutes of the other
subjects of the inventory (fit_rate_transforms), so the transform of a subject never uses its own
data; no annotation is used. The candidates are then fused by ieddet.ensemble.fusion.fuse_candidates
(common floor z0 per subject, greedy anchoring, fusion rule).

Fused epoch scores (fuse_epoch_scores): member epoch scores are aligned on recording, channel
and epoch, mapped through the same transforms and combined by the same fusion rule, with z0 for
a member whose epoch is unscored; an epoch is unscored only when every member leaves it unscored.

ensemble_input returns an evaluate.ModelInput whose threshold grid is uniform in z and whose
test subjects are the union of the members' test subjects, so the ensemble is calibrated on the
subjects that every member treats as calibration subjects.
"""
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ieddet.ensemble.fusion import FUSIONS, Fusion, calibrated_by_subject, check_fusion, common_floors, fuse_candidates
from ieddet.ensemble.transform import RATE_SCORE_NAME, RATE_STEP, RateTransform, channel_minutes_by_subject, rate_grid_floor, rate_thresholds
from ieddet.evaluation.epochs import EPOCH_SCORE_COLUMNS
from ieddet.evaluation.evaluate import ModelInput
from ieddet.utils.postprocess import DEFAULT_NMS_MIN_DISTANCE_S

SCORE_NAME: str = RATE_SCORE_NAME
DEFAULT_Z_STEP: float = RATE_STEP


def member_floor(member: ModelInput) -> float:
    """Returns the score floor of an ensemble member.

    Args:
        member: Scored model.

    Returns:
        scoring.score_floor of its params, else its lowest candidate score (0 without candidates).
    """
    floor = member.params.get("scoring", {}).get("score_floor")
    if floor is not None:
        return float(floor)
    probs = member.scored["prob"].dropna()
    return float(probs.min()) if len(probs) else 0.0


def fit_rate_transforms(member: ModelInput, inventory: pd.DataFrame) -> dict[str, RateTransform]:
    """Fits the rate transform of one member for every subject of the inventory.

    Each transform is fitted on the candidates and channel-minutes of the other subjects.

    Args:
        member: Scored model.
        inventory: Recording inventory.

    Returns:
        Mapping from subject to its rate transform.

    Raises:
        ValueError: If the inventory has fewer than two subjects.
    """
    minutes = channel_minutes_by_subject(inventory)
    if len(minutes) < 2:
        raise ValueError("Fitting the rate transforms on the other subjects needs at least two subjects.")
    floor = member_floor(member)
    scored = member.scored[member.scored["subject"].isin(minutes.index)]
    by_subject = {s: np.sort(g["prob"].dropna().to_numpy(dtype=float)) for s, g in scored.groupby("subject")}
    transforms = {}
    for subject in minutes.index:
        others = [by_subject[s] for s in minutes.index if s != subject and s in by_subject]
        scores = np.sort(np.concatenate(others)) if others else np.array([], dtype=float)
        transforms[subject] = RateTransform.fit(scores, float(minutes.drop(subject).sum()), floor)
    return transforms


def fuse_epoch_scores(
    members: Sequence[ModelInput],
    transforms: Mapping[str, Mapping[str, RateTransform]],
    name: str,
    fusion: Fusion = "mean"
) -> pd.DataFrame:
    """Fuses the epoch scores of the members (see the module docstring).

    Per recording, channel and epoch, the score is the fused normalized score with z0 for unscored
    member epochs, NaN when every member is unscored, with the peak time of the member with the
    highest normalized score.

    Args:
        members: Scored models of the ensemble, with epoch scores.
        transforms: Mapping from member name to its per-subject transforms.
        name: Rater name of the ensemble.
        fusion: Fusion rule of the member scores (a key of FUSIONS).

    Returns:
        Table with the columns of EPOCH_SCORE_COLUMNS; attrs["epoch_s"] holds the common epoch
        length.

    Raises:
        ValueError: If a member has no epoch scores, the members' epoch lengths differ, or the
            fusion rule is unknown.
    """
    check_fusion(fusion)
    if any(m.epoch_scores is None for m in members):
        raise ValueError("Every member needs epoch scores to fuse them.")
    epoch_lengths = {m.epoch_scores.attrs.get("epoch_s") for m in members}
    if len(epoch_lengths) != 1:
        raise ValueError(f"The members' epoch lengths differ: {sorted(map(str, epoch_lengths))}.")
    z0 = common_floors(transforms)
    names = [m.name for m in members]
    keys = ["recording", "subject", "channel", "epoch"]
    parts = []
    for member in members:
        scores = member.epoch_scores[member.epoch_scores["subject"].isin(z0.index)].reset_index(drop=True)
        z = calibrated_by_subject(scores["score"], scores["subject"], transforms[member.name], z0)
        parts.append(scores[keys + ["peak_time"]].assign(member=member.name, z=z))
    wide = pd.concat(parts, ignore_index=True).set_index(keys + ["member"]).unstack("member")
    z = wide["z"].reindex(columns=names).to_numpy(dtype=float)
    peak = wide["peak_time"].reindex(columns=names).to_numpy(dtype=float)
    scored = ~np.isnan(z).all(axis=1)
    floors = z0.reindex(wide.index.get_level_values("subject")).to_numpy()
    filled = np.where(np.isnan(z), floors[:, None], z)
    best = np.argmax(np.where(np.isnan(z), -np.inf, z), axis=1)

    out = wide.index.to_frame(index=False)
    out.insert(0, "rater", name)
    out["score"] = np.where(scored, FUSIONS[fusion](filled), np.nan)
    out["peak_time"] = np.where(scored, peak[np.arange(len(out)), best], np.nan)
    out = out[EPOCH_SCORE_COLUMNS].sort_values(["recording", "channel", "epoch"], kind="stable").reset_index(drop=True)
    out.attrs["epoch_s"] = epoch_lengths.pop()
    return out


def ensemble_input(
    name: str,
    members: Sequence[ModelInput],
    inventory: pd.DataFrame,
    merge_s: float = DEFAULT_NMS_MIN_DISTANCE_S,
    step: float = DEFAULT_Z_STEP,
    fusion: Fusion = "mean"
) -> ModelInput:
    """Builds the score-level ensemble of the members as a ModelInput.

    The input holds the fused candidates, the fused epoch scores (when every member has them), a
    threshold grid of the given step in normalized score from the lowest to the highest fused
    score, and the union of the members' test subjects, ready for evaluate.evaluate_models.

    Args:
        name: Rater name of the ensemble.
        members: Scored models of the ensemble.
        inventory: Recording inventory used to fit the rate transforms.
        merge_s: Grouping distance in seconds of the fused candidates.
        step: Threshold step in normalized score.
        fusion: Fusion rule of the member scores (a key of FUSIONS).

    Returns:
        The ensemble model input (no burst merging).

    Raises:
        ValueError: With no member, duplicate member names or an unknown fusion rule.
    """
    names = [m.name for m in members]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"An ensemble needs distinct members; got {names}.")
    check_fusion(fusion)
    transforms = {m.name: fit_rate_transforms(m, inventory) for m in members}
    scored = fuse_candidates({m.name: m.scored for m in members}, transforms, name, merge_s, fusion)
    epochs = fuse_epoch_scores(members, transforms, name, fusion) if all(m.epoch_scores is not None for m in members) else None
    probs = scored["prob"].to_numpy(dtype=float)
    lo = rate_grid_floor(float(probs.min()), step) if probs.size else 0.0
    thresholds = rate_thresholds(probs, step)
    test_subjects = sorted(set().union(*(m.test_subjects for m in members)))
    params = {
        "detector": "Ensemble", "members": names, "fusion": f"{fusion}_{SCORE_NAME}", "merge_s": merge_s, "z_step": step,
        "scoring": {"score_name": SCORE_NAME, "score_floor": lo, "event_merge_s": None},
        "test_subjects": test_subjects,
    }
    return ModelInput(name=name, scored=scored, thresholds=thresholds, merge_s=None, test_subjects=test_subjects,
                      epoch_scores=epochs, params=params)
