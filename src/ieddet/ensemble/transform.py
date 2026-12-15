"""The detection-rate scale: label-free calibration of detector scores.

The scores of the detectors are on different scales (envelope ratio, LightGBM and CNN
probabilities with different calibrations), and the scores of two models of the same detector
(one per held-out subject in a leave-one-subject-out run) need not mean the same thing. Each model
is therefore given a rate transform, fitted on the candidate events and channel-minutes of
reference recordings that it was not trained on:

    R(x) = max(#{reference candidates with score >= x}, 1) / (reference channel-minutes)
    z = -log10 R(x)

so a score of z means that the model fires about 10**-z times per channel-minute at that score on
recordings it did not see. The transform is monotone, so the candidate events and the ranking of
every model are unchanged, and it uses no annotation. Counts are floored at one candidate, so z
saturates at log10 T for T reference channel-minutes (ceiling_z), and the noise of z where n
reference candidates lie above the score is about 1 / (ln 10 * sqrt(n)) (z_standard_error).

Each model stores candidates only down to its score floor, so a set of transforms has the common
floor z0 = max over the transforms of z(floor) (common_floor), the lowest value that every model
reaches with its stored candidates. Calibrated scores are clipped there:
RateTransform.calibrated(x, z0) = max(z(x), z0).

The threshold grid of scores on this scale is uniform in steps of RATE_STEP from rate_grid_floor of
the lowest score. This module imports only numpy and pandas.
"""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Score name of the detection-rate scale (z = -log10 detections per channel-minute) and the step of its grid
RATE_SCORE_NAME: str = "neg_log10_rate"
RATE_STEP: float = 0.02


@dataclass(frozen=True)
class RateTransform:
    """Detection-rate transform of one model, fitted on reference candidates.

    Calling the transform maps scores to the normalized score -log10 rate. Build it with fit.

    Attributes:
        scores: Ascending candidate scores of the reference.
        channel_minutes: Channel-minutes of the reference.
        floor: Score floor of the model; lower scores are mapped as the floor.
    """
    scores: np.ndarray
    channel_minutes: float
    floor: float

    @classmethod
    def fit(cls, scores: Sequence[float] | np.ndarray, channel_minutes: float, floor: float) -> "RateTransform":
        """Fits a transform on reference candidate scores.

        Args:
            scores: Candidate scores of the reference (NaN dropped, any order).
            channel_minutes: Channel-minutes of the reference.
            floor: Score floor of the model.

        Returns:
            The transform.

        Raises:
            ValueError: Without positive channel-minutes.
        """
        values = np.asarray(scores, dtype=float)
        if not channel_minutes > 0:
            raise ValueError(f"A rate transform needs positive channel-minutes; got {channel_minutes}.")
        return cls(scores=np.sort(values[~np.isnan(values)]), channel_minutes=float(channel_minutes), floor=float(floor))

    def rate(self, values: np.ndarray) -> np.ndarray:
        """Computes the detection rate at every value.

        Args:
            values: Scores; values below the floor are mapped as the floor.

        Returns:
            Candidates per channel-minute with a score of at least each value (counts floored at one).
        """
        values = np.maximum(np.asarray(values, dtype=float), self.floor)
        at_or_above = self.scores.size - np.searchsorted(self.scores, values, side="left")
        return np.maximum(at_or_above, 1) / self.channel_minutes

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Maps scores to the normalized score -log10 rate.

        Args:
            values: Scores; NaN values stay NaN.

        Returns:
            The normalized scores.
        """
        values = np.asarray(values, dtype=float)
        z = -np.log10(self.rate(np.nan_to_num(values, nan=self.floor)))
        return np.where(np.isnan(values), np.nan, z)

    def calibrated(self, values: np.ndarray, z0: float) -> np.ndarray:
        """Maps scores to the detection-rate scale, clipped at a common floor.

        Args:
            values: Scores; NaN values stay NaN.
            z0: Common floor (common_floor of the transforms scored together).

        Returns:
            max(z(values), z0), NaN where values are NaN.
        """
        return np.maximum(self(np.asarray(values, dtype=float)), z0)

    @property
    def floor_z(self) -> float:
        """Normalized score of the floor (the lowest value of the transform)."""
        return float(self(np.array([self.floor]))[0])


def channel_minutes_by_subject(inventory: pd.DataFrame) -> pd.Series:
    """Returns the channel-minutes of every subject of a recording inventory.

    Args:
        inventory: Recording inventory (columns subject, duration_s, n_channels).

    Returns:
        Series indexed by subject.
    """
    minutes = inventory["duration_s"].astype(float) * inventory["n_channels"].astype(float) / 60.0
    return minutes.groupby(inventory["subject"]).sum()


def fit_reference_transform(candidates: pd.DataFrame, inventory: pd.DataFrame, subjects: Sequence[str], floor: float) -> RateTransform:
    """Fits the rate transform of one model on the candidates of its reference subjects.

    Args:
        candidates: Candidate events of the model (at least the columns subject and prob),
            restricted to inventoried recordings and channels.
        inventory: Recording inventory; the channel-minutes of the reference are those of the
            inventoried recordings of the subjects.
        subjects: Reference subjects ("sub-XX").
        floor: Score floor of the candidates.

    Returns:
        The transform.

    Raises:
        ValueError: If no subject is given or the subjects have no inventoried recording.
    """
    if not subjects:
        raise ValueError("A reference transform needs at least one reference subject.")
    minutes = channel_minutes_by_subject(inventory)
    missing = sorted(set(subjects) - set(minutes.index))
    if missing:
        raise ValueError(f"Reference subjects without inventoried recordings: {missing}")
    scores = candidates.loc[candidates["subject"].isin(subjects), "prob"].to_numpy(dtype=float)
    return RateTransform.fit(scores, float(minutes[list(subjects)].sum()), floor)


def common_floor(transforms: Mapping[Any, RateTransform] | Iterable[RateTransform]) -> float:
    """Returns the common floor z0 of a set of transforms: the largest normalized score of a floor.

    Args:
        transforms: Transforms of the models scored together, or a mapping to them.

    Returns:
        max over the transforms of floor_z.

    Raises:
        ValueError: Without transforms.
    """
    values = transforms.values() if isinstance(transforms, Mapping) else transforms
    floors = [t.floor_z for t in values]
    if not floors:
        raise ValueError("The common floor needs at least one transform.")
    return float(max(floors))


def ceiling_z(transform: RateTransform) -> float:
    """Returns the highest normalized score of a transform, reached above its top reference score.

    Args:
        transform: Rate transform.

    Returns:
        log10 of the reference channel-minutes (one candidate per reference).
    """
    return float(np.log10(transform.channel_minutes))


def z_standard_error(transform: RateTransform, values: np.ndarray) -> np.ndarray:
    """Approximates the standard error of the normalized score at given scores.

    The reference count at or above a score is treated as a Poisson count n, so the standard error
    of log10 n is about 1 / (ln 10 * sqrt(n)).

    Args:
        transform: Rate transform.
        values: Scores.

    Returns:
        The standard errors (counts floored at one, as in the transform).
    """
    counts = transform.rate(np.asarray(values, dtype=float)) * transform.channel_minutes
    return 1.0 / (np.log(10.0) * np.sqrt(np.maximum(counts, 1.0)))


def transform_summary(transform: RateTransform) -> dict[str, float | int]:
    """Summarizes a transform, as stored in params.json of a calibrated run and in ensemble.yaml.

    Args:
        transform: Rate transform.

    Returns:
        channel_minutes, floor, n_scores (reference scores), floor_z and ceiling_z.
    """
    return {
        "channel_minutes": float(transform.channel_minutes), "floor": float(transform.floor),
        "n_scores": int(transform.scores.size), "floor_z": transform.floor_z, "ceiling_z": ceiling_z(transform),
    }


def transform_from_record(scores: np.ndarray, record: Mapping[str, Any], source: str = "") -> RateTransform:
    """Rebuilds a stored transform from its reference scores and its summary (transform_summary).

    The number of reference scores is read from n_scores, or from n_candidates, the key of the
    model.yaml files of the models-v1 packages.

    Args:
        scores: Stored reference scores.
        record: Stored summary, with channel_minutes, floor, n_scores (or n_candidates) and
            optionally floor_z.
        source: Name of the stored file, for the error message.

    Returns:
        The transform.

    Raises:
        ValueError: If the scores do not match the record.
    """
    transform = RateTransform.fit(np.asarray(scores, dtype=float), float(record["channel_minutes"]), float(record["floor"]))
    expected = int(record["n_scores"] if "n_scores" in record else record["n_candidates"])
    if transform.scores.size != expected or ("floor_z" in record and not np.isclose(transform.floor_z, float(record["floor_z"]))):
        raise ValueError(f"{source}: the stored transform ({transform.scores.size} scores) does not match its record ({expected} scores).")
    return transform


def score_threshold(transform: RateTransform, z_threshold: float, z0: float) -> float:
    """Returns the smallest score of a model whose calibrated score reaches a threshold in z.

    The reference count of the transform is a step function, so the calibrated score
    max(z(x), z0) is constant from the floor up to the lowest reference score and between
    consecutive reference scores: the smallest score that reaches z_threshold is the floor or the
    next float above a reference score, and a candidate (a score at or above the floor) reaches
    z_threshold exactly when it is at least that value. Thresholding the scores of the model there
    keeps the same candidates as thresholding their calibrated scores at z_threshold, which is how
    the package of a calibrated detector carries its operating points.

    Args:
        transform: Transform of the model.
        z_threshold: Threshold on the detection-rate scale.
        z0: Common floor of the calibrated scores.

    Returns:
        The score threshold; the floor of the transform when every score reaches z_threshold.

    Raises:
        ValueError: If no score reaches z_threshold (above the ceiling of the transform and above z0).
    """
    scores = np.unique(transform.scores[transform.scores >= transform.floor])
    candidates = np.concatenate([[float(transform.floor)], np.nextafter(scores, np.inf)])
    reached = np.flatnonzero(transform.calibrated(candidates, z0) >= z_threshold)
    if reached.size == 0:
        raise ValueError(
            f"No score reaches z = {z_threshold}: it lies above the ceiling {ceiling_z(transform):.4f} of the transform "
            f"({transform.channel_minutes:.1f} reference channel-minutes) and above the common floor {z0:.4f}."
        )
    return float(candidates[reached[0]])


def rate_grid_floor(lowest: float, step: float = RATE_STEP) -> float:
    """Returns the bottom of the detection-rate threshold grid for a lowest score.

    Args:
        lowest: Lowest score of the candidates (or the common floor of a calibrated run).
        step: Grid step in normalized score.

    Returns:
        The largest multiple of step at or below lowest.
    """
    return float(np.floor(lowest / step) * step)


def rate_thresholds(scores: np.ndarray, step: float = RATE_STEP) -> np.ndarray:
    """Builds the threshold grid of scores on the detection-rate scale (RATE_SCORE_NAME).

    The grid is uniform in steps of step from rate_grid_floor of the lowest score up to the highest
    score, rounded to 6 decimals; with fewer than two thresholds it is [floor, floor + step].

    Args:
        scores: Candidate scores (normalized scores -log10 rate).
        step: Grid step in normalized score.

    Returns:
        The ascending thresholds.
    """
    scores = np.asarray(scores, dtype=float)
    lo = rate_grid_floor(float(scores.min()), step) if scores.size else 0.0
    hi = float(scores.max()) if scores.size else lo + step
    thresholds = np.unique(np.round(lo + step * np.arange(int(np.floor((hi - lo) / step)) + 1), 6))
    if thresholds.size < 2:
        thresholds = np.round(np.array([lo, lo + step]), 6)
    return thresholds
