"""Subject folds shared by the trainers.

Two schemes:

- 'kfold' (make_folds): subject-wise K folds over the subjects outside the test subjects; the
  validation fold of a model drives its early stopping and gives its out-of-fold scores.
- 'loso' (make_loso_folds): one fold per subject. Fold k (1-based, subjects in sorted order) holds
  out the k-th subject; n_inner of the remaining subjects, one per stratum of their annotation
  counts (inner_validation_split, seed inner_seed + k), are the inner subjects of the fold: the
  validation subjects of the CNN and the calibration subjects of both detectors. The deployment
  split draws n_inner subjects of all subjects with seed inner_seed.

A fold file holds the folds of the 'loso' scheme and the deployment split in the format read by
ieddet.pipelines.loso_run.read_inner_folds:

    {"source": "...", "folds": [{"train": [...], "val": [...], "test": ["sub-XX"]}, ...],
     "final": {"train": [...], "val": [...]}}

The CNN trainer draws its folds from the positive windows of its window set (one per annotated
channel event); LightGBM reads them from a fold file. configs/folds_loso_inner4.json is the fold
file of the CNN run behind pretrained/ (ieddet.training.cnn.export.cnn_fold_file), so the two
detectors were trained and calibrated on the same subjects. Without a CNN run, bids_fold_file
draws the folds from the annotated channel events of the BIDS dataset.
"""
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ieddet.utils.io import write_json_atomic


def make_folds(subjects: list[str], test_subjects: tuple[str, ...], n_folds: int, seed: int) -> list[dict[str, list[str]]]:
    """Splits the non-test subjects into subject-wise K folds.

    Args:
        subjects: Subjects of the windows (duplicates allowed).
        test_subjects: Subjects held out from cross-validation.
        n_folds: Number of folds.
        seed: Seed of the shuffled KFold split.

    Returns:
        One {'train': subjects, 'val': subjects} mapping per fold.

    Raises:
        ValueError: If there are fewer training subjects than folds.
    """
    from sklearn.model_selection import KFold

    available = sorted(s for s in set(subjects) if s not in test_subjects)
    if len(available) < n_folds:
        raise ValueError(f"Cannot build {n_folds} folds from {len(available)} training subjects.")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [
        {"train": [available[i] for i in tr], "val": [available[i] for i in va]}
        for tr, va in kf.split(available)
    ]


def inner_validation_split(
    candidates: list[str],
    counts: Mapping[str, int],
    n_inner: int,
    seed: int
) -> dict[str, list[str]]:
    """Draws the inner subjects of a fold, one per stratum of annotation counts.

    The candidates are sorted by their count (subjects absent from counts count zero; ties broken by
    subject name) and cut into n_inner contiguous strata whose sizes differ by at most one
    (numpy.array_split); one subject is drawn uniformly from each stratum.

    Args:
        candidates: Subjects available for training and validation.
        counts: Annotation count of every subject.
        n_inner: Number of inner subjects.
        seed: Seed of the draw.

    Returns:
        {'train': sorted training subjects, 'val': sorted inner subjects}.

    Raises:
        ValueError: If n_inner is below 1 or leaves no training subject.
    """
    available = sorted(set(candidates))
    if n_inner < 1 or n_inner >= len(available):
        raise ValueError(f"Cannot draw {n_inner} inner validation subjects from {len(available)} subjects and keep one for training.")
    ordered = sorted(available, key=lambda s: (counts.get(s, 0), s))
    rng = np.random.default_rng(seed)
    val = sorted(str(stratum[rng.integers(len(stratum))]) for stratum in np.array_split(np.asarray(ordered), n_inner))
    return {"train": [s for s in available if s not in val], "val": val}


def make_loso_folds(subjects: list[str], counts: Mapping[str, int], n_inner: int, inner_seed: int) -> list[dict[str, list[str]]]:
    """Builds one fold per subject with an inner split of the remaining subjects.

    Fold k (1-based, subjects in sorted order) holds out the k-th subject; its inner subjects are
    drawn from the others by inner_validation_split with seed inner_seed + k.

    Args:
        subjects: Subjects of the recordings (duplicates allowed).
        counts: Annotation count of every subject.
        n_inner: Inner subjects per fold.
        inner_seed: Base seed of the inner draws.

    Returns:
        One {'train', 'val', 'test'} mapping per fold, 'test' holding the held-out subject.

    Raises:
        ValueError: If a fold cannot keep a training subject (see inner_validation_split).
    """
    ordered = sorted(set(subjects))
    folds = []
    for k, held_out in enumerate(ordered, start=1):
        split = inner_validation_split([s for s in ordered if s != held_out], counts, n_inner, inner_seed + k)
        folds.append({**split, "test": [held_out]})
    return folds


def loso_fold_file(subjects: list[str], counts: Mapping[str, int], n_inner: int, inner_seed: int, source: str) -> dict[str, Any]:
    """Builds the contents of a fold file: the 'loso' folds and the deployment split.

    Args:
        subjects: Subjects of the recordings.
        counts: Annotation count of every subject.
        n_inner: Inner subjects per fold and of the deployment split.
        inner_seed: Base seed of the inner draws.
        source: Description of the counts, stored in the file.

    Returns:
        {'source', 'folds': make_loso_folds(...), 'final': inner_validation_split of all subjects
        with seed inner_seed}.
    """
    return {
        "source": source,
        "folds": make_loso_folds(subjects, counts, n_inner, inner_seed),
        "final": inner_validation_split(sorted(set(subjects)), counts, n_inner, inner_seed),
    }


def annotation_counts(bids_root: str | Path) -> dict[str, int]:
    """Counts the annotated channel events of every subject of an annotated BIDS dataset.

    The annotations are the derivatives/<subject>_*interpretation.tsv files (columns time_in_sec and
    chans); every channel of a row is one event, as in the ground truth of the evaluation
    (ieddet.utils.io.manual_annotations_to_json).

    Args:
        bids_root: Annotated BIDS dataset.

    Returns:
        Mapping from subject to its number of annotated channel events (subjects without an
        annotation file absent).
    """
    counts: dict[str, int] = {}
    for path in sorted((Path(bids_root) / "derivatives").glob("sub-*_*interpretation.tsv")):
        table = pd.read_csv(path, sep="\t")
        channels = table["chans"].dropna().astype(str).str.split()
        subject = path.name.split("_", 1)[0]
        counts[subject] = counts.get(subject, 0) + int(channels.map(len).sum())
    return counts


def bids_fold_file(bids_root: str | Path, n_inner: int, inner_seed: int = 0) -> dict[str, Any]:
    """Builds a fold file from the annotated channel events of a BIDS dataset.

    Args:
        bids_root: Annotated BIDS dataset.
        n_inner: Inner subjects per fold and of the deployment split.
        inner_seed: Base seed of the inner draws.

    Returns:
        The contents of the fold file (loso_fold_file) over every subject with a recording.
    """
    from ieddet.pipelines.loso_run import list_subjects

    subjects = list_subjects(bids_root)
    return loso_fold_file(subjects, annotation_counts(bids_root), n_inner, inner_seed,
                          source=f"annotated channel events of {Path(bids_root).as_posix()}, {n_inner} inner subjects, seed {inner_seed}")


def write_fold_file(content: dict[str, Any], path: str | Path) -> Path:
    """Writes a fold file after validating it (ieddet.pipelines.loso_run.inner_folds_from_dict).

    Args:
        content: Fold file contents (loso_fold_file).
        path: Destination JSON file.

    Returns:
        The written path.

    Raises:
        ValueError: If the folds are invalid.
    """
    from ieddet.pipelines.loso_run import inner_folds_from_dict

    inner_folds_from_dict(json.loads(json.dumps(content)))
    write_json_atomic(path, content)
    return Path(path)
