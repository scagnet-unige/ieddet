"""Tests of the epoch-level evaluation of ieddet.evaluation.epochs."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ieddet.evaluation.epochs import epoch_curve, epoch_curve_areas, epoch_table, load_model_epochs
from ieddet.evaluation.matching import epoch_counts
from ieddet.utils.io import epoch_scores_to_npz
from ieddet.utils.scores import EpochScores

RECORDING = "sub-01_task-x"


@pytest.fixture
def inventory() -> pd.DataFrame:
    """Returns an inventory of one 10 s recording with the channels a, b and c."""
    return pd.DataFrame([{"recording": RECORDING, "subject": "sub-01", "duration_s": 10.0, "channels": ["a", "b", "c"]}])


def write_epochs(model_dir: Path, score: np.ndarray, channels: list[str], epoch_s: float = 0.25) -> None:
    """Writes an epochs NPZ of recording sub-01_task-x.

    Args:
        model_dir: Detections folder (created when missing).
        score: Epoch scores (n_channels, n_epochs).
        channels: Channel names.
        epoch_s: Epoch length in seconds.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    epochs = EpochScores(
        channels=channels, epoch_s=epoch_s, duration_s=score.shape[1] * epoch_s,
        score=score.astype(np.float32), peak_time=np.full(score.shape, np.nan)
    )
    epoch_scores_to_npz(epochs, model_dir / f"{RECORDING}_desc-bipolar_epochs.npz")


def counts_at(table: pd.DataFrame, threshold: float) -> dict[str, int]:
    """Counts the epochs of an epoch table at one threshold, the reference of epoch_curve.

    Args:
        table: Table of epoch_table.
        threshold: Score threshold; unscored epochs (NaN) are never predicted.

    Returns:
        Mapping from epoch_TP, epoch_FP, epoch_FN and epoch_TN to their counts.
    """
    pred = table["score"].to_numpy(dtype=float) >= threshold
    label = table["label"].to_numpy(dtype=bool)
    return {
        "epoch_TP": int((pred & label).sum()), "epoch_FP": int((pred & ~label).sum()),
        "epoch_FN": int((~pred & label).sum()), "epoch_TN": int((~pred & ~label).sum()),
    }


def gt(rows: list[tuple[str, float]]) -> pd.DataFrame:
    """Builds reference events on recording sub-01_task-x.

    Args:
        rows: (channel, onset) pairs.

    Returns:
        The reference table.
    """
    df = pd.DataFrame(rows, columns=["channel", "onset"])
    df["recording"] = RECORDING
    return df


def test_epoch_table_labels_and_missing_channels(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks the labels, the NaN scores of missing channels and the epoch length check."""
    rng = np.random.default_rng(0)
    # Channel 'c' is absent from the run and one extra epoch exceeds the inventory duration
    write_epochs(tmp_path / "M", rng.uniform(size=(2, 41)), ["a", "b"])
    scores = load_model_epochs(tmp_path / "M")
    assert scores.attrs["epoch_s"] == 0.25 and scores["rater"].unique().tolist() == ["M"]

    table = epoch_table(scores, gt([("a", 1.1), ("a", 1.2), ("b", 9.99)]), inventory)
    assert len(table) == 3 * 40
    a = table[table["channel"] == "a"]
    assert a["label"].sum() == 1 and bool(a.loc[a["epoch"] == 4, "label"].iloc[0])
    assert table[table["channel"] == "c"]["score"].isna().all()
    with pytest.raises(ValueError):
        epoch_table(scores, gt([]), inventory, epoch_s=0.5)


def test_epoch_curve_matches_counts_at_every_threshold(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks that the epoch curve equals the counts at its thresholds and the epoch rule on onsets."""
    rng = np.random.default_rng(1)
    score = np.round(rng.uniform(size=(3, 40)), 2)
    score[2, :5] = np.nan
    write_epochs(tmp_path / "M", score, ["a", "b", "c"])
    ref = gt([(ch, float(t)) for ch in "abc" for t in rng.uniform(0, 10, 6)])
    table = epoch_table(load_model_epochs(tmp_path / "M"), ref, inventory)

    curve = epoch_curve(table)
    assert (np.diff(curve["threshold"].to_numpy()) < 0).all()
    assert (np.diff(curve["epoch_TP"].to_numpy()) >= 0).all()
    for _, row in curve.sample(10, random_state=0).iterrows():
        at = counts_at(table, row["threshold"])
        assert [at[c] for c in ("epoch_TP", "epoch_FP", "epoch_FN", "epoch_TN")] == \
               [row[c] for c in ("epoch_TP", "epoch_FP", "epoch_FN", "epoch_TN")]

    # Thresholded scores binarize exactly like the epoch rule applied to onsets in those epochs
    threshold = 0.5
    for ch, group in table.groupby("channel"):
        pred_onsets = group.loc[group["score"] >= threshold, "epoch"].to_numpy() * 0.25 + 0.1
        brute = epoch_counts(ref[ref["channel"] == ch]["onset"].to_numpy(), pred_onsets, 10.0)
        at = counts_at(group, threshold)
        assert all(at[k] == v for k, v in brute.items())


def test_epoch_curve_areas_match_sklearn_without_unscored(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks that the epoch areas equal scikit-learn's without unscored epochs."""
    rng = np.random.default_rng(2)
    write_epochs(tmp_path / "M", rng.uniform(size=(3, 40)), ["a", "b", "c"])
    ref = gt([(ch, float(t)) for ch in "abc" for t in rng.uniform(0, 10, 8)])
    table = epoch_table(load_model_epochs(tmp_path / "M"), ref, inventory)
    areas = epoch_curve_areas(epoch_curve(table))
    y, s = table["label"].to_numpy(dtype=int), table["score"].to_numpy()
    assert areas["epoch_ap"] == pytest.approx(average_precision_score(y, s))
    assert areas["epoch_roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert areas["epoch_max_sensitivity"] == pytest.approx(1.0)


def test_epoch_curve_per_subject(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks the per-subject epoch curve of a single subject."""
    write_epochs(tmp_path / "M", np.linspace(0, 1, 120).reshape(3, 40), ["a", "b", "c"])
    table = epoch_table(load_model_epochs(tmp_path / "M"), gt([("a", 2.0)]), inventory)
    curves = epoch_curve(table, by="subject")
    assert curves["subject"].unique().tolist() == ["sub-01"]
    assert len(curves) == len(epoch_curve(table))


def test_tolerant_epoch_curve_matches_tolerant_counts(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks that the tolerant epoch curve equals the tolerant counts on onsets."""
    rng = np.random.default_rng(3)
    score = np.round(rng.uniform(size=(3, 40)), 2)
    score[1, 10:14] = np.nan
    write_epochs(tmp_path / "M", score, ["a", "b", "c"])
    ref = gt([(ch, float(t)) for ch in "abc" for t in rng.uniform(0, 10, 5)])
    table = epoch_table(load_model_epochs(tmp_path / "M"), ref, inventory, epoch_rule="tolerant")
    assert table.attrs["epoch_rule"] == "tolerant"

    full = epoch_table(load_model_epochs(tmp_path / "M"), ref, inventory)
    for threshold in (0.2, 0.5, 0.9):
        for ch in "abc":
            group = full[full["channel"] == ch]
            pred_onsets = group.loc[group["score"] >= threshold, "epoch"].to_numpy() * 0.25 + 0.1
            brute = epoch_counts(ref[ref["channel"] == ch]["onset"].to_numpy(), pred_onsets, 10.0, epoch_rule="tolerant")
            at = counts_at(table[table["channel"] == ch], threshold)
            assert all(at[k] == v for k, v in brute.items())


def test_epoch_table_rejects_phantom_reference_channel(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks that a reference event on an uninventoried channel raises."""
    write_epochs(tmp_path / "M", np.zeros((3, 40)), ["a", "b", "c"])
    with pytest.raises(ValueError):
        epoch_table(load_model_epochs(tmp_path / "M"), gt([("z", 1.0)]), inventory)
