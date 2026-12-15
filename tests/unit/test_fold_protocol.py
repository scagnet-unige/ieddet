"""Tests of the per-subject average precision of the evaluation (subject_ap)."""

import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation import metrics


def counts_row(subject: str, threshold: float, tp: int, fp: int, fn: int) -> dict:
    """Builds one per-channel count row of a threshold count table (one channel per subject)."""
    return {
        "threshold": threshold, "recording": f"{subject}_task-sleep", "subject": subject, "channel": "A1-A2",
        "duration_s": 60.0, "TP": tp, "FP": fp, "FN": fn, "epoch_TP": tp, "epoch_FP": fp, "epoch_FN": fn,
        "epoch_TN": 100, "n_ref": tp + fn, "n_pred": tp + fp,
    }


@pytest.fixture
def counts() -> pd.DataFrame:
    """Four subjects in two folds; fold 1 is best at 0.9, fold 2 at 0.5; sub-05 belongs to no fold."""
    rows = [
        # Fold 1: at 0.9 F1 = 2*8/(16+2+2) = 0.8; at 0.5 F1 = 2*10/(20+20+0) = 0.5
        counts_row("sub-01", 0.5, 5, 10, 0), counts_row("sub-01", 0.9, 4, 1, 1),
        counts_row("sub-02", 0.5, 5, 10, 0), counts_row("sub-02", 0.9, 4, 1, 1),
        # Fold 2: at 0.5 F1 = 2*8/(16+2+2) = 0.8; at 0.9 F1 = 2*2/(4+0+8) = 0.333
        counts_row("sub-03", 0.5, 4, 1, 1), counts_row("sub-03", 0.9, 1, 0, 4),
        counts_row("sub-04", 0.5, 4, 1, 1), counts_row("sub-04", 0.9, 1, 0, 4),
        counts_row("sub-05", 0.5, 5, 0, 0), counts_row("sub-05", 0.9, 5, 0, 0),
    ]
    return pd.DataFrame(rows)


FOLDS = pd.Series({"sub-01": 1, "sub-02": 1, "sub-03": 2, "sub-04": 2}, name="fold")


def test_subject_ap_uses_each_subject_curve(counts: pd.DataFrame) -> None:
    """Checks the per-subject AP against the step sum over decreasing thresholds."""
    ap = metrics.subject_ap(counts)
    assert list(ap.index) == ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]
    # sub-01: recall 0.8 at precision 0.8 (0.9), then +0.2 at precision 5/15 (0.5)
    assert ap["sub-01"] == pytest.approx(0.8 * 0.8 + 0.2 * 5 / 15)
    # sub-03: recall 0.2 at precision 1 (0.9), then +0.6 at precision 0.8 (0.5)
    assert ap["sub-03"] == pytest.approx(0.2 * 1.0 + 0.6 * 0.8)
    assert ap["sub-05"] == pytest.approx(1.0)
    assert np.isfinite(ap).all()


