"""Tests of the adapter of the cnn_bench results (src/ieddet/evaluation/bench.py) on the CPU smoke example.

The example (tests/data/cnn_bench_smoke) holds 1 unit and 2
folds, with validation subjects sub-03, sub-09 and sub-23 and test subject sub-04. Peak
alignment needs the recordings of the annotated dataset, so the tests are skipped when it is
absent.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ieddet.training.cnn.export import (
    BenchResults, RecordingSignal, bench_detector, cached_scored_events, load_bench_results, preprocessed_signals, scored_events,
    unit_rater
)
from ieddet.evaluation.loading import load_ground_truth
from ieddet.utils.bids import validate_raters
from ieddet.utils.bids import recording_inventory
from ieddet.evaluation.metrics import threshold_curve
from tests.conftest import FULL_DATASET_ROOT, REPO_ROOT

SMOKE_DIR = REPO_ROOT / "tests" / "data" / "cnn_bench_smoke"
MANUAL_DIR = REPO_ROOT / "data" / "input" / "manual_der_JSONS"


@pytest.fixture(scope="module")
def smoke() -> BenchResults:
    """Loads the smoke example; skips when it is missing.

    Returns:
        The benchmark run.
    """
    if not SMOKE_DIR.exists():
        pytest.skip(f"Smoke example missing at {SMOKE_DIR}")
    return load_bench_results(SMOKE_DIR)


@pytest.fixture(scope="module")
def unit(smoke: BenchResults):
    """Returns the single unit of the smoke example."""
    return smoke.units()[0]


@pytest.fixture(scope="module")
def probs(smoke: BenchResults, unit) -> dict[str, pd.DataFrame]:
    """Returns the window probabilities of the 'val' and 'test' splits of the smoke unit."""
    return {split: smoke.probs(unit, split) for split in ("val", "test")}


@pytest.fixture(scope="module")
def signals(smoke: BenchResults, unit, probs: dict[str, pd.DataFrame]) -> dict[str, RecordingSignal]:
    """Preprocesses the recordings of the smoke example as on the server; skips without the dataset.

    Returns:
        Mapping from recording prefix to its preprocessed signal.
    """
    if not FULL_DATASET_ROOT.exists():
        pytest.skip(f"Annotated dataset missing at {FULL_DATASET_ROOT}")
    recordings = sorted(set(probs["val"]["recording"]) | set(probs["test"]["recording"]))
    return preprocessed_signals(FULL_DATASET_ROOT, unit.band, recordings, apply_notch=bool(smoke.config["apply_notch"]))


@pytest.fixture(scope="module")
def ground_truth() -> pd.DataFrame:
    """Loads the manual annotations; skips when they are missing.

    Returns:
        The annotation event table.
    """
    if not MANUAL_DIR.exists():
        pytest.skip(f"Manual annotations missing at {MANUAL_DIR}")
    return load_ground_truth(MANUAL_DIR)


def test_results_and_units_are_loaded(smoke: BenchResults, unit) -> None:
    """Checks the loaded tables, the unit and its rater name."""
    assert smoke.runs_dir is None
    assert unit.id == "1-100Hz/cwt/subject_zscore/bce"
    assert smoke.unit("cwt|subject_zscore|bce") == unit
    assert smoke.tables["summary"]["rater"].tolist() == [unit_rater(unit)]
    assert {"fold_metrics", "folds", "fold_histories"} <= set(smoke.tables)


def test_window_count_per_channel(smoke: BenchResults, probs: dict[str, pd.DataFrame], signals: dict[str, RecordingSignal]) -> None:
    """Checks the window count and centers of every channel against the preprocessed signal."""
    for table in probs.values():
        for (fold, recording), g in table.groupby(["fold", "recording"]):
            signal = signals[recording]
            window = int(smoke.window_s * signal.fs)
            step = max(1, int(window * (1.0 - smoke.overlap)))
            expected = (signal.signal.shape[1] - window) // step + 1
            counts = g.groupby("channel").size()
            assert sorted(counts.index) == sorted(signal.ch_names)
            assert (counts == expected).all()
            centers = g.loc[g["channel"] == signal.ch_names[0], "center_s"].to_numpy()
            np.testing.assert_allclose(centers, np.arange(expected) * step / signal.fs + smoke.window_s / 2)


def test_candidate_events_are_nested(smoke: BenchResults, unit, probs: dict[str, pd.DataFrame], signals: dict[str, RecordingSignal]) -> None:
    """Checks that candidates at a higher floor are the lower-floor candidates reaching it."""
    detector = bench_detector(smoke, unit)
    low = scored_events(probs["val"], signals, detector, "r", floor=0.01)
    high = scored_events(probs["val"], signals, detector, "r", floor=0.5)
    assert len(high) and len(low) > len(high)
    pd.testing.assert_frame_equal(low[low["prob"] >= 0.5].reset_index(drop=True), high)


def test_threshold_curve_is_monotone(
    smoke: BenchResults, unit, probs: dict[str, pd.DataFrame], signals: dict[str, RecordingSignal], ground_truth: pd.DataFrame
) -> None:
    """Checks that the predicted and matched counts decrease with the threshold."""
    events = scored_events(probs["val"], signals, bench_detector(smoke, unit), unit_rater(unit))
    inventory = recording_inventory(FULL_DATASET_ROOT, subjects=sorted(events["subject"].unique()))
    assert validate_raters(events, inventory).empty
    curve = threshold_curve(ground_truth, events, np.round(np.arange(0.01, 1.0, 0.07), 2), inventory)
    assert np.all(np.diff(curve["n_pred"].to_numpy()) <= 0)
    assert np.all(np.diff(curve["TP"].to_numpy()) <= 0)


def test_cached_events_are_reused(smoke: BenchResults, unit, probs: dict[str, pd.DataFrame], signals: dict[str, RecordingSignal], tmp_path: Path) -> None:
    """Checks that cached validation events are reused without rewriting the cache."""
    first = cached_scored_events(smoke, unit, "val", signals, cache_dir=tmp_path)
    data_path = next((tmp_path / "peaks").glob("*_val.parquet"))
    stamp = data_path.stat().st_mtime_ns
    second = cached_scored_events(smoke, unit, "val", signals, cache_dir=tmp_path)
    assert data_path.stat().st_mtime_ns == stamp
    pd.testing.assert_frame_equal(first, second)
    assert set(first["fold"]) <= set(probs["val"]["fold"])
    assert set(first["subject"]) <= set(probs["val"]["subject"])
