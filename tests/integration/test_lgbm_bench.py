"""End-to-end run of the LightGBM benchmark on mini_bids.

Two neg_pos_ratio variants run in parallel processes through every stage (final and check_run
skip without a fold file), then a rerun must skip every fold. One variant with inner calibration
subjects runs through every stage, and its run checks must catch a missing reference output.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ieddet.training.lgbm.run import FINAL_STATS_FILE, FOLD_STATS_FILE, STAGES, VARIANT_FILE, VARIANTS_CSV, inner_run_checks, run
from ieddet.pipelines.loso_run import FINAL_DIR, REFERENCE_DIR, list_subjects, read_inner_folds

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow

VARIANTS = ["LGBM_BENCH_r0_5", "LGBM_BENCH_r2"]


@pytest.fixture(scope="module")
def bench_config(mini_bids: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Writes a benchmark configuration with two neg_pos_ratio variants for mini_bids.

    Returns:
        Path of the configuration.
    """
    work_dir = tmp_path_factory.mktemp("lgbm_bench_work")
    config = {
        "paths": {"bids_root": mini_bids.as_posix(), "work_dir": work_dir.as_posix()},
        "loso": {"subjects": None, "scored": True, "n_workers": 2},
        "name_prefix": "LGBM_BENCH",
        "base_params": {"prob_threshold": 0.8, "negative_channels": "all"},
        "grid": {"neg_pos_ratio": [0.5, 2]},
    }
    path = work_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def bench_run(bench_config: Path):
    """Runs every stage of the benchmark once per module.

    Returns:
        The resolved configuration of the run.
    """
    return run(bench_config, list(STAGES))


def test_outputs_of_every_variant(bench_run, mini_bids: Path) -> None:
    """Checks the outputs, parameters and fold statistics of every variant."""
    subjects = list_subjects(mini_bids)
    for name, ratio in zip(VARIANTS, (0.5, 2)):
        detections = bench_run.output_root / "detections" / name
        params = json.loads((detections / "params.json").read_text(encoding="utf-8"))
        assert params["neg_pos_ratio"] == ratio
        assert params["negative_channels"] == "all"
        assert params["cv_scheme"] == "loso"
        assert len(list(detections.glob("*_scores.parquet"))) == len(subjects)
        assert len(list(detections.glob("*_epochs.npz"))) == len(subjects)
        assert (bench_run.output_root / "derivatives" / name / "dataset_description.json").exists()
        stats = json.loads((bench_run.checkpoint_root / name / FOLD_STATS_FILE).read_text(encoding="utf-8"))
        assert sorted(stats) == subjects
        for fold in stats.values():
            assert fold["negative"] == pytest.approx(fold["positive"] * ratio, abs=fold["n_train_subjects"])


def test_report(bench_run, mini_bids: Path) -> None:
    """Checks variants.csv, the copied provenance files and the resolved variants."""
    table = pd.read_csv(bench_run.results_dir / VARIANTS_CSV).set_index("model_name")
    assert list(table.index) == VARIANTS
    assert (table["folds_done"] == len(list_subjects(mini_bids))).all()
    assert table.loc["LGBM_BENCH_r2", "neg_per_pos"] > table.loc["LGBM_BENCH_r0_5", "neg_per_pos"]
    for file_name in ("config_resolved.yaml", "env.json", "bench.log"):
        assert (bench_run.results_dir / file_name).exists()
    resolved = yaml.safe_load((bench_run.results_dir / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert list(resolved["variants"]) == VARIANTS


def test_rerun_skips_every_fold(bench_run, bench_config: Path) -> None:
    """Checks that a rerun of the loso stage skips every fold."""
    run(bench_config, ["loso"], variants=[VARIANTS[0]])
    record = json.loads((bench_run.checkpoint_root / VARIANTS[0] / VARIANT_FILE).read_text(encoding="utf-8"))
    assert set(record["folds"].values()) == {"skipped"}


INNER_FOLDS = {
    "folds": [
        {"train": ["sub-05"], "val": ["sub-17"], "test": ["sub-01"]},
        {"train": ["sub-17"], "val": ["sub-01"], "test": ["sub-05"]},
        {"train": ["sub-01"], "val": ["sub-05"], "test": ["sub-17"]},
    ],
    "final": {"train": ["sub-01", "sub-05"], "val": ["sub-17"]},
}


@pytest.fixture(scope="module")
def inner_run(mini_bids: Path, tmp_path_factory: pytest.TempPathFactory):
    """Runs every stage of a one-variant benchmark with inner calibration subjects on mini_bids.

    Returns:
        The resolved configuration of the run.
    """
    work_dir = tmp_path_factory.mktemp("lgbm_bench_inner_work")
    folds_path = work_dir / "folds.json"
    folds_path.write_text(json.dumps(INNER_FOLDS), encoding="utf-8")
    config = {
        "paths": {"bids_root": mini_bids.as_posix(), "work_dir": work_dir.as_posix()},
        "loso": {"subjects": None, "scored": True, "n_workers": 1, "folds": folds_path.as_posix()},
        "name_prefix": "LGBM_INNER",
        "base_params": {"prob_threshold": 0.8, "negative_channels": "annotated"},
        "grid": {},
    }
    path = work_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return run(path, list(STAGES))


def test_inner_run_outputs(inner_run) -> None:
    """Checks the scheme, the reference outputs of every fold and the deployment model of the inner run."""
    detections = inner_run.output_root / "detections" / "LGBM_INNER"
    params = json.loads((detections / "params.json").read_text(encoding="utf-8"))
    assert params["cv_scheme"] == "loso3_inner1"
    assert sorted(params["loso_folds"]) == ["sub-01", "sub-05", "sub-17"]
    for fold in INNER_FOLDS["folds"]:
        reference = inner_run.checkpoint_root / "LGBM_INNER" / fold["test"][0] / REFERENCE_DIR / "detections" / "LGBM_INNER"
        assert [p.name.split("_")[0] for p in reference.glob("*_scores.parquet")] == fold["val"]
    final_dir = inner_run.checkpoint_root / "LGBM_INNER" / FINAL_DIR
    assert (final_dir / "best_LGBM_INNER.txt").exists()
    assert (final_dir / FINAL_STATS_FILE).exists()
    stats = json.loads((inner_run.checkpoint_root / "LGBM_INNER" / FOLD_STATS_FILE).read_text(encoding="utf-8"))
    assert sorted(stats) == ["sub-01", "sub-05", "sub-17"]


def test_check_run_detects_a_missing_reference(inner_run) -> None:
    """Checks that the run checks pass on the run and fail when a reference output is missing."""
    folds = read_inner_folds(inner_run.folds_path)
    assert all(passed for _, passed, _ in inner_run_checks(inner_run, "LGBM_INNER", folds))
    reference = inner_run.checkpoint_root / "LGBM_INNER" / "sub-05" / REFERENCE_DIR / "detections" / "LGBM_INNER"
    scores = next(reference.glob("*_scores.parquet"))
    moved = scores.with_suffix(".moved")
    scores.rename(moved)
    try:
        failed = {check for check, passed, _ in inner_run_checks(inner_run, "LGBM_INNER", folds) if not passed}
        assert failed == {"reference outputs"}
        with pytest.raises(SystemExit):
            STAGES["check_run"](inner_run)
    finally:
        moved.rename(scores)
