"""LightGBM trainer: leave-one-subject-out runs of LGBMDetector over a grid of parameters.

Run as ieddet-train lgbm (ieddet.cli.train), from the directory the relative paths of the
configuration refer to:

    ieddet-train lgbm --config configs/train_lgbm.yaml --stage all

A configuration without grid is a single run (configs/train_lgbm.yaml, configs/train_lgbm_500.yaml).

Stages:
    check      environment, dataset and configuration checks; ends with "All checks passed."
    loso       Leave-One-Subject-Out run of every variant (ieddet.pipelines.loso_run, scored mode)
    final      with loso.folds: the deployment model of every variant and its calibration subjects
               (ieddet.pipelines.loso_run.final_run); skipped without a fold file
    check_run  with loso.folds: checks the folds, the outputs, the reference outputs and the
               deployment model of every variant against the fold file; skipped without a fold file
    report     results/variants.csv and copies of the provenance files

The loso and final stages are resumable: folds whose outputs exist are skipped and trained folds
are reused, so an interrupted run continues when the same command is issued again. Within a
variant, the training dataset of every subject is built once and shared by the folds
(LGBMDetector.train with dataset_cache), which gives the same models as independent folds.
"""
import argparse
import importlib
import json
import logging
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from ieddet.training.lgbm.config import TrainConfig
from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.pipelines.loso_run import (
    FINAL_DIR, FOLD_MARKER, LOSO_MANIFEST, REFERENCE_DIR, InnerFolds, final_run, list_subjects, loso_run,
    read_inner_folds, subjects_outputs_complete,
)
from ieddet.utils.paths import resolve_features_yaml
from ieddet.utils.io import write_json_atomic
from ieddet.utils.provenance import environment_info

FOLD_STATS_FILE: str = "bench_folds.json"
# Training windows and time of the deployment model, kept apart from the fold statistics of variants.csv
FINAL_STATS_FILE: str = "bench_final.json"
VARIANT_FILE: str = "bench_variant.json"
VARIANTS_CSV: str = "variants.csv"
# Modules imported by the LGBM pipeline (torch is not needed since the split of the former src/ieddet/utils/dataset.py)
REQUIRED_MODULES: tuple[str, ...] = (
    "numpy", "scipy", "pandas", "sklearn", "mne", "edfio", "yaml", "pyarrow", "psutil",
    "antropy", "pywt", "lightgbm",
)
MIN_FREE_DISK_GB: float = 2.0

logger = logging.getLogger("lgbm_bench")


def setup_logging(work_dir: Path) -> None:
    """Sends the benchmark log to the console and to work_dir/bench.log.

    Args:
        work_dir: Work directory (created when missing).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(work_dir / "bench.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def write_provenance(cfg: TrainConfig) -> None:
    """Stores the resolved configuration and the software environment in work_dir.

    Args:
        cfg: Benchmark configuration.
    """
    with open(cfg.work_dir / "config_resolved.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
    env = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cpu_count": os.cpu_count(), **environment_info()}
    write_json_atomic(cfg.work_dir / "env.json", env)


def _read_json(path: Path) -> dict[str, Any]:
    """Reads a JSON document.

    Args:
        path: JSON file.

    Returns:
        Its contents, or an empty mapping when the file does not exist.
    """
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_check(cfg: TrainConfig) -> None:
    """Checks the packages, the dataset, the features YAML, every variant and the free disk space.

    Args:
        cfg: Benchmark configuration.

    Raises:
        SystemExit: If a check fails (every problem is logged first).
    """
    problems: list[str] = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception as e:
            problems.append(f"module {module}: {e}")

    subjects: list[str] = []
    if not cfg.bids_root.is_dir():
        problems.append(f"bids_root not found: {cfg.bids_root.resolve()}")
    else:
        subjects = list_subjects(cfg.bids_root)
        if len(subjects) < 2:
            problems.append(f"{len(subjects)} subjects with recordings in {cfg.bids_root}; LOSO needs at least 2")
        for subject in subjects:
            if not list((cfg.bids_root / "derivatives").glob(f"{subject}*_interpretation.tsv")):
                problems.append(f"no interpretation TSV for {subject} in {cfg.bids_root / 'derivatives'}")
        missing = sorted(set(cfg.subjects or ()) - set(subjects))
        if missing:
            problems.append(f"loso.subjects without recordings: {missing}")

    if cfg.folds_path is not None:
        try:
            folds = read_inner_folds(cfg.folds_path)
            if subjects and folds.subjects != subjects:
                problems.append(f"the fold file {cfg.folds_path} covers {folds.subjects}, the dataset {subjects}")
            else:
                logger.info(f"Fold file {cfg.folds_path}: {folds.scheme}, deployment split "
                            f"{len(folds.final['train'])} training + {len(folds.final['val'])} calibration subjects")
        except Exception as e:
            problems.append(f"fold file {cfg.folds_path}: {e}")

    for name in cfg.variants():
        try:
            detector = LGBMDetector(**cfg.variant_params(name))
            features_yaml = resolve_features_yaml(detector.features_yaml_path)
            if not detector.target_features:
                problems.append(f"{name}: feature list '{detector.feat_list_key}' empty or absent in {features_yaml}")
        except Exception as e:
            problems.append(f"{name}: {e}")

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(cfg.work_dir).free / 1e9
    if free_gb < MIN_FREE_DISK_GB:
        problems.append(f"{free_gb:.1f} GB free in {cfg.work_dir}, below {MIN_FREE_DISK_GB} GB")

    logger.info(f"Subjects: {len(subjects)}; variants: {list(cfg.variants())}; CPUs: {os.cpu_count()}; free disk {free_gb:.1f} GB")
    if problems:
        for problem in problems:
            logger.error(problem)
        raise SystemExit(f"{len(problems)} check(s) failed.")
    logger.info("All checks passed.")


def cached_train_fn(stats_path: Path) -> Callable[[BaseIEDDetector, Path, list[str]], None]:
    """Builds the fold training function of one variant.

    The function trains with a dataset cache shared by the folds of the variant and records the
    training windows and training time of every fold in stats_path.

    Args:
        stats_path: JSON file of the fold statistics (bench_folds.json).

    Returns:
        The training function (detector, train_root, train_subjects) of loso_run.
    """
    cache: dict[tuple, Any] = {}

    def train_fn(detector: BaseIEDDetector, train_root: Path, train_subjects: list[str]) -> None:
        """Trains one fold with the shared dataset cache and records its training windows and duration.

        Args:
            detector: Detector of the fold.
            train_root: Annotated dataset.
            train_subjects: Training subjects of the fold.
        """
        start = time.perf_counter()
        detector.train(train_root, subjects=train_subjects, dataset_cache=cache)
        stats = _read_json(stats_path)
        stats[Path(detector.checkpoint_dir).name] = {
            **(detector.train_counts or {}),
            "n_train_subjects": len(train_subjects),
            "train_s": round(time.perf_counter() - start, 1),
        }
        write_json_atomic(stats_path, stats)

    return train_fn


def run_variant(cfg: TrainConfig, name: str) -> dict[str, Any]:
    """Runs the LOSO classification of one variant.

    Args:
        cfg: Benchmark configuration.
        name: Variant name.

    Returns:
        The record of the run (model name, finish time, wall time, fold statuses), also written to
        bench_variant.json.
    """
    variant_dir = cfg.checkpoint_root / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    folds = loso_run(
        model_class=LGBMDetector,
        params=cfg.variant_params(name),
        bids_root=cfg.bids_root,
        output_root=cfg.output_root,
        checkpoint_root=cfg.checkpoint_root,
        subjects=list(cfg.subjects) if cfg.subjects else None,
        train_fn=cached_train_fn(variant_dir / FOLD_STATS_FILE),
        scored=cfg.scored,
        inner_folds=read_inner_folds(cfg.folds_path) if cfg.folds_path is not None else None,
    )
    record = {
        "model_name": name,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "wall_s": round(time.perf_counter() - start, 1),
        "folds": {fold["held_out"]: fold["status"] for fold in folds},
    }
    write_json_atomic(variant_dir / VARIANT_FILE, record)
    return record


def _log_variant(record: dict[str, Any]) -> None:
    """Logs the wall time and the fold status counts of a variant run.

    Args:
        record: Record of run_variant.
    """
    statuses = list(record["folds"].values())
    counts = ", ".join(f"{statuses.count(s)} {s}" for s in ("processed", "skipped", "failed"))
    logger.info(f"Variant {record['model_name']} finished in {record['wall_s'] / 60:.1f} min: {counts}")


def run_loso(cfg: TrainConfig) -> None:
    """Runs every variant, sequentially or over cfg.n_workers processes.

    Variants with failed folds are reported; rerunning the stage retries them.

    Args:
        cfg: Benchmark configuration.
    """
    names = list(cfg.variants())
    logger.info(f"LOSO of {len(names)} variants with {cfg.n_workers} worker(s): {names}")
    failed: list[str] = []
    if cfg.n_workers == 1:
        for name in names:
            logger.info(f"Variant {name} started")
            record = run_variant(cfg, name)
            _log_variant(record)
            failed += [name] if "failed" in record["folds"].values() else []
    else:
        # spawn, not fork: a child forked after LightGBM has started OpenMP in the parent hangs
        # (Linux default up to Python 3.13); each worker reopens the log
        with ProcessPoolExecutor(max_workers=min(cfg.n_workers, len(names)), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=setup_logging, initargs=(cfg.work_dir,)) as pool:
            futures = {pool.submit(run_variant, cfg, name): name for name in names}
            for future in as_completed(futures):
                record = future.result()
                _log_variant(record)
                failed += [record["model_name"]] if "failed" in record["folds"].values() else []
    if failed:
        logger.warning(f"Variants with failed folds (rerun the stage to retry them): {failed}")


def run_final(cfg: TrainConfig) -> None:
    """Trains the deployment model of every variant on the deployment split of the fold file.

    The model is trained on the deployment training subjects into loso/<name>/final and classifies
    the deployment calibration subjects into loso/<name>/final/reference (final_run). Without a
    fold file the stage does nothing.

    Args:
        cfg: Benchmark configuration.

    Raises:
        SystemExit: If the deployment model of a variant fails.
    """
    if cfg.folds_path is None:
        logger.info("No fold file (loso.folds): no deployment model, stage skipped.")
        return
    folds = read_inner_folds(cfg.folds_path)
    failed = []
    for name in cfg.variants():
        record = final_run(
            model_class=LGBMDetector,
            params=cfg.variant_params(name),
            train_root=cfg.bids_root,
            checkpoint_root=cfg.checkpoint_root,
            split=folds.final,
            train_fn=cached_train_fn(cfg.checkpoint_root / name / FINAL_DIR / FINAL_STATS_FILE),
            scored=cfg.scored,
        )
        logger.info(f"Deployment model of {name}: {record['status']} ({len(record['train_subjects'])} training, "
                    f"calibration subjects {record['val_subjects']})")
        failed += [name] if record["status"] == "failed" else []
    if failed:
        raise SystemExit(f"Deployment model failed for {failed}; rerun the stage to retry.")


def inner_run_checks(cfg: TrainConfig, name: str, folds: InnerFolds) -> list[tuple[str, bool, str]]:
    """Checks one variant run with inner calibration subjects against its fold file.

    Args:
        cfg: Benchmark configuration.
        name: Variant name.
        folds: Folds of the fold file.

    Returns:
        One (check name, passed, detail) per check: the folds of loso.json, the training and inner
        subjects of every fold marker, the fold boosters, the held-out outputs, the reference outputs
        of every fold (inner subjects only), params.json, and the deployment model (marker, booster,
        reference outputs).
    """
    detector = LGBMDetector(**cfg.variant_params(name))
    booster_file = f"best_{name}.txt"
    detections = cfg.output_root / "detections" / name
    model_root = cfg.checkpoint_root / name
    manifest = _read_json(detections / LOSO_MANIFEST)
    results: list[tuple[str, bool, str]] = []

    def add(check: str, problems: list[str], passed_detail: str) -> None:
        """Appends one check result.

        Args:
            check: Check name.
            problems: Problems found; empty for a passed check.
            passed_detail: Detail printed when the check passes.
        """
        results.append((check, not problems, passed_detail if not problems else "; ".join(problems[:5])))

    problems = []
    if manifest.get("cv_scheme") != folds.scheme:
        problems.append(f"loso.json cv_scheme {manifest.get('cv_scheme')!r}, expected {folds.scheme!r}")
    if sorted(manifest.get("folds", {})) != folds.subjects:
        problems.append(f"loso.json holds {len(manifest.get('folds', {}))} folds, expected {len(folds.folds)}")
    add("folds", problems, f"{len(folds.folds)} folds, {folds.scheme}")

    marker_problems, booster_problems, held_out_problems, reference_problems = [], [], [], []
    for held_out, split in folds.folds.items():
        fold_dir = model_root / held_out
        marker = _read_json(fold_dir / FOLD_MARKER)
        if marker.get("train_subjects") != split["train"] or marker.get("inner_val") != split["val"]:
            marker_problems.append(f"{held_out}: fold.json subjects differ from the fold file")
        elif set(marker["train_subjects"]) & (set(split["val"]) | {held_out}):
            marker_problems.append(f"{held_out}: training subjects include inner or held-out subjects")
        if not (fold_dir / booster_file).is_file():
            booster_problems.append(f"{held_out}: {booster_file} missing")
        if not subjects_outputs_complete(detector, cfg.bids_root, [held_out], cfg.output_root, cfg.scored):
            held_out_problems.append(f"{held_out}: outputs incomplete")
        reference_root = fold_dir / REFERENCE_DIR
        scored_subjects = sorted({p.name.split("_")[0] for p in (reference_root / "detections" / name).glob("*_detections.json")})
        if scored_subjects != sorted(split["val"]):
            reference_problems.append(f"{held_out}: reference holds {scored_subjects}, expected {sorted(split['val'])}")
        elif not subjects_outputs_complete(detector, cfg.bids_root, split["val"], reference_root, cfg.scored):
            reference_problems.append(f"{held_out}: reference outputs incomplete")
    add("training subjects", marker_problems, f"every fold trained on its {len(next(iter(folds.folds.values()))['train'])} "
        "training subjects, disjoint from its inner and held-out subjects")
    add("fold boosters", booster_problems, f"{len(folds.folds)} boosters")
    add("held-out outputs", held_out_problems, f"{len(folds.folds)} subjects, scored={cfg.scored}")
    add("reference outputs", reference_problems, f"{folds.n_inner} inner subjects scored by every fold model, nothing else")

    params = _read_json(detections / "params.json")
    problems = []
    if params.get("cv_scheme") != folds.scheme:
        problems.append(f"cv_scheme {params.get('cv_scheme')!r}")
    if params.get("loso_folds") != folds.fold_params():
        problems.append("loso_folds differ from the fold file")
    differences = detector.run_params_differences(detections)
    if differences:
        problems.append(f"parameters differ from the variant: {differences}")
    add("params.json", problems, f"{folds.scheme}, loso_folds and parameters as configured")

    final_dir = model_root / FINAL_DIR
    marker = _read_json(final_dir / FOLD_MARKER)
    problems = []
    if marker.get("mode") != "inner_val" or marker.get("train_subjects") != folds.final["train"] \
            or marker.get("val_subjects") != folds.final["val"]:
        problems.append("final/fold.json missing or its subjects differ from the deployment split")
    if not (final_dir / booster_file).is_file():
        problems.append(f"final/{booster_file} missing")
    scored_subjects = sorted({p.name.split("_")[0] for p in (final_dir / REFERENCE_DIR / "detections" / name).glob("*_detections.json")})
    if scored_subjects != sorted(folds.final["val"]):
        problems.append(f"final reference holds {scored_subjects}, expected {sorted(folds.final['val'])}")
    elif not subjects_outputs_complete(detector, cfg.bids_root, folds.final["val"], final_dir / REFERENCE_DIR, cfg.scored):
        problems.append("final reference outputs incomplete")
    add("deployment model", problems, f"{len(folds.final['train'])} training subjects, calibration subjects {folds.final['val']}")
    return results


def run_check_run(cfg: TrainConfig) -> None:
    """Checks every variant run with inner calibration subjects (inner_run_checks).

    Prints one PASS or FAIL line per check. Without a fold file the stage does nothing.

    Args:
        cfg: Benchmark configuration.

    Raises:
        SystemExit: If a check fails.
    """
    if cfg.folds_path is None:
        logger.info("No fold file (loso.folds): stage skipped.")
        return
    folds = read_inner_folds(cfg.folds_path)
    n_failed = 0
    for name in cfg.variants():
        for check, passed, detail in inner_run_checks(cfg, name, folds):
            logger.info(f"{'PASS' if passed else 'FAIL'}  {name}  {check}: {detail}")
            n_failed += not passed
    if n_failed:
        raise SystemExit(f"{n_failed} check(s) failed.")
    logger.info("All run checks passed.")


def variant_table(cfg: TrainConfig) -> pd.DataFrame:
    """Summarizes every variant.

    Args:
        cfg: Benchmark configuration.

    Returns:
        One row per variant: swept values, expected and completed folds, training windows per fold
        and timing.
    """
    expected = len(cfg.subjects) if cfg.subjects else len(list_subjects(cfg.bids_root))
    rows = []
    for name, swept in cfg.variants().items():
        variant_dir = cfg.checkpoint_root / name
        manifest = _read_json(cfg.output_root / "detections" / name / LOSO_MANIFEST)
        stats = pd.DataFrame(_read_json(variant_dir / FOLD_STATS_FILE)).T
        last_run = _read_json(variant_dir / VARIANT_FILE)
        row: dict[str, Any] = {"model_name": name, **swept, "folds_expected": expected, "folds_done": len(manifest.get("folds", {}))}
        if len(stats):
            row.update({
                "folds_trained": len(stats),
                "train_positive_mean": float(stats["positive"].mean()),
                "train_negative_mean": float(stats["negative"].mean()),
                "neg_per_pos": float(stats["negative"].sum() / stats["positive"].sum()),
                "train_s_total": float(stats["train_s"].sum()),
            })
        row["last_run_wall_s"] = last_run.get("wall_s")
        rows.append(row)
    return pd.DataFrame(rows)


def run_report(cfg: TrainConfig) -> None:
    """Writes results/variants.csv and copies the provenance files into results/.

    Args:
        cfg: Benchmark configuration.
    """
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    table = variant_table(cfg)
    table.to_csv(cfg.results_dir / VARIANTS_CSV, index=False)
    logger.info(f"Variants:\n{table.to_string(index=False)}")
    for handler in logger.handlers:
        handler.flush()
    for file_name in ("config_resolved.yaml", "env.json", "bench.log"):
        if (cfg.work_dir / file_name).exists():
            shutil.copy2(cfg.work_dir / file_name, cfg.results_dir / file_name)
    logger.info(f"Results in {cfg.results_dir.resolve()}; outputs to copy back in {cfg.output_root.resolve()}")


STAGES: dict[str, Callable[[TrainConfig], None]] = {
    "check": run_check,
    "loso": run_loso,
    "final": run_final,
    "check_run": run_check_run,
    "report": run_report,
}


def run(config_path: str | Path, stages: list[str], variants: list[str] | None = None) -> TrainConfig:
    """Runs the given stages in order on the (optionally filtered) variants.

    Args:
        config_path: YAML configuration.
        stages: Stage names of STAGES.
        variants: Variant names to keep, or None.

    Returns:
        The filtered configuration.
    """
    cfg = TrainConfig.from_yaml(config_path).filtered(variants)
    setup_logging(cfg.work_dir)
    write_provenance(cfg)
    for stage in stages:
        logger.info(f"Stage '{stage}' started")
        STAGES[stage](cfg)
        logger.info(f"Stage '{stage}' finished")
    return cfg


def main(argv: list[str] | None = None) -> None:
    """Parses the command-line arguments and runs the selected stage.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(prog="ieddet-train lgbm", description="LightGBM trainer: LOSO runs of LGBMDetector over a parameter grid.")
    parser.add_argument("--config", default="configs/train_lgbm.yaml", help="YAML configuration of the run.")
    parser.add_argument("--stage", default="all", choices=["all", *STAGES],
                        help="Stage to run; 'all' runs check, loso, final, check_run and report in order.")
    parser.add_argument("--variants", nargs="+", help="Restrict to variant names (<name_prefix>_<grid tokens>).")
    args = parser.parse_args(argv)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    run(args.config, stages, args.variants)


if __name__ == "__main__":
    main()
