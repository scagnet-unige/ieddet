"""Report stage of the CNN benchmark: collects the outputs of all units into results/.

results/ is the only folder needed for the analysis:

    summary.csv           one row per unit: CV window metrics (mean, std over folds), timing, peak
                          GPU memory of training and prediction (largest over the folds)
    fold_metrics.csv      one row per (unit, fold): best-epoch validation metrics, training time and
                          GPU memory (metrics.json), prediction time and GPU memory (predict.json)
    fold_histories.csv    per-epoch training history of every (unit, fold)
    val_probs.parquet     out-of-fold window probabilities, every (unit, fold)
    test_probs.parquet    test window probabilities of every fold model, every (unit, fold)
    folds.csv             subject -> fold (val) or test assignment; in the 'loso' scheme one row
                          per (fold, subject) for the inner validation ('val') and held-out
                          ('test') subjects of every fold
    windows.csv           training window counts per (band, tf_mode, recording)
    cost.csv              cache time and mean epoch time per (band, tf_mode)
    config_resolved.yaml, env.json, bench.log   provenance of the run

Thresholds, event metrics, the fold ensemble and the calibration of the leave-one-subject-out
models are computed from the Parquet files by ieddet.training.cnn.export.
"""
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from ieddet.training.cnn.config import TrainConfig
from ieddet.training.cnn.infer import CATEGORY_COLUMNS, PROB_FILES, as_categories, write_parquet

logger = logging.getLogger("cnn_bench")

UNIT_KEYS: list[str] = ["band", "tf_mode", "norm_mode", "loss"]
# Cost columns of fold_metrics.csv, empty for folds run on CPU or before they were recorded
COST_COLUMNS: tuple[str, ...] = (
    "gpu_resident_mib", "gpu_train_peak_mib", "gpu_train_reserved_mib",
    "predict_time_s", "gpu_predict_peak_mib", "gpu_predict_reserved_mib",
)
PREDICT_KEYS: tuple[str, ...] = ("predict_time_s", "gpu_predict_peak_mib", "gpu_predict_reserved_mib")


def _read_json(path: Path) -> dict[str, Any]:
    """Reads a JSON document.

    Args:
        path: JSON file.

    Returns:
        Its contents.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _fold_record(metrics_path: Path) -> dict[str, Any]:
    """Returns the metrics of a fold with the prediction cost of its predict.json, when present.

    Args:
        metrics_path: The fold's metrics.json.

    Returns:
        The contents of metrics.json and the PREDICT_KEYS of predict.json.
    """
    record = _read_json(metrics_path)
    predict_path = metrics_path.parent / "predict.json"
    if predict_path.exists():
        predict = _read_json(predict_path)
        record |= {key: predict.get(key) for key in PREDICT_KEYS}
    return record


def _unit_keys(run_dir: Path, runs_root: Path) -> dict[str, str]:
    """Returns the unit keys of a run folder.

    Args:
        run_dir: Folder runs/<band>/<tf_mode>/<norm>/<loss>.
        runs_root: The runs/ folder.

    Returns:
        Mapping from UNIT_KEYS to the folder names.
    """
    return dict(zip(UNIT_KEYS, run_dir.relative_to(runs_root).parts))


def _with_lead_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Moves the unit keys (and fold) to the front of a table.

    Args:
        table: Table with unit key columns.

    Returns:
        The reordered table.
    """
    lead = [c for c in UNIT_KEYS + ["fold"] if c in table]
    return table[lead + [c for c in table if c not in lead]]


def collect_probabilities(cfg: TrainConfig) -> None:
    """Concatenates the per-fold probability files of every unit into results/.

    The unit keys and the fold are added as columns, with shared category levels.

    Args:
        cfg: Benchmark configuration.
    """
    runs_root = cfg.work_dir / "runs"
    key_columns = tuple(UNIT_KEYS) + CATEGORY_COLUMNS
    for name in PROB_FILES:
        frames = []
        for path in sorted(runs_root.glob(f"*/*/*/*/fold_*/{name}")):
            keys = _unit_keys(path.parent.parent, runs_root)
            fold = int(path.parent.name.split("_")[1])
            frame = as_categories(pd.read_parquet(path).assign(**keys, fold=fold), key_columns)
            frames.append(frame.astype({"fold": "int8"}))
        if not frames:
            continue
        # Shared category levels keep the concatenation categorical instead of expanding it to strings
        common = {c: pd.CategoricalDtype(sorted(set().union(*(f[c].cat.categories for f in frames)))) for c in key_columns}
        table = _with_lead_columns(pd.concat([f.astype(common) for f in frames], ignore_index=True))
        write_parquet(table, cfg.results_dir / name)
        logger.info(f"{name}: {len(table)} rows from {len(frames)} folds")
        del frames, table


def collect_raw_outputs(cfg: TrainConfig, folds: pd.DataFrame) -> None:
    """Copies the histories, the folds, the window counts and the provenance files into results/.

    Args:
        cfg: Benchmark configuration.
        folds: Fold metrics of every completed fold (with val_subjects).
    """
    runs_root = cfg.work_dir / "runs"
    out_dir = cfg.results_dir
    histories = []
    for run_dir in sorted({p.parent for p in runs_root.glob("*/*/*/*/folds.json")}):
        keys = _unit_keys(run_dir, runs_root)
        for fold_dir in sorted(run_dir.glob("fold_*")):
            if (fold_dir / "history.csv").exists():
                fold = int(fold_dir.name.split("_")[1])
                histories.append(pd.read_csv(fold_dir / "history.csv").assign(**keys, fold=fold))
    if histories:
        _with_lead_columns(pd.concat(histories, ignore_index=True)).to_csv(out_dir / "fold_histories.csv", index=False)

    # Folds are identical for every unit: the subject lists are taken from the first completed fold of each
    first_unit = folds.drop_duplicates("fold").sort_values("fold")
    fold_rows = [{"subject": s, "role": "val", "fold": int(f)} for f, subs in zip(first_unit["fold"], first_unit["val_subjects"]) for s in subs]
    if cfg.scheme == "loso":
        fold_rows += [{"subject": s, "role": "test", "fold": int(f)}
                      for f, subs in zip(first_unit["fold"], first_unit["test_subjects"]) for s in subs]
    else:
        fold_rows += [{"subject": s, "role": "test", "fold": None} for s in cfg.test_subjects]
    table = pd.DataFrame(fold_rows).astype({"fold": "Int64"})
    table.sort_values(["subject", "fold"], kind="stable").to_csv(out_dir / "folds.csv", index=False)

    window_rows = []
    for manifest_path in sorted((cfg.work_dir / "cache").glob("*/*/windows_manifest.json")):
        band, tf_mode = manifest_path.parent.parent.name, manifest_path.parent.name
        for rec, info in _read_json(manifest_path)["recordings"].items():
            missing = info.pop("annotated_channels_missing", [])
            window_rows.append({"band": band, "tf_mode": tf_mode, "recording": rec, **info, "annotated_channels_missing": " ".join(missing)})
    if window_rows:
        pd.DataFrame(window_rows).to_csv(out_dir / "windows.csv", index=False)

    for name in ("config_resolved.yaml", "env.json", "bench.log"):
        if (cfg.work_dir / name).exists():
            shutil.copy2(cfg.work_dir / name, out_dir / name)


def run_report(cfg: TrainConfig) -> pd.DataFrame:
    """Writes the result tables.

    Args:
        cfg: Benchmark configuration.

    Returns:
        The summary table sorted by cv_pr_auc_mean (empty without completed folds).
    """
    runs_root = cfg.work_dir / "runs"
    out_dir = cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = pd.DataFrame([_fold_record(p) for p in sorted(runs_root.glob("*/*/*/*/fold_*/metrics.json"))])
    if folds.empty:
        logger.warning("No completed folds found; nothing to report.")
        return pd.DataFrame()
    for column in COST_COLUMNS:
        folds[column] = pd.to_numeric(folds[column], errors="coerce") if column in folds.columns else float("nan")
    folds.drop(columns=["train_subjects", "val_subjects", "test_subjects"], errors="ignore").to_csv(out_dir / "fold_metrics.csv", index=False)
    collect_raw_outputs(cfg, folds)
    collect_probabilities(cfg)

    summary = folds.groupby(UNIT_KEYS).agg(
        n_folds=("fold", "count"),
        cv_pr_auc_mean=("val_pr_auc", "mean"),
        cv_pr_auc_std=("val_pr_auc", "std"),
        cv_roc_auc_mean=("val_roc_auc", "mean"),
        cv_roc_auc_std=("val_roc_auc", "std"),
        mean_best_epoch=("best_epoch", "mean"),
        mean_epoch_time_s=("mean_epoch_time_s", "mean"),
        mean_train_time_s=("train_time_s", "mean"),
        mean_predict_time_s=("predict_time_s", "mean"),
        gpu_train_peak_mib=("gpu_train_peak_mib", "max"),
        gpu_predict_peak_mib=("gpu_predict_peak_mib", "max"),
    ).reset_index().sort_values("cv_pr_auc_mean", ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    cost_rows = []
    for band_dir in sorted(cfg.scalogram_root.glob("*/*")):
        metas = [_read_json(p) for p in band_dir.glob("*/meta.json")]
        if metas:
            cost_rows.append({
                "band": band_dir.parent.name,
                "tf_mode": band_dir.name,
                "n_recordings": len(metas),
                "cache_time_s": sum(m["cache_time_s"] for m in metas),
                "n_freqs": len(metas[0]["freqs"]),
                "fs": metas[0]["fs"],
            })
    cost = pd.DataFrame(cost_rows)
    if not cost.empty:
        epoch_time = folds.groupby(["band", "tf_mode"])["mean_epoch_time_s"].mean().rename("mean_epoch_time_s").reset_index()
        cost.merge(epoch_time, on=["band", "tf_mode"], how="left").to_csv(out_dir / "cost.csv", index=False)

    columns = UNIT_KEYS + ["n_folds", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "mean_best_epoch"]
    logger.info("Summary (sorted by cv_pr_auc_mean):\n%s", summary[columns].to_string(index=False, float_format="%.4f"))
    return summary
