"""End-to-end run of the CNN trainer stages on a reduced copy of the annotated subset.

The copy (3 channels per subject, first 30 s) is small enough for CPU inference. The run uses the
leave-one-subject-out configuration (configs/train_cnn.yaml) with one inner
validation subject per fold, and is exported and calibrated as the deployment run.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ieddet.training.cnn.final import final_dir
from ieddet.training.cnn.run import STAGES, run
from ieddet.detectors.cnn import CNNResNetDetector

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow

# Warnings of an operation without a deterministic implementation (PyTorch, cuBLAS)
NONDETERMINISTIC = re.compile(r"deterministic implementation|CUBLAS_WORKSPACE_CONFIG", re.IGNORECASE)


@pytest.fixture(scope="module")
def loso_run(mini_bids: Path, tmp_path_factory: pytest.TempPathFactory):
    """Runs every stage and the final stage of the leave-one-subject-out configuration on the reduced subset.

    config_loso.yaml with one inner validation subject per fold (3 subjects), one epoch on CPU.

    Returns:
        The resolved configuration of the run.
    """
    with open("configs/train_cnn.yaml", "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    work_dir = tmp_path_factory.mktemp("loso_work")
    raw["paths"] = {"bids_root": mini_bids.as_posix(), "work_dir": work_dir.as_posix()}
    raw["split"]["inner_val"]["n_subjects"] = 1
    raw["training"].update(epochs=1, batch_size=8, device="cpu")
    raw["inference"].update(batch_cpu=16)
    path = work_dir / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = run(path, list(STAGES))
    run(path, ["final"])
    return cfg


def test_loso_layout_and_summary(loso_run) -> None:
    """Checks the run layout of every fold and the result tables."""
    cfg = loso_run
    for unit in cfg.units():
        assert (cfg.run_dir(unit) / "folds.json").exists()
        for fold in (1, 2, 3):
            fold_dir = cfg.fold_dir(unit, fold)
            for name in ("model.pth", "metrics.json", "history.csv", "val_probs.parquet", "test_probs.parquet", "predict.json"):
                assert (fold_dir / name).exists(), name

    summary = pd.read_csv(cfg.results_dir / "summary.csv")
    assert summary["n_folds"].eq(3).all()
    # Cost columns: times are recorded on every device, GPU memory only on CUDA (this run is on CPU)
    assert np.isfinite(summary[["mean_train_time_s", "mean_predict_time_s"]]).all().all()
    assert summary[["gpu_train_peak_mib", "gpu_predict_peak_mib"]].isna().all().all()
    folds = pd.read_csv(cfg.results_dir / "fold_metrics.csv")
    assert (folds["predict_time_s"] > 0).all()
    predict = json.loads((cfg.fold_dir(cfg.units()[0], 1) / "predict.json").read_text(encoding="utf-8"))
    assert set(predict["files"]) == {"val_probs.parquet", "test_probs.parquet"}
    assert predict["device"] == "cpu" and predict["gpu_predict_peak_mib"] is None
    for name in ("fold_metrics.csv", "fold_histories.csv", "folds.csv", "windows.csv", "cost.csv",
                 "config_resolved.yaml", "env.json", "bench.log", "val_probs.parquet", "test_probs.parquet"):
        assert (cfg.results_dir / name).exists(), name

def test_loso_folds_and_probabilities(loso_run) -> None:
    """Checks the leave-one-subject-out folds, the probability files of every fold and the fold roles of the report."""
    cfg = loso_run
    unit = cfg.units()[0]
    folds = json.loads((cfg.run_dir(unit) / "folds.json").read_text(encoding="utf-8"))
    subjects = sorted(s for f in folds for s in f["test"])
    assert subjects == ["sub-01", "sub-05", "sub-17"] and len(folds) == 3
    for k, fold in enumerate(folds, start=1):
        assert len(fold["val"]) == 1 and len(fold["train"]) == 1
        assert set(fold["train"]) | set(fold["val"]) | set(fold["test"]) == set(subjects)
        val = pd.read_parquet(cfg.fold_dir(unit, k) / "val_probs.parquet")
        test = pd.read_parquet(cfg.fold_dir(unit, k) / "test_probs.parquet")
        assert set(val["subject"].astype(str)) == set(fold["val"])
        assert set(test["subject"].astype(str)) == set(fold["test"])
        assert val["prob"].dtype == test["prob"].dtype == np.float32
        metrics = json.loads((cfg.fold_dir(unit, k) / "metrics.json").read_text(encoding="utf-8"))
        assert (metrics["test_subjects"], metrics["val_subjects"]) == (fold["test"], fold["val"])

    roles = pd.read_csv(cfg.results_dir / "folds.csv")
    held_out = roles[roles["role"] == "test"].sort_values("fold")
    assert held_out["subject"].tolist() == [f["test"][0] for f in folds] and held_out["fold"].tolist() == [1, 2, 3]
    assert roles[roles["role"] == "val"].groupby("fold")["subject"].apply(list).tolist() == [f["val"] for f in folds]
    assert "test_subjects" not in pd.read_csv(cfg.results_dir / "fold_metrics.csv").columns
    assert pd.read_csv(cfg.results_dir / "summary.csv")["n_folds"].tolist() == [3]
    assert sorted(pd.read_parquet(cfg.results_dir / "test_probs.parquet")["subject"].astype(str).unique()) == subjects


def test_loso_final_model_has_inner_validation(loso_run) -> None:
    """Checks the final stage in mode inner_val: one validation subject, early-stopping metrics, its probabilities."""
    cfg = loso_run
    unit = cfg.units()[0]
    out_dir = final_dir(cfg, unit)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "inner_val" and metrics["fold"] == 0 and metrics["best_epoch"] == 1
    assert len(metrics["val_subjects"]) == 1 and len(metrics["train_subjects"]) == 2
    assert not set(metrics["val_subjects"]) & set(metrics["train_subjects"])
    val = pd.read_parquet(out_dir / "val_probs.parquet")
    assert set(val["subject"].astype(str)) == set(metrics["val_subjects"]) and val["prob"].between(0.0, 1.0).all()
    detector = CNNResNetDetector(model_name="final", checkpoint_dir=out_dir, tf_mode="cwt", cwt_nv=4, norm_mode=unit.norm_mode, device="cpu")
    assert Path(detector.weights_path) == out_dir / "model.pth"


def test_loso_export_and_calibration(loso_run, mini_bids: Path, tmp_path: Path) -> None:
    """Checks the local export of the leave-one-subject-out run: raw run, per-model transforms, calibrated run, evaluation.

    Every subject is exported from the model of its fold; the transform of each model is fitted on its inner
    validation subject only; the calibrated run keeps the candidates of the raw run with mapped scores and loads
    through the evaluation with the threshold grid of the detection-rate scale.
    """
    from ieddet.ensemble import transform as rate
    from ieddet.evaluation import evaluate
    from ieddet.training.cnn import export as bench
    from ieddet.utils.bids import recording_inventory
    from ieddet.utils.io import read_params

    results = bench.load_bench_results(loso_run.work_dir)
    assert results.scheme == "loso" and results.n_folds == 3
    unit = results.unit("1-100Hz/cwt_nv4/channel_minmax/bce")
    folds = results.loso_folds()
    signals = bench.preprocessed_signals(mini_bids, unit.band, apply_notch=True)
    inventory = recording_inventory(mini_bids)
    out = tmp_path / "output"

    assert len(bench.export_loso_unit(results, unit, signals, out, "CNN_LOSO", prob_threshold=0.5)) == 3
    params = read_params(out / "detections" / "CNN_LOSO")
    assert params["cv_scheme"] == "loso3_inner1" and params["test_subjects"] == []
    assert {s: p["inner_val"] for s, p in params["loso_folds"].items()} == {r["test"][0]: r["val"] for r in folds.values()}

    transforms = bench.loso_rate_transforms(results, unit, signals, inventory, cache_dir=tmp_path / "cache")
    minutes = rate.channel_minutes_by_subject(inventory)
    candidates = bench.cached_scored_events(results, unit, "val", signals, tmp_path / "cache")
    for fold, roles in folds.items():
        transform = transforms[roles["test"][0]]
        assert transform.channel_minutes == pytest.approx(float(minutes[roles["val"]].sum()))
        reference = candidates[(candidates["fold"] == fold) & candidates["subject"].isin(roles["val"])]
        assert transform.scores.size == len(reference) and set(reference["subject"]) <= set(roles["val"])

    z0 = rate.common_floor(transforms)
    bench.export_loso_rate_run(results, transforms, out, "CNN_LOSO", "CNN_LOSO_z", threshold=max(0.0, z0))
    raw, _ = evaluate.load_model_input(out / "detections" / "CNN_LOSO", inventory, evaluate.EvalConfig())
    calibrated, _ = evaluate.load_model_input(out / "detections" / "CNN_LOSO_z", inventory, evaluate.EvalConfig())
    keys = ["recording", "channel", "onset"]
    pd.testing.assert_frame_equal(raw.scored[keys].reset_index(drop=True), calibrated.scored[keys].reset_index(drop=True))
    for subject, rows in raw.scored.groupby("subject"):
        expected = np.maximum(transforms[subject](rows["prob"].to_numpy()), z0)
        np.testing.assert_allclose(calibrated.scored.loc[rows.index, "prob"].to_numpy(), expected)
    assert calibrated.params["scoring"]["score_name"] == rate.RATE_SCORE_NAME and calibrated.test_subjects == []
    np.testing.assert_allclose(np.diff(calibrated.thresholds), 0.02, atol=1e-6)
    assert calibrated.epoch_scores is not None and len(calibrated.epoch_scores) == len(raw.epoch_scores)

    final = bench.final_rate_transform(results, unit, signals, inventory)
    assert final.channel_minutes == pytest.approx(float(minutes[results.final_metrics(unit)["val_subjects"]].sum()))

def test_rerun_skips_completed_outputs(loso_run) -> None:
    """Checks that a rerun rewrites no cache, fold or probability file."""
    cfg = loso_run
    tracked = (sorted(cfg.work_dir.glob("runs/**/*.json")) + sorted(cfg.work_dir.glob("runs/**/*_probs.parquet"))
               + sorted(cfg.work_dir.glob("cache/**/spec.npy")))
    before = {p: p.stat().st_mtime_ns for p in tracked}
    run(cfg.work_dir / "config.yaml", list(STAGES))
    assert {p: p.stat().st_mtime_ns for p in tracked} == before

def _masked_config(loso_run, directory: Path, mask_channels: list[str]) -> Path:
    """Writes a copy of the bench configuration sharing the scalogram cache, with a mask listing sub-05 only.

    Args:
        loso_run: Configuration of the reference run.
        directory: Folder of the new configuration and work directory.
        mask_channels: Channels of sub-05 kept by the mask.

    Returns:
        Path of the configuration.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mask_path = directory / "mask.tsv"
    pd.DataFrame({
        "recording": "sub-05_task-sleep", "subject": "sub-05", "channel": mask_channels, "institution": "test", "reason": "annotated",
    }).to_csv(mask_path, sep="\t", index=False)
    with open(loso_run.work_dir / "config.yaml", "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["paths"].update(work_dir=(directory / "work").as_posix(), cache_root=(loso_run.work_dir / "cache").as_posix())
    raw["windows"]["channel_mask"] = mask_path.as_posix()
    path = directory / "config.yaml"
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    return path


def test_channel_mask_windows_share_the_cache(loso_run, tmp_path: Path) -> None:
    """Checks that a masked window set reuses the cache and changes only the windows of the listed recording.

    A rerun with another mask in the same work directory is refused.
    """
    band = loso_run.bands[0]
    windows_path = loso_run.windows_dir(band, "cwt_nv4") / "windows.npz"
    sub05 = next(m for m in loso_run.cache_dir(band, "cwt_nv4").glob("sub-05*/meta.json"))
    ch_names = json.loads(sub05.read_text(encoding="utf-8"))["ch_names"]
    plain = np.load(windows_path)
    # Exclude an annotated channel of sub-05 (one with positive windows)
    positive_channels = sorted(set(plain["channel_idx"][(plain["label"] == 1) & (plain["subject"] == "sub-05")].tolist()))
    excluded = positive_channels[0]
    kept = [ch for i, ch in enumerate(ch_names) if i != excluded]

    cfg = run(_masked_config(loso_run, tmp_path / "mask_a", kept), ["cache"], tf_modes=["cwt_nv4"])
    assert not list(cfg.work_dir.rglob("spec.npy"))
    assert cfg.cache_dir(band, "cwt_nv4") == loso_run.cache_dir(band, "cwt_nv4")
    masked = np.load(cfg.windows_dir(band, "cwt_nv4") / "windows.npz")
    manifest = json.loads((cfg.windows_dir(band, "cwt_nv4") / "windows_manifest.json").read_text(encoding="utf-8"))
    assert manifest["channel_mask_sha256"] and manifest["recordings"][sub05.parent.name]["n_negative_channels"] == len(kept)

    in_sub05 = masked["subject"] == "sub-05"
    assert in_sub05.any() and excluded not in set(masked["channel_idx"][in_sub05].tolist())
    for key in ("x", "label", "recording", "channel_idx", "center_s"):
        np.testing.assert_array_equal(masked[key][~in_sub05], plain[key][plain["subject"] != "sub-05"])

    with pytest.raises(ValueError, match="new work_dir"):
        other = _masked_config(loso_run, tmp_path / "mask_b", ch_names)
        raw = yaml.safe_load(other.read_text(encoding="utf-8"))
        raw["paths"]["work_dir"] = cfg.work_dir.as_posix()
        other.write_text(yaml.safe_dump(raw), encoding="utf-8")
        run(other, ["cache"], tf_modes=["cwt_nv4"])


def test_window_set_of_other_settings_is_refused(loso_run, tmp_path: Path) -> None:
    """Checks that an existing window set built with other window settings is refused."""
    raw = yaml.safe_load((loso_run.work_dir / "config.yaml").read_text(encoding="utf-8"))
    raw["windows"]["window_s"] = 1.0
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="window settings"):
        run(path, ["cache"], tf_modes=["cwt_nv4"])


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (the server GPU)")),
])
def test_loso_training_is_deterministic(device: str, loso_run, mini_bids: Path, tmp_path: Path) -> None:
    """Checks that two runs of the leave-one-subject-out configuration give identical fold and deployment models.

    Both runs train every fold and the deployment model for two epochs on the device and predict; the weights and
    probabilities must be identical and no operation without a deterministic implementation may be reported. On the
    server the CUDA case checks the GPU before the run.
    """
    raw = yaml.safe_load(Path("configs/train_cnn.yaml").read_text(encoding="utf-8"))
    raw["split"]["inner_val"]["n_subjects"] = 1
    raw["training"].update(epochs=2, batch_size=8, device=device)
    raw["inference"].update(batch_cpu=16)
    runs = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name in ("first", "second"):
            raw["paths"] = {"bids_root": mini_bids.as_posix(), "work_dir": (tmp_path / name).as_posix(),
                            "cache_root": (loso_run.work_dir / "cache").as_posix()}
            path = tmp_path / f"{name}.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            runs.append(run(path, [*STAGES, "final"]))
    reported = [str(w.message) for w in caught if NONDETERMINISTIC.search(str(w.message))]
    assert not reported, reported

    unit = runs[0].units()[0]
    for first, second in zip(*([cfg.fold_dir(unit, k) for k in (1, 2, 3)] + [final_dir(cfg, unit)] for cfg in runs)):
        weights = [torch.load(folder / "model.pth", map_location="cpu", weights_only=True) for folder in (first, second)]
        assert weights[0].keys() == weights[1].keys()
        assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0]), first.name
        for name in ("val_probs.parquet", "test_probs.parquet"):
            if (first / name).exists():
                pd.testing.assert_frame_equal(pd.read_parquet(first / name), pd.read_parquet(second / name))
        metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["deterministic"] is True and metrics["device"] == device
        assert (metrics["gpu_train_peak_mib"] is None) == (device == "cpu")
