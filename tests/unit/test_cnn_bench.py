"""Tests of the cnn_bench configuration, folds (K-fold and leave-one-subject-out), window cropping, final epochs and
experiment configurations.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ieddet.training.cnn.cache import make_detector
from ieddet.training.cnn.config import TrainConfig, base_tf_mode
from ieddet.training.cnn.data import WindowSet, crop_batch
from ieddet.training.cnn.final import final_epochs
from ieddet.training.cnn.train import build_folds, check_held_out, gpu_memory_mib, positive_counts, reset_gpu_peak
from ieddet.training.folds import inner_validation_split, make_folds, make_loso_folds

LOSO_CONFIG = Path("configs/train_cnn.yaml")


def _grid_raw() -> dict:
    """Builds a K-fold grid of 36 units on the settings of config_loso.yaml.

    Three TF variants (cwt, superlets, cwt_nv8), four normalizations and three losses; five folds
    with three test subjects, standard (non-deterministic) training and the final stage on every
    subject.

    Returns:
        The raw configuration mapping.
    """
    raw = yaml.safe_load(LOSO_CONFIG.read_text(encoding="utf-8"))
    raw["split"] = {"test_subjects": ["sub-10", "sub-13", "sub-14"], "n_folds": 5, "seed": 42}
    raw["grid"] = {"bands": [{"fmin": 1.0, "fmax": 100.0}], "tf_modes": ["cwt", "superlets", "cwt_nv8"],
                   "norm_modes": ["legacy", "channel_minmax", "subject_zscore", "none"], "losses": ["bce", "tversky", "soft_sens"]}
    raw["tf_params"] = {"cwt": {}, "superlets": {"n_bins": 50, "superlet_c1": 3, "superlet_ord": [1, 10]},
                        "cwt_nv8": {"base": "cwt", "nv": 8}}
    raw["loss_params"] = {"bce": {}, "focal": {"alpha": 0.5, "gamma": 2.0}, "tversky": {"alpha": 0.3, "beta": 0.7},
                          "soft_sens": {"fpr_weight": 1.0, "fnr_weight": 2.0}}
    raw["training"].pop("deterministic")
    raw.pop("final")
    return raw


def test_default_config_grid() -> None:
    """Checks the size of the default grid and its filtering."""
    cfg = TrainConfig.from_dict(_grid_raw())
    assert len(cfg.units()) == 3 * 4 * 3
    narrowed = cfg.filtered(tf_modes=["superlets"], losses=["bce"])
    assert [u.id for u in narrowed.units()][:1] == ["1-100Hz/superlets/legacy/bce"]
    assert len(narrowed.units()) == 4


def test_tf_variants_resolve_to_their_technique() -> None:
    """Checks that TF variants resolve to their technique and parameters."""
    cfg = TrainConfig.from_dict(_grid_raw())
    assert [base_tf_mode(cfg.tf_params, m) for m in cfg.tf_modes] == ["cwt", "superlets", "cwt"]
    assert base_tf_mode({}, "superlets") == "superlets"

    band = cfg.bands[0]
    variant = make_detector(cfg, band, "cwt_nv8")
    assert (variant.tf_mode, variant.cwt_nv) == ("cwt", 8)
    assert make_detector(cfg, band, "cwt").cwt_nv == 32


def _raw_config(tf_modes: list[str], tf_params: dict | None = None, inference: dict | None = None) -> dict:
    """Builds a minimal raw bench configuration.

    Args:
        tf_modes: TF variants of the grid.
        tf_params: Technique parameters per variant.
        inference: Inference section.

    Returns:
        The raw configuration mapping.
    """
    return {"paths": {"bids_root": ".", "work_dir": "."}, "split": {"test_subjects": []},
            "grid": {"bands": [{"fmin": 1, "fmax": 100}], "tf_modes": tf_modes, "norm_modes": ["none"], "losses": ["bce"]},
            "tf_params": tf_params or {}, "inference": inference or {}}


def test_config_rejects_unknown_values() -> None:
    """Checks that unknown losses, techniques and technique parameters are refused."""
    cfg = TrainConfig.from_dict(_grid_raw())
    with pytest.raises(ValueError):
        cfg.filtered(losses=["dice"])
    with pytest.raises(ValueError):
        TrainConfig.from_dict(_raw_config(["stft"]))
    with pytest.raises(ValueError):
        TrainConfig.from_dict(_raw_config(["cwt_x"], {"cwt_x": {"base": "stft"}}))
    with pytest.raises(ValueError):
        TrainConfig.from_dict(_raw_config(["superlets"], {"superlets": {"nv": 8}}))
    with pytest.raises(ValueError):
        TrainConfig.from_dict(_raw_config(["cwt"], {"cwt": {"n_bins": 50}}))


@pytest.mark.parametrize("key", ["threshold_grid", "match_tolerance_s", "nms_min_distance_s", "epoch_s", "batch_size"])
def test_config_rejects_removed_inference_keys(key: str) -> None:
    """Checks that each removed inference key is refused."""
    with pytest.raises(ValueError, match=f"inference.{key}"):
        TrainConfig.from_dict(_raw_config(["cwt"], inference={key: 1}))


def test_config_accepts_current_inference_keys() -> None:
    """Checks that the current inference keys are read."""
    cfg = TrainConfig.from_dict(_raw_config(["cwt"], inference={"overlap": 0.5, "batch_cpu": 8, "batch_gpu": 16}))
    assert (cfg.overlap, cfg.infer_batch_cpu, cfg.infer_batch_gpu) == (0.5, 8, 16)


def test_folds_are_subject_wise_and_exclude_test() -> None:
    """Checks that folds are subject-wise, exclude the test subjects and are seeded."""
    subjects = [f"sub-{i:02d}" for i in range(1, 13)] * 3
    folds = make_folds(subjects, ("sub-01", "sub-02"), n_folds=5, seed=0)
    val_sets = [set(f["val"]) for f in folds]
    assert set().union(*val_sets) == {f"sub-{i:02d}" for i in range(3, 13)}
    assert sum(len(v) for v in val_sets) == 10
    for fold in folds:
        assert not set(fold["train"]) & set(fold["val"])
        assert not {"sub-01", "sub-02"} & (set(fold["train"]) | set(fold["val"]))
    assert folds == make_folds(subjects, ("sub-01", "sub-02"), n_folds=5, seed=0)


def test_gpu_memory_is_empty_off_cuda() -> None:
    """Checks that the GPU memory record is empty on CPU and that resetting it does nothing there."""
    device = torch.device("cpu")
    reset_gpu_peak(device)
    assert gpu_memory_mib(device) == {"allocated": None, "peak": None, "reserved_peak": None}


def test_crop_batch_center_and_random() -> None:
    """Checks the central and random crops of crop_batch."""
    x = torch.arange(2 * 3 * 10, dtype=torch.float32).reshape(2, 3, 10)
    center = crop_batch(x, crop_len=6, random_offset=False)
    assert center.shape == (2, 1, 3, 6)
    torch.testing.assert_close(center[:, 0], x[:, :, 2:8])

    generator = torch.Generator().manual_seed(0)
    shifted = crop_batch(x, crop_len=6, random_offset=True, generator=generator)
    for b in range(2):
        start = int(shifted[b, 0, 0, 0] - x[b, 0, 0])
        assert 0 <= start <= 4
        torch.testing.assert_close(shifted[b, 0], x[b, :, start:start + 6])


def test_final_epochs_fixed_or_median_of_folds(tmp_path: Path) -> None:
    """Checks that final epochs are the median best epoch of the folds or the fixed value."""
    raw = _raw_config(["cwt"])
    raw["paths"]["work_dir"] = tmp_path.as_posix()
    raw["split"]["n_folds"] = 3
    cfg = TrainConfig.from_dict(raw)
    unit = cfg.units()[0]
    assert cfg.final_epochs == "auto"
    with pytest.raises(FileNotFoundError, match="train stage"):
        final_epochs(cfg, unit)
    for fold, best in zip((1, 2, 3), (4, 9, 6)):
        cfg.fold_dir(unit, fold).mkdir(parents=True)
        (cfg.fold_dir(unit, fold) / "metrics.json").write_text(json.dumps({"best_epoch": best}), encoding="utf-8")
    assert final_epochs(cfg, unit) == 6
    assert final_epochs(TrainConfig.from_dict({**raw, "final": {"epochs": 3}}), unit) == 3


@pytest.mark.parametrize("epochs", [0, -2, "median"])
def test_config_rejects_invalid_final_epochs(epochs) -> None:
    """Checks that invalid final.epochs values are refused."""
    with pytest.raises(ValueError):
        TrainConfig.from_dict({**_raw_config(["cwt"]), "final": {"epochs": epochs}})


def test_default_cache_layout_is_unchanged(tmp_path: Path) -> None:
    """Checks the default cache and window layout without cache_root."""
    raw = _raw_config(["cwt"])
    raw["paths"]["work_dir"] = tmp_path.as_posix()
    cfg = TrainConfig.from_dict(raw)
    band = cfg.bands[0]
    assert cfg.cache_root is None and cfg.channel_mask is None
    assert cfg.cache_dir(band, "cwt") == cfg.windows_dir(band, "cwt") == tmp_path / "cache" / "1-100Hz" / "cwt"
    assert cfg.scalogram_root == tmp_path / "cache"


def test_cache_root_and_channel_mask_keys(tmp_path: Path) -> None:
    """Checks cache_root, channel_mask, their YAML round trip and the refusal of a missing mask."""
    mask = tmp_path / "mask.tsv"
    mask.write_text("recording\tsubject\tchannel\tinstitution\treason\n", encoding="utf-8")
    raw = _raw_config(["cwt"])
    raw["paths"].update(work_dir=(tmp_path / "work").as_posix(), cache_root=(tmp_path / "shared").as_posix())
    raw["windows"] = {"channel_mask": mask.as_posix()}
    cfg = TrainConfig.from_dict(raw)
    band = cfg.bands[0]
    assert cfg.cache_dir(band, "cwt") == tmp_path / "shared" / "1-100Hz" / "cwt"
    assert cfg.windows_dir(band, "cwt") == tmp_path / "work" / "cache" / "1-100Hz" / "cwt"
    assert cfg.scalogram_root == tmp_path / "shared"

    # The resolved configuration is plain YAML and loads back to the same paths
    data = yaml.safe_load(yaml.safe_dump(cfg.to_dict()))
    assert (data["cache_root"], data["channel_mask"]) == ((tmp_path / "shared").as_posix(), mask.as_posix())

    raw["windows"] = {"channel_mask": (tmp_path / "absent.tsv").as_posix()}
    with pytest.raises(ValueError, match="channel_mask"):
        TrainConfig.from_dict(raw)


def test_deterministic_key() -> None:
    """Checks that training.deterministic defaults to false, is written to the resolved configuration and must be a boolean."""
    raw = _grid_raw()
    assert TrainConfig.from_dict(raw).deterministic is False
    raw["training"]["deterministic"] = True
    cfg = TrainConfig.from_dict(raw)
    assert cfg.deterministic is True and cfg.to_dict()["deterministic"] is True
    raw["training"]["deterministic"] = "yes"
    with pytest.raises(ValueError, match="deterministic"):
        TrainConfig.from_dict(raw)


def test_deterministic_model_matches_the_standard_network() -> None:
    """Checks that the deterministic pooling gives the outputs of the standard network with the same weights."""
    from ieddet.training.cnn.train import SpatialMean, build_model

    torch.manual_seed(0)
    standard = build_model(TrainConfig.from_dict(_grid_raw())).eval()
    deterministic = build_model(TrainConfig.from_yaml(LOSO_CONFIG)).eval()
    assert isinstance(deterministic.avgpool, SpatialMean) and not isinstance(standard.avgpool, SpatialMean)
    deterministic.load_state_dict(standard.state_dict())
    # 13 rows: a small scalogram (cwt with 2 voices per octave)
    x = torch.randn(4, 1, 13, 125)
    with torch.no_grad():
        torch.testing.assert_close(deterministic(x), standard(x))


def test_loso_config_trains_the_deployed_unit() -> None:
    """Checks that the leave-one-subject-out configuration trains the 1-100 Hz cwt_nv4 unit of the deployed CNN."""
    cfg = TrainConfig.from_yaml(LOSO_CONFIG)
    assert [u.id for u in cfg.units()] == ["1-100Hz/cwt_nv4/channel_minmax/bce"]
    assert (cfg.window_s, cfg.overlap, cfg.deterministic) == (0.5, 0.6, True)
    assert (cfg.scheme, cfg.test_subjects, cfg.inner_val_subjects, cfg.inner_stratify) == ("loso", (), 4, "event_count")
    assert cfg.final_mode == "inner_val" and cfg.channel_mask is None
    assert cfg.work_dir == Path("data/running/cnn_bench_loso")
    assert cfg.prob_dtype == "float32"
    data = yaml.safe_load(yaml.safe_dump(cfg.to_dict()))
    assert (data["scheme"], data["inner_val_subjects"], data["inner_seed"], data["final_mode"]) == ("loso", 4, 0, "inner_val")


def test_scheme_defaults_keep_the_kfold_runs() -> None:
    """Checks that configurations without the new keys keep the K-fold scheme and the final stage on every subject."""
    cfg = TrainConfig.from_dict(_grid_raw())
    assert (cfg.scheme, cfg.final_mode) == ("kfold", "all_subjects")


@pytest.mark.parametrize("split, final", [
    ({"scheme": "loso", "test_subjects": ["sub-01"]}, {}),
    ({"scheme": "groups"}, {}),
    ({"scheme": "loso", "inner_val": {"n_subjects": 0}}, {}),
    ({"scheme": "loso", "inner_val": {"stratify": "duration"}}, {}),
    ({"n_folds": 1}, {}),
    ({}, {"mode": "ensemble"}),
])
def test_config_rejects_invalid_schemes(split: dict, final: dict) -> None:
    """Checks that invalid schemes, inner validation settings and final modes are refused."""
    raw = _raw_config(["cwt"])
    raw["split"] = {**raw["split"], **split}
    raw["final"] = final
    with pytest.raises(ValueError):
        TrainConfig.from_dict(raw)


def test_config_rejects_unknown_probability_types() -> None:
    """Checks that only float16 and float32 probabilities are accepted."""
    with pytest.raises(ValueError, match="prob_dtype"):
        TrainConfig.from_dict(_raw_config(["cwt"], inference={"prob_dtype": "float64"}))


def test_loso_scheme_ignores_n_folds() -> None:
    """Checks that the leave-one-subject-out scheme does not read n_folds."""
    raw = _raw_config(["cwt"])
    raw["split"] = {"scheme": "loso", "n_folds": 1}
    assert TrainConfig.from_dict(raw).scheme == "loso"


def _counts(n: int) -> dict[str, int]:
    """Builds distinct positive window counts for n subjects, decreasing with the subject number.

    Args:
        n: Number of subjects.

    Returns:
        Mapping from subject to count.
    """
    return {f"sub-{i:02d}": 10 * (n - i) + 5 for i in range(1, n + 1)}


def test_inner_validation_split_draws_one_subject_per_stratum() -> None:
    """Checks the strata of the inner validation draw, its seeding and its limits."""
    counts = _counts(24)
    ordered = sorted(counts, key=counts.get)
    split = inner_validation_split(list(counts), counts, n_inner=4, seed=3)
    assert len(split["val"]) == 4 and len(split["train"]) == 20
    assert not set(split["val"]) & set(split["train"])
    assert sorted(ordered.index(s) // 6 for s in split["val"]) == [0, 1, 2, 3]
    assert split == inner_validation_split(list(counts), counts, n_inner=4, seed=3)
    draws = {tuple(inner_validation_split(list(counts), counts, n_inner=4, seed=s)["val"]) for s in range(10)}
    assert len(draws) > 1
    # Subjects without windows count zero and fall in the lowest stratum
    split = inner_validation_split(["sub-a", "sub-b", "sub-c", "sub-d"], {"sub-c": 5, "sub-d": 9}, n_inner=2, seed=0)
    assert len(set(split["val"]) & {"sub-a", "sub-b"}) == 1 and len(set(split["val"]) & {"sub-c", "sub-d"}) == 1
    with pytest.raises(ValueError):
        inner_validation_split(["sub-01", "sub-02"], counts, n_inner=2, seed=0)
    with pytest.raises(ValueError):
        inner_validation_split(["sub-01", "sub-02"], counts, n_inner=0, seed=0)


def test_loso_folds_hold_out_every_subject_once() -> None:
    """Checks that the leave-one-subject-out folds hold every subject out once with disjoint stratified inner splits."""
    counts = _counts(25)
    subjects = sorted(counts) * 2
    folds = make_loso_folds(subjects, counts, n_inner=4, inner_seed=0)
    assert [f["test"] for f in folds] == [[s] for s in sorted(counts)]
    for k, fold in enumerate(folds, start=1):
        held_out = fold["test"][0]
        assert len(fold["val"]) == 4 and len(fold["train"]) == 20
        assert not set(fold["train"]) & set(fold["val"]) and held_out not in fold["train"] + fold["val"]
        assert set(fold["train"]) | set(fold["val"]) | {held_out} == set(counts)
        assert fold == {**inner_validation_split([s for s in counts if s != held_out], counts, 4, k), "test": [held_out]}
        check_held_out(fold)
    assert folds == make_loso_folds(subjects, counts, n_inner=4, inner_seed=0)
    assert folds != make_loso_folds(subjects, counts, n_inner=4, inner_seed=100)


def test_check_held_out_refuses_a_leaking_fold() -> None:
    """Checks that a fold training or validating on its held-out subject is refused, and K folds pass."""
    with pytest.raises(RuntimeError, match="sub-03"):
        check_held_out({"train": ["sub-01", "sub-03"], "val": ["sub-02"], "test": ["sub-03"]})
    with pytest.raises(RuntimeError, match="sub-02"):
        check_held_out({"train": ["sub-01"], "val": ["sub-02"], "test": ["sub-02"]})
    check_held_out({"train": ["sub-01"], "val": ["sub-02"]})


def test_positive_counts_and_fold_building() -> None:
    """Checks the positive window counts and the folds built for each scheme."""
    subject = np.array(["sub-01"] * 3 + ["sub-02"] * 4 + ["sub-03"] * 2 + ["sub-04"] * 2 + ["sub-05"] * 2 + ["sub-06"] * 2)
    label = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1], dtype=np.float32)
    n = len(label)
    windows = WindowSet(x=np.zeros((n, 2, 4), dtype=np.float16), label=label, recording=subject.copy(), subject=subject,
                        channel_idx=np.zeros(n, dtype=np.int32), center_s=np.zeros(n))
    assert positive_counts(windows) == {"sub-01": 2, "sub-02": 1, "sub-04": 2, "sub-05": 1, "sub-06": 2}
    cfg = TrainConfig.from_dict({**_raw_config(["cwt"]), "split": {"test_subjects": ["sub-06"], "n_folds": 2}})
    assert build_folds(cfg, windows, sorted(set(subject))) == make_folds(list(subject), ("sub-06",), 2, cfg.seed)
    loso = TrainConfig.from_dict({**_raw_config(["cwt"]), "split": {"scheme": "loso", "inner_val": {"n_subjects": 1}}})
    folds = build_folds(loso, windows, sorted(set(subject)))
    assert [f["test"] for f in folds] == [[s] for s in sorted(set(subject))]
    assert all(len(f["val"]) == 1 and len(f["train"]) == 4 for f in folds)


def test_final_epochs_of_loso_folds(tmp_path: Path) -> None:
    """Checks that the final epochs of the leave-one-subject-out scheme are read over the folds of folds.json."""
    raw = _raw_config(["cwt"])
    raw["paths"]["work_dir"] = tmp_path.as_posix()
    raw["split"] = {"scheme": "loso"}
    cfg = TrainConfig.from_dict(raw)
    unit = cfg.units()[0]
    with pytest.raises(FileNotFoundError, match="train stage"):
        final_epochs(cfg, unit)
    folds = [{"train": [], "val": [], "test": [f"sub-{k}"]} for k in range(1, 8)]
    cfg.run_dir(unit).mkdir(parents=True)
    (cfg.run_dir(unit) / "folds.json").write_text(json.dumps(folds), encoding="utf-8")
    for fold, best in enumerate((3, 3, 4, 8, 2, 7, 5), start=1):
        cfg.fold_dir(unit, fold).mkdir(parents=True)
        (cfg.fold_dir(unit, fold) / "metrics.json").write_text(json.dumps({"best_epoch": best}), encoding="utf-8")
    assert final_epochs(cfg, unit) == 4
