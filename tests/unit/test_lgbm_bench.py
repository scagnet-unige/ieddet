"""Tests of the configuration and variant naming of the LightGBM trainer (ieddet.training.lgbm)."""
from pathlib import Path
from typing import Any

import pytest

from ieddet.training.lgbm.config import TrainConfig, format_value, variant_name
from ieddet.detectors.lgbm import LGBMDetector

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
CONFIG_FILES: tuple[str, ...] = ("train_lgbm.yaml", "train_lgbm_500.yaml")
INNER_FOLDS = Path("configs/folds_loso_inner4.json")
# Preprocessing of Falach et al. (2024) and of the 500 Hz model, stated in every configuration
FALACH_PREPROCESSING: dict[str, Any] = {
    "target_fs": 1000.0, "band_low": 0.1, "band_hi": 500.0, "feat_list_key": "lgbm_features_falach",
}
PREPROCESSING_500HZ: dict[str, Any] = {
    "target_fs": 500.0, "band_low": 0.1, "band_hi": 500.0, "feat_list_key": "lgbm_features_500hz",
}
N_FEATURES: dict[str, int] = {"lgbm_features_falach": 14, "lgbm_features_500hz": 12}


def _config(file_name: str) -> TrainConfig:
    """Reads a LightGBM training configuration of configs/.

    Args:
        file_name: File name of the configuration.

    Returns:
        The resolved configuration.
    """
    return TrainConfig.from_yaml(CONFIG_DIR / file_name)


def _raw(**overrides: Any) -> dict[str, Any]:
    """Builds a raw benchmark configuration with optional section overrides.

    Args:
        **overrides: Sections replacing those of the default configuration.

    Returns:
        The raw configuration mapping.
    """
    raw = {
        "paths": {"bids_root": "bids", "work_dir": "work"},
        "loso": {"subjects": None, "scored": True, "n_workers": 1},
        "name_prefix": "LGBM_LOSO_negall",
        "base_params": {"prob_threshold": 0.8, "negative_channels": "all"},
        "grid": {"neg_pos_ratio": [0.5, 1, 2.0, 8]},
    }
    raw.update(overrides)
    return raw


def test_format_value_is_folder_safe() -> None:
    """Checks that swept values become folder-safe text."""
    assert format_value(0.5) == "0_5"
    assert format_value(2.0) == "2"
    assert format_value(8) == "8"
    assert format_value("all") == "all"


def test_variant_names() -> None:
    """Checks the variant names of a ratio grid and of several swept keys."""
    cfg = TrainConfig.from_dict(_raw())
    assert list(cfg.variants()) == ["LGBM_LOSO_negall_r0_5", "LGBM_LOSO_negall_r1", "LGBM_LOSO_negall_r2", "LGBM_LOSO_negall_r8"]
    assert variant_name("P", {"neg_pos_ratio": 4, "jitter_s": 0.025}) == "P_r4_jitter_s-0_025"


def test_variant_params_merge_base_and_grid() -> None:
    """Checks that the parameters of a variant merge the base parameters and its swept values."""
    params = TrainConfig.from_dict(_raw()).variant_params("LGBM_LOSO_negall_r0_5")
    assert params == {"prob_threshold": 0.8, "negative_channels": "all", "neg_pos_ratio": 0.5, "model_name": "LGBM_LOSO_negall_r0_5"}


def test_multi_key_grid_is_a_product() -> None:
    """Checks that a grid of several keys is their Cartesian product."""
    cfg = TrainConfig.from_dict(_raw(grid={"neg_pos_ratio": [1, 2], "negative_channels": ["annotated", "all"]}, base_params={}))
    assert len(cfg.variants()) == 4


@pytest.mark.parametrize("section, value, match", [
    ("base_params", {"model_name": "x"}, "assigned by the benchmark"),
    ("base_params", {"checkpoint_dir": "x"}, "assigned by the benchmark"),
    ("base_params", {"neg_ratio": 2}, "not LGBMDetector constructor"),
    ("grid", {"neg_ratio": [2]}, "not LGBMDetector constructor"),
    ("grid", {"neg_pos_ratio": []}, "must not be empty"),
    ("loso", {"n_workers": 0}, "n_workers"),
    ("loso", {"workers": 2}, "Unknown keys"),
])
def test_invalid_configurations_are_rejected(section: str, value: dict, match: str) -> None:
    """Checks that invalid sections are rejected with the expected message."""
    with pytest.raises(ValueError, match=match):
        TrainConfig.from_dict(_raw(**{section: value}))


def test_unknown_top_level_key_is_rejected() -> None:
    """Checks that an unknown top-level key is rejected."""
    with pytest.raises(ValueError, match="Unknown keys"):
        TrainConfig.from_dict(_raw(training={}))


def test_key_in_base_and_grid_is_rejected() -> None:
    """Checks that a key set in both base_params and grid is rejected."""
    with pytest.raises(ValueError, match="both"):
        TrainConfig.from_dict(_raw(base_params={"neg_pos_ratio": 1}))


def test_filtered_variants() -> None:
    """Checks the filtering of variants by name and the refusal of unknown names."""
    cfg = TrainConfig.from_dict(_raw()).filtered(["LGBM_LOSO_negall_r8", "LGBM_LOSO_negall_r0_5"])
    assert list(cfg.variants()) == ["LGBM_LOSO_negall_r8", "LGBM_LOSO_negall_r0_5"]
    assert cfg.variant_params("LGBM_LOSO_negall_r8")["neg_pos_ratio"] == 8
    with pytest.raises(ValueError, match="Unknown variants"):
        TrainConfig.from_dict(_raw()).filtered(["LGBM_LOSO_negall_r3"])
    assert TrainConfig.from_dict(_raw()).filtered(None).variants() == TrainConfig.from_dict(_raw()).variants()


def test_subjects_are_normalized_and_layout() -> None:
    """Checks the normalization of subjects and the work directory layout."""
    cfg = TrainConfig.from_dict(_raw(loso={"subjects": ["01", "sub-02"]}))
    assert cfg.subjects == ("sub-01", "sub-02")
    assert cfg.output_root == Path("work") / "output"
    assert cfg.checkpoint_root == Path("work") / "loso"


def test_empty_grid_gives_one_variant_named_by_the_prefix() -> None:
    """Checks that an empty grid gives one variant named by the prefix."""
    cfg = TrainConfig.from_dict(_raw(grid={}, base_params={"neg_pos_ratio": 1, "negative_channels": "all"}))
    assert list(cfg.variants()) == ["LGBM_LOSO_negall"]
    assert cfg.variant_params("LGBM_LOSO_negall") == {"neg_pos_ratio": 1, "negative_channels": "all", "model_name": "LGBM_LOSO_negall"}


def test_folds_key() -> None:
    """Checks that loso.folds is read as a path, absent by default, and kept in to_dict."""
    assert TrainConfig.from_dict(_raw()).folds_path is None
    cfg = TrainConfig.from_dict(_raw(loso={"folds": "configs/folds_loso_inner4.json"}))
    assert cfg.folds_path == Path("configs/folds_loso_inner4.json")
    assert cfg.to_dict()["loso"]["folds"] == "configs/folds_loso_inner4.json"


@pytest.mark.parametrize("file_name, variants, preprocessing, folds", [
    ("train_lgbm.yaml", ["LGBM_LOSO"], FALACH_PREPROCESSING, INNER_FOLDS),
    ("train_lgbm_500.yaml", ["LGBM_LOSO_500Hz"], PREPROCESSING_500HZ, INNER_FOLDS),
])
def test_configurations_resolve_to_their_variants_and_rates(
    file_name: str, variants: list[str], preprocessing: dict[str, Any], folds: Path | None
) -> None:
    """Checks the variants, the fold file and the preprocessing, stated in base_params, of every configuration."""
    cfg = _config(file_name)
    assert list(cfg.variants()) == variants
    assert cfg.folds_path == folds
    assert {key: cfg.base_params[key] for key in preprocessing} == preprocessing
    for name in variants:
        detector = LGBMDetector(**cfg.variant_params(name))
        assert (detector.target_fs, len(detector.target_features)) == (
            preprocessing["target_fs"], N_FEATURES[preprocessing["feat_list_key"]]
        )


def test_configurations_have_their_own_work_directories() -> None:
    """Checks that the configurations, run concurrently in one session, never share a work directory."""
    work_dirs = [_config(file_name).work_dir for file_name in CONFIG_FILES]
    assert len(set(work_dirs)) == len(CONFIG_FILES)


def test_falach_preprocessing_is_the_detector_default() -> None:
    """Checks that the 1 kHz configurations equal the defaults, hence the runs of scripts/run_lgbm_loso.py."""
    detector = LGBMDetector(model_name="LGBM_default")
    assert {key: getattr(detector, key) for key in FALACH_PREPROCESSING} == FALACH_PREPROCESSING


@pytest.mark.parametrize("file_a, name_a, file_b, name_b, differing", [
    ("train_lgbm_500.yaml", "LGBM_LOSO_500Hz", "train_lgbm.yaml", "LGBM_LOSO", {"target_fs", "feat_list_key"}),
])
def test_configurations_differ_only_where_intended(
    file_a: str, name_a: str, file_b: str, name_b: str, differing: set[str]
) -> None:
    """Checks that two variants share every detector parameter except the intended ones (the model name aside)."""
    params_a = {k: v for k, v in _config(file_a).variant_params(name_a).items() if k != "model_name"}
    params_b = {k: v for k, v in _config(file_b).variant_params(name_b).items() if k != "model_name"}
    assert {key for key in params_a.keys() | params_b.keys() if params_a.get(key) != params_b.get(key)} == differing
