"""Configuration and work directory layout of the LightGBM trainer.

Layout under work_dir:
    config_resolved.yaml, env.json, bench.log
    output/derivatives/<model_name>/          BIDS derivative of every variant (pipeline layout)
    output/detections/<model_name>/           detections, scored outputs, params.json, loso.json
    loso/<model_name>/sub-XX/                 fold checkpoints (booster and fold.json)
    loso/<model_name>/sub-XX/reference/       with loso.folds: the inner calibration subjects scored by the fold
    loso/<model_name>/final/                  with loso.folds: deployment booster, fold.json, reference/
    loso/<model_name>/bench_folds.json        training windows and training time of every fold
    loso/<model_name>/bench_variant.json      wall time and fold statuses of the last run
    results/                                  variants.csv and copies of the provenance files

A variant is one point of the grid: the Cartesian product of the grid lists, merged over
base_params, gives the LGBMDetector constructor kwargs of every variant.
"""
import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ieddet.detectors.base import constructor_params
from ieddet.detectors.lgbm import LGBMDetector

TOP_LEVEL_KEYS: frozenset[str] = frozenset({"paths", "loso", "name_prefix", "base_params", "grid"})
PATH_KEYS: frozenset[str] = frozenset({"bids_root", "work_dir"})
LOSO_KEYS: frozenset[str] = frozenset({"subjects", "scored", "n_workers", "folds"})
# Assigned by the benchmark, never by the configuration
FORBIDDEN_PARAMS: frozenset[str] = frozenset({"model_name", "checkpoint_dir"})
# Short name tokens of swept parameters; other parameters appear as '<key>-<value>'
NAME_TOKENS: dict[str, str] = {"neg_pos_ratio": "r"}


def format_value(value: Any) -> str:
    """Formats a swept value as folder-safe text.

    Args:
        value: Swept value.

    Returns:
        The text with '.' and ':' replaced by '_' (0.5 gives '0_5', 8.0 gives '8').
    """
    text = f"{value:g}" if isinstance(value, float) else str(value)
    return text.replace(".", "_").replace(":", "_")


def variant_name(prefix: str, swept: dict[str, Any]) -> str:
    """Builds the model name of a variant.

    Args:
        prefix: Name prefix of the benchmark.
        swept: Swept values of the variant, in grid order.

    Returns:
        The prefix followed by one token per swept parameter (NAME_TOKENS abbreviations, else
        '<key>-<value>'); the prefix alone for an empty grid.
    """
    tokens = [
        f"{NAME_TOKENS[key]}{format_value(value)}" if key in NAME_TOKENS else f"{key}-{format_value(value)}"
        for key, value in swept.items()
    ]
    return "_".join([prefix, *tokens])


def _check_keys(section: str, given: dict[str, Any], allowed: frozenset[str]) -> None:
    """Refuses unknown keys in a configuration section.

    Args:
        section: Section name used in the message.
        given: Mapping of the section.
        allowed: Allowed keys.

    Raises:
        ValueError: If the section holds unknown keys.
    """
    unknown = sorted(set(given) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in '{section}': {unknown}; allowed: {sorted(allowed)}.")


def _check_params(section: str, params: dict[str, Any]) -> None:
    """Refuses detector parameters that are assigned by the benchmark or not constructor arguments.

    Args:
        section: Section name used in the message.
        params: Parameters of the section.

    Raises:
        ValueError: If the section sets FORBIDDEN_PARAMS or keys that are not LGBMDetector
            constructor arguments.
    """
    forbidden = sorted(set(params) & FORBIDDEN_PARAMS)
    if forbidden:
        raise ValueError(f"'{section}' must not set {forbidden}: they are assigned by the benchmark.")
    unknown = sorted(set(params) - constructor_params(LGBMDetector))
    if unknown:
        raise ValueError(f"'{section}' holds keys that are not LGBMDetector constructor arguments: {unknown}.")


@dataclass(frozen=True)
class TrainConfig:
    """Resolved configuration of the LightGBM benchmark.

    Attributes:
        bids_root: Annotated BIDS dataset.
        work_dir: Work directory (layout in the module docstring).
        name_prefix: Prefix of the variant names.
        base_params: Constructor arguments shared by every variant.
        grid: Swept constructor arguments and their values.
        subjects: Held-out subjects of the LOSO run, or None for every subject.
        scored: Whether the folds run in scored mode.
        n_workers: Number of variants run in parallel processes.
        selected: Variant names selected by filtered, or None for every variant.
        folds_path: Fold file with inner calibration subjects (ieddet.pipelines.loso_run.read_inner_folds),
            or None for folds trained on every other subject.
    """
    bids_root: Path
    work_dir: Path
    name_prefix: str
    base_params: dict[str, Any] = field(default_factory=dict)
    grid: dict[str, list[Any]] = field(default_factory=dict)
    subjects: tuple[str, ...] | None = None
    scored: bool = True
    n_workers: int = 1
    selected: tuple[str, ...] | None = None
    folds_path: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        """Reads a configuration from a YAML file (validated by from_dict).

        Args:
            path: YAML configuration file.

        Returns:
            The resolved configuration.

        Raises:
            ValueError: On unknown keys or parameters.
        """
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        """Builds a configuration from its parsed YAML mapping.

        Args:
            raw: Parsed YAML with the keys paths, name_prefix and optionally loso, base_params and
                grid.

        Returns:
            The resolved configuration.

        Raises:
            ValueError: On unknown keys or parameters, empty grid lists, keys set both in base_params
                and grid, or n_workers below 1.
        """
        _check_keys("top level", raw, TOP_LEVEL_KEYS)
        paths, loso = raw["paths"], raw.get("loso") or {}
        _check_keys("paths", paths, PATH_KEYS)
        _check_keys("loso", loso, LOSO_KEYS)
        base_params = dict(raw.get("base_params") or {})
        grid = {key: list(values) for key, values in (raw.get("grid") or {}).items()}
        _check_params("base_params", base_params)
        _check_params("grid", grid)
        empty = [key for key, values in grid.items() if not values]
        if empty:
            raise ValueError(f"Grid lists must not be empty: {empty}.")
        overlap = sorted(set(base_params) & set(grid))
        if overlap:
            raise ValueError(f"Keys set both in base_params and grid: {overlap}.")
        n_workers = int(loso.get("n_workers", 1))
        if n_workers < 1:
            raise ValueError(f"loso.n_workers must be at least 1, got {n_workers}.")
        subjects = loso.get("subjects")
        return cls(
            bids_root=Path(paths["bids_root"]),
            work_dir=Path(paths["work_dir"]),
            name_prefix=str(raw["name_prefix"]),
            base_params=base_params,
            grid=grid,
            subjects=tuple(s if str(s).startswith("sub-") else f"sub-{s}" for s in subjects) if subjects else None,
            scored=bool(loso.get("scored", True)),
            n_workers=n_workers,
            folds_path=Path(loso["folds"]) if loso.get("folds") else None,
        )

    @property
    def output_root(self) -> Path:
        """Output root of the variants (derivatives/ and detections/ in the pipeline layout)."""
        return self.work_dir / "output"

    @property
    def checkpoint_root(self) -> Path:
        """Folder of the fold boosters and the per-variant bookkeeping files."""
        return self.work_dir / "loso"

    @property
    def results_dir(self) -> Path:
        """Folder of the summary table variants.csv."""
        return self.work_dir / "results"

    def all_variants(self) -> dict[str, dict[str, Any]]:
        """Returns every variant of the grid.

        Returns:
            Mapping from model name to swept values.
        """
        keys = list(self.grid)
        variants: dict[str, dict[str, Any]] = {}
        for values in itertools.product(*(self.grid[key] for key in keys)):
            swept = dict(zip(keys, values))
            variants[variant_name(self.name_prefix, swept)] = swept
        return variants

    def variants(self) -> dict[str, dict[str, Any]]:
        """Returns the variants to run: all of them, or those selected by filtered.

        Returns:
            Mapping from model name to swept values.
        """
        variants = self.all_variants()
        if self.selected is None:
            return variants
        return {name: variants[name] for name in self.selected}

    def variant_params(self, name: str) -> dict[str, Any]:
        """Returns the LGBMDetector constructor kwargs of a variant, model_name included.

        Args:
            name: Variant name.

        Returns:
            base_params merged with the swept values and the model name.
        """
        return {**self.base_params, **self.variants()[name], "model_name": name}

    def filtered(self, names: list[str] | None) -> "TrainConfig":
        """Restricts the configuration to the given variant names.

        Args:
            names: Variant names; None or empty keeps every variant.

        Returns:
            The filtered configuration.

        Raises:
            ValueError: If a name is not a variant of the grid.
        """
        if not names:
            return self
        known = self.all_variants()
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(f"Unknown variants {unknown}; defined: {list(known)}.")
        return replace(self, selected=tuple(dict.fromkeys(names)))

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration in the YAML structure, with the variants it resolves to."""
        return {
            "paths": {"bids_root": self.bids_root.as_posix(), "work_dir": self.work_dir.as_posix()},
            "loso": {
                "subjects": list(self.subjects) if self.subjects else None, "scored": self.scored,
                "n_workers": self.n_workers, "folds": self.folds_path.as_posix() if self.folds_path else None,
            },
            "name_prefix": self.name_prefix,
            "base_params": self.base_params,
            "grid": self.grid,
            "variants": {name: self.variant_params(name) for name in self.variants()},
        }
