"""Training configuration of the CNN and work directory layout.

A configuration trains one unit: one frequency band, time-frequency variant, normalization mode
and loss (configs/train_cnn.yaml, the deployed unit 1-100Hz/cwt_nv4/channel_minmax/bce). The keys
of the 'grid' block take lists, so a configuration may name several units, each trained and
stored independently under runs/<unit>/; the shipped configuration names one.

Layout under work_dir:
    config_resolved.yaml, env.json, bench.log
    cache/<band>/<tf_mode>/<recording>/      spec.npy, signal.npy, meta.json, affine.json
                                             (scalogram cache; under paths.cache_root instead
                                             when set)
    cache/<band>/<tf_mode>/windows.npz       training and evaluation windows, with
                                             windows_manifest.json (always under work_dir)
    runs/<band>/<tf_mode>/<norm>/<loss>/     folds.json
    runs/<band>/<tf_mode>/<norm>/<loss>/fold_<k>/   model.pth, history.csv, metrics.json,
                                             val_probs.parquet, test_probs.parquet
    runs/<band>/<tf_mode>/<norm>/<loss>/final/      model.pth, history.csv, metrics.json
                                             (final stage; val_probs.parquet in mode inner_val)
    results/                                 aggregated tables and probabilities

split.scheme selects the folds. 'kfold' (default): subject-wise K folds over the subjects outside
split.test_subjects; the validation fold of a model drives its early stopping and learning-rate
schedule and gives the out-of-fold scores, and every fold model scores the test subjects.
'loso': one fold per subject, without test subjects. The held-out subject of fold k is scored by
its model only (test_probs); split.inner_val.n_subjects of the remaining subjects, one per stratum
of their positive window counts (split.inner_val.stratify 'event_count', drawn with seed
split.inner_seed + k), are the validation subjects of the fold (val_probs), and the others train.

<tf_mode> is a grid variant name. tf_params.<variant> may set 'base' (cwt or superlets) plus the
technique parameters; without 'base', the variant name is the technique.

paths.cache_root shares the scalogram cache of another work directory (e.g. that of the full
grid run): the scalograms depend only on the dataset, band and TF settings, while the window set
depends on the window settings and the channel mask and stays under work_dir.
windows.channel_mask (TSV of ieddet.utils.channel_mask.load_channel_mask) restricts the positive
and negative training windows of the recordings it lists to their mask channels.
"""
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ieddet.detectors.cnn_losses import LOSS_CLASSES
# The unit types are defined in ieddet.utils.cnn_unit (standard library only), which ieddet.training.cnn.export
# reads without importing the trainer; they are re-exported here for the modules of the trainer
from ieddet.utils.cnn_unit import Band, Unit, base_tf_mode
from ieddet.utils.paths import resolve_repo_path
from ieddet.utils.scalogram_norm import NORM_MODES

if TYPE_CHECKING:
    import torch

TF_MODES: tuple[str, ...] = ("cwt", "superlets")
TF_TECHNIQUE_PARAMS: dict[str, frozenset[str]] = {
    "cwt": frozenset({"nv"}),
    "superlets": frozenset({"n_bins", "superlet_c1", "superlet_ord"}),
}
NEGATIVE_EXCLUSION_MODES: tuple[str, ...] = ("channel", "recording")
SPLIT_SCHEMES: tuple[str, ...] = ("kfold", "loso")
INNER_STRATIFY_MODES: tuple[str, ...] = ("event_count",)
# Final stage: every subject without validation, or a fold without held-out subject (inner validation)
FINAL_MODES: tuple[str, ...] = ("all_subjects", "inner_val")
# Storage type of the window probabilities: float16 (runs before 2026-10-24; 21 levels above 0.99, 1.0 from a logit of
# about 7.6) or float32 (resolves the confident tail up to a logit of about 16.6)
PROB_DTYPES: tuple[str, ...] = ("float16", "float32")
# Inference keys of earlier versions, rejected at load time: the evaluation settings belong to the local
# analysis (ieddet.training.cnn.export), and batch_size was split into batch_cpu / batch_gpu
REMOVED_INFERENCE_KEYS: tuple[str, ...] = ("threshold_grid", "match_tolerance_s", "nms_min_distance_s", "epoch_s", "batch_size")


@dataclass(frozen=True)
class TrainConfig:
    """Resolved training configuration.

    Attributes:
        bids_root: Annotated BIDS dataset.
        work_dir: Work directory of the run (layout in the module docstring).
        test_subjects: Subjects held out from cross-validation (scheme 'kfold'; empty for 'loso').
        n_folds: Number of subject-wise folds (scheme 'kfold'; 'loso' has one fold per subject).
        seed: Seed of the folds, the window sampling and the training (seed + fold).
        bands: Frequency bands of the grid.
        tf_modes: TF variant names of the grid.
        norm_modes: Normalization modes of the grid.
        losses: Loss names of the grid.
        tf_params: Technique parameters per TF variant.
        loss_params: Loss parameters per loss name.
        window_s: Window length in seconds.
        jitter_s: Maximum time shift in seconds of the training windows.
        neg_pos_ratio: Negative windows per positive window.
        safe_margin_s: Minimum distance in seconds of negative windows from the annotations.
        negative_exclusion: 'channel' (annotations of the same channel) or 'recording' (of any
            channel).
        apply_notch: Whether the line frequency is notch filtered.
        epochs: Maximum training epochs.
        batch_size: Training batch size.
        learning_rate: Initial learning rate.
        weight_decay: Weight decay of the optimizer.
        early_stop_patience: Epochs without improvement before training stops.
        lr_patience: Epochs without improvement before the learning rate is reduced.
        device: 'auto', 'cpu' or 'cuda'.
        deterministic: Whether training uses deterministic algorithms only (cuDNN autotuning off,
            torch.use_deterministic_algorithms), so a configuration and seed give the same models on
            the same hardware and software.
        overlap: Overlap fraction of the inference windows.
        infer_batch_cpu: Inference batch size on CPU.
        infer_batch_gpu: Inference batch size on GPU.
        prob_dtype: Storage type of the window probabilities ('float16' or 'float32').
        final_epochs: Epochs of the final stage, or 'auto' (median best epoch of the folds).
        cache_root: Scalogram cache shared with another work directory, or None.
        channel_mask: Channel mask TSV of the training windows, or None.
        scheme: Fold scheme, 'kfold' or 'loso' (module docstring).
        inner_val_subjects: Validation subjects drawn per fold of the 'loso' scheme and by the final
            stage in mode 'inner_val'.
        inner_stratify: Stratification of the inner validation draw ('event_count').
        inner_seed: Seed of the inner validation draw (inner_seed + fold; inner_seed for the final
            stage).
        final_mode: 'all_subjects' (every subject, fixed epochs, no validation) or 'inner_val'
            (trained as a fold without held-out subject, early stopping on inner validation
            subjects, whose probabilities are written for the calibration of the model).
    """
    bids_root: Path
    work_dir: Path
    test_subjects: tuple[str, ...]
    n_folds: int
    seed: int
    bands: tuple[Band, ...]
    tf_modes: tuple[str, ...]
    norm_modes: tuple[str, ...]
    losses: tuple[str, ...]
    tf_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    loss_params: dict[str, dict[str, float]] = field(default_factory=dict)
    window_s: float = 0.5
    jitter_s: float = 0.1
    neg_pos_ratio: float = 1.0
    safe_margin_s: float = 1.0
    negative_exclusion: str = "channel"
    apply_notch: bool = True
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stop_patience: int = 5
    lr_patience: int = 2
    device: str = "auto"
    deterministic: bool = False
    overlap: float = 0.8
    infer_batch_cpu: int = 64
    infer_batch_gpu: int = 512
    prob_dtype: str = "float16"
    final_epochs: int | str = "auto"
    cache_root: Path | None = None
    channel_mask: Path | None = None
    scheme: str = "kfold"
    inner_val_subjects: int = 4
    inner_stratify: str = "event_count"
    inner_seed: int = 0
    final_mode: str = "all_subjects"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        """Reads a configuration from a YAML file (validated by from_dict).

        Args:
            path: YAML configuration file.

        Returns:
            The resolved configuration.

        Raises:
            ValueError: On removed, unknown or invalid settings.
        """
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        """Builds a configuration from its parsed YAML mapping.

        Args:
            raw: Parsed YAML with the sections paths, split, grid and optionally windows, training,
                inference, final, tf_params and loss_params; split.test_subjects may be empty or
                absent (the 'loso' scheme requires it empty).

        Returns:
            The validated configuration.

        Raises:
            ValueError: On removed inference keys (REMOVED_INFERENCE_KEYS), unknown or invalid
                settings.
        """
        paths, split, grid = raw["paths"], raw["split"], raw["grid"]
        windows, training, inference = raw.get("windows", {}), raw.get("training", {}), raw.get("inference", {})
        final = raw.get("final") or {}
        final_epochs = final.get("epochs", "auto")
        inner_val = split.get("inner_val") or {}
        cache_root, channel_mask = paths.get("cache_root"), windows.get("channel_mask")
        removed = [k for k in REMOVED_INFERENCE_KEYS if k in inference]
        if removed:
            raise ValueError(f"inference.{', inference.'.join(removed)} are no longer read. The server run writes raw "
                             f"probabilities only: thresholds, matching tolerance, NMS distance and epoch length are "
                             f"set in the local analysis; the inference batch is inference.batch_cpu / batch_gpu.")

        cfg = cls(
            bids_root=Path(paths["bids_root"]),
            work_dir=Path(paths["work_dir"]),
            test_subjects=tuple(split.get("test_subjects") or ()),
            n_folds=int(split.get("n_folds", 5)),
            seed=int(split.get("seed", 42)),
            bands=tuple(Band(float(b["fmin"]), float(b["fmax"])) for b in grid["bands"]),
            tf_modes=tuple(grid["tf_modes"]),
            norm_modes=tuple(grid["norm_modes"]),
            losses=tuple(grid["losses"]),
            tf_params={k: dict(v or {}) for k, v in raw.get("tf_params", {}).items()},
            loss_params={k: dict(v or {}) for k, v in raw.get("loss_params", {}).items()},
            window_s=float(windows.get("window_s", 0.5)),
            jitter_s=float(windows.get("jitter_s", 0.1)),
            neg_pos_ratio=float(windows.get("neg_pos_ratio", 1.0)),
            safe_margin_s=float(windows.get("safe_margin_s", 1.0)),
            negative_exclusion=str(windows.get("negative_exclusion", "channel")),
            apply_notch=bool(windows.get("apply_notch", True)),
            epochs=int(training.get("epochs", 30)),
            batch_size=int(training.get("batch_size", 64)),
            learning_rate=float(training.get("learning_rate", 1e-3)),
            weight_decay=float(training.get("weight_decay", 1e-4)),
            early_stop_patience=int(training.get("early_stop_patience", 5)),
            lr_patience=int(training.get("lr_patience", 2)),
            device=str(training.get("device", "auto")),
            deterministic=training.get("deterministic", False),
            overlap=float(inference.get("overlap", 0.8)),
            infer_batch_cpu=int(inference.get("batch_cpu", 64)),
            infer_batch_gpu=int(inference.get("batch_gpu", 512)),
            prob_dtype=str(inference.get("prob_dtype", "float16")),
            final_epochs=final_epochs if final_epochs == "auto" else int(final_epochs),
            cache_root=Path(cache_root) if cache_root else None,
            channel_mask=Path(channel_mask) if channel_mask else None,
            scheme=str(split.get("scheme", "kfold")),
            inner_val_subjects=int(inner_val.get("n_subjects", 4)),
            inner_stratify=str(inner_val.get("stratify", "event_count")),
            inner_seed=int(split.get("inner_seed", 0)),
            final_mode=str(final.get("mode", "all_subjects")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Checks the settings for consistency before any computation starts.

        Raises:
            ValueError: If a TF variant, its parameters, a normalization mode, a loss, the negative
                exclusion, the scheme, the inner stratification or the final mode is unknown,
                n_folds is below 2 (scheme 'kfold'), the 'loso' scheme has test subjects, fewer
                than one inner validation subject is requested, overlap is outside [0, 1), an
                inference batch is below 1, the probability type is unknown, final.epochs is invalid,
                training.deterministic is not a boolean, or the channel mask does not exist.
        """
        for mode in self.tf_modes:
            base = base_tf_mode(self.tf_params, mode)
            if base not in TF_MODES:
                raise ValueError(f"Unknown tf_mode '{mode}' (technique '{base}'). Expected one of {TF_MODES}.")
            invalid = set(self.tf_params.get(mode, {})) - {"base"} - TF_TECHNIQUE_PARAMS[base]
            if invalid:
                raise ValueError(f"tf_params of '{mode}' contain {sorted(invalid)}, not valid for {base}. "
                                 f"Allowed: {sorted(TF_TECHNIQUE_PARAMS[base])}.")
        for mode in self.norm_modes:
            if mode not in NORM_MODES:
                raise ValueError(f"Unknown norm_mode '{mode}'. Expected one of {NORM_MODES}.")
        for loss in self.losses:
            if loss not in LOSS_CLASSES:
                raise ValueError(f"Unknown loss '{loss}'. Expected one of {sorted(LOSS_CLASSES)}.")
        if self.negative_exclusion not in NEGATIVE_EXCLUSION_MODES:
            raise ValueError(f"negative_exclusion must be one of {NEGATIVE_EXCLUSION_MODES}.")
        if self.scheme not in SPLIT_SCHEMES:
            raise ValueError(f"split.scheme must be one of {SPLIT_SCHEMES}, got '{self.scheme}'.")
        if self.scheme == "kfold" and self.n_folds < 2:
            raise ValueError("n_folds must be at least 2.")
        if self.scheme == "loso" and self.test_subjects:
            raise ValueError("The 'loso' scheme holds every subject out once: split.test_subjects must be empty.")
        if self.inner_val_subjects < 1:
            raise ValueError("split.inner_val.n_subjects must be at least 1.")
        if self.inner_stratify not in INNER_STRATIFY_MODES:
            raise ValueError(f"split.inner_val.stratify must be one of {INNER_STRATIFY_MODES}.")
        if self.final_mode not in FINAL_MODES:
            raise ValueError(f"final.mode must be one of {FINAL_MODES}, got '{self.final_mode}'.")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must lie in [0, 1).")
        if self.infer_batch_cpu < 1 or self.infer_batch_gpu < 1:
            raise ValueError("inference.batch_cpu and inference.batch_gpu must be at least 1.")
        if self.prob_dtype not in PROB_DTYPES:
            raise ValueError(f"inference.prob_dtype must be one of {PROB_DTYPES}, got '{self.prob_dtype}'.")
        if self.final_epochs != "auto" and (not isinstance(self.final_epochs, int) or self.final_epochs < 1):
            raise ValueError("final.epochs must be 'auto' or a positive integer.")
        if not isinstance(self.deterministic, bool):
            raise ValueError("training.deterministic must be true or false.")
        if self.channel_mask is not None and not resolve_repo_path(self.channel_mask).is_file():
            raise ValueError(f"windows.channel_mask not found: {self.channel_mask}")

    def filtered(
        self,
        bands: list[str] | None = None,
        tf_modes: list[str] | None = None,
        norm_modes: list[str] | None = None,
        losses: list[str] | None = None
    ) -> "TrainConfig":
        """Returns a copy restricted to the given grid values.

        Args:
            bands: Band ids to keep (e.g. '1-100Hz'); None keeps every band.
            tf_modes: TF variants to keep; None keeps every variant.
            norm_modes: Normalization modes to keep; None keeps every mode.
            losses: Losses to keep; None keeps every loss.

        Returns:
            The filtered configuration.

        Raises:
            ValueError: If a filter value is not in the configured grid.
        """
        def keep(values: tuple, selected: list[str] | None, key: Callable[[Any], str] = lambda v: v) -> tuple:
            """Keeps the values whose key is selected, in grid order.

            Args:
                values: Grid values.
                selected: Selected keys; empty or None keeps every value.
                key: Key of a value.

            Returns:
                The kept values.

            Raises:
                ValueError: If a selected key is not in the grid.
            """
            if not selected:
                return values
            unknown = set(selected) - {key(v) for v in values}
            if unknown:
                raise ValueError(f"Filter values not in the configured grid: {sorted(unknown)}")
            return tuple(v for v in values if key(v) in selected)

        return replace(
            self,
            bands=keep(self.bands, bands, key=lambda b: b.id),
            tf_modes=keep(self.tf_modes, tf_modes),
            norm_modes=keep(self.norm_modes, norm_modes),
            losses=keep(self.losses, losses),
        )

    def units(self) -> list[Unit]:
        """Returns the Cartesian product of the grid as units."""
        return [
            Unit(band, tf_mode, norm_mode, loss)
            for band in self.bands
            for tf_mode in self.tf_modes
            for norm_mode in self.norm_modes
            for loss in self.losses
        ]

    @property
    def scalogram_root(self) -> Path:
        """Root of the scalogram cache: paths.cache_root when set, otherwise work_dir/cache."""
        return self.cache_root if self.cache_root is not None else self.work_dir / "cache"

    def cache_dir(self, band: Band, tf_mode: str) -> Path:
        """Returns the scalogram cache of a (band, tf_mode), one folder per recording.

        Args:
            band: Frequency band.
            tf_mode: TF variant name.

        Returns:
            <scalogram_root>/<band>/<tf_mode>.
        """
        return self.scalogram_root / band.id / tf_mode

    def windows_dir(self, band: Band, tf_mode: str) -> Path:
        """Returns the folder of the window set of a (band, tf_mode), always under work_dir.

        Args:
            band: Frequency band.
            tf_mode: TF variant name.

        Returns:
            <work_dir>/cache/<band>/<tf_mode> (windows.npz, windows_manifest.json).
        """
        return self.work_dir / "cache" / band.id / tf_mode

    def run_dir(self, unit: Unit) -> Path:
        """Returns the folder of one configuration below work_dir/runs (band/tf_mode/norm_mode/loss).

        Args:
            unit: Grid configuration.

        Returns:
            The folder.
        """
        return self.work_dir / "runs" / unit.band.id / unit.tf_mode / unit.norm_mode / unit.loss

    def fold_dir(self, unit: Unit, fold: int) -> Path:
        """Returns the folder of one fold of a configuration (model, history and probabilities).

        Args:
            unit: Grid configuration.
            fold: Fold number (1-based).

        Returns:
            The folder.
        """
        return self.run_dir(unit) / f"fold_{fold}"

    @property
    def results_dir(self) -> Path:
        """Folder of the report tables and concatenated probabilities."""
        return self.work_dir / "results"

    def infer_batch_size(self, device: "torch.device") -> int:
        """Returns the inference batch size for the resolved device.

        Args:
            device: Torch device.

        Returns:
            infer_batch_gpu on CUDA, infer_batch_cpu otherwise.
        """
        return self.infer_batch_gpu if device.type == "cuda" else self.infer_batch_cpu

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON/YAML-serializable view of the resolved configuration."""
        data = asdict(self)
        data["bids_root"] = self.bids_root.as_posix()
        data["work_dir"] = self.work_dir.as_posix()
        data["cache_root"] = self.cache_root.as_posix() if self.cache_root is not None else None
        data["channel_mask"] = self.channel_mask.as_posix() if self.channel_mask is not None else None
        data["bands"] = [{"fmin": b.fmin, "fmax": b.fmax} for b in self.bands]
        for key in ("test_subjects", "tf_modes", "norm_modes", "losses"):
            data[key] = list(data[key])
        return data
