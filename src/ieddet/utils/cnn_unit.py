"""Identity of a CNN configuration: frequency band, time-frequency variant, normalization and loss.

A unit is one configuration of the CNN trainer, trained once per fold by ieddet.training.cnn and
read back by ieddet.training.cnn.export; its id ('1-100Hz/cwt_nv4/channel_minmax/bce') names its
folder below runs/ of a trainer work directory and the bench_unit of an exported run. The types
live in utils, so that the evaluation adapter reads the trainer's outputs without importing the
trainer; ieddet.training.cnn.config re-exports them. The module imports the standard library only
(ieddet.training.cnn.config stays free of mne, tests/unit/test_import_isolation.py).
"""
from dataclasses import dataclass
from typing import Any

# Sampling rate of the scalogram as a multiple of fmax: CNNResNetDetector.preprocess resamples every
# faster recording to RESAMPLE_FACTOR * fmax, and the benchmark caches its scalograms at that rate
RESAMPLE_FACTOR: float = 2.5


def base_tf_mode(tf_params: dict[str, dict[str, Any]], name: str) -> str:
    """Returns the TF technique of a grid variant.

    Args:
        tf_params: Technique parameters per variant name.
        name: Variant name.

    Returns:
        The 'base' entry of tf_params[name] when given, otherwise the variant name itself.
    """
    return str(tf_params.get(name, {}).get("base", name))


@dataclass(frozen=True)
class Band:
    """Frequency band of the scalogram; the recording is resampled to RESAMPLE_FACTOR * fmax.

    Attributes:
        fmin: Lowest frequency in Hz.
        fmax: Highest frequency in Hz.
    """
    fmin: float
    fmax: float

    @property
    def id(self) -> str:
        """Band label used in folder names, e.g. '1-100Hz'."""
        return f"{self.fmin:g}-{self.fmax:g}Hz"


@dataclass(frozen=True)
class Unit:
    """One configuration of the grid, trained once per fold.

    Attributes:
        band: Frequency band.
        tf_mode: Grid variant name of the TF technique.
        norm_mode: Scalogram normalization mode.
        loss: Loss name.
    """
    band: Band
    tf_mode: str
    norm_mode: str
    loss: str

    @property
    def id(self) -> str:
        """Configuration label 'band/tf_mode/norm_mode/loss', also its folder below runs/."""
        return f"{self.band.id}/{self.tf_mode}/{self.norm_mode}/{self.loss}"
