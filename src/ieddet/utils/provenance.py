"""Lightweight provenance metadata recorded next to the outputs of every recording.

The provenance document (<prefix>_provenance.json) identifies the source file without hashing it,
records the preprocessing and processing mode of the run (filled by the caller) and the Python,
platform and library versions of the environment.
"""
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import mne

from ieddet.utils.io import write_json_atomic

PROVENANCE_SCHEMA_VERSION = 1
TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy", "scipy", "pandas", "mne", "lightgbm", "scikit-learn", "torch", "ssqueezepy", "pyarrow"
)


def environment_info() -> dict[str, Any]:
    """Returns the Python, platform and library versions of the environment.

    Versions are read from the installed package metadata; no package is imported, so reading the
    version of torch does not load it.

    Returns:
        Mapping with 'python' (version string), 'platform' (platform.platform()) and 'packages'
        (version of every package of TRACKED_PACKAGES, None when it is not installed).
    """
    versions: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def source_info(file_path: str | Path, raw: mne.io.BaseRaw) -> dict[str, Any]:
    """Describes a source recording without hashing it.

    Args:
        file_path: Path of the source file on disk.
        raw: Recording loaded from file_path.

    Returns:
        Mapping with the file name, POSIX path, size in bytes and modification time on disk, plus
        the sampling frequency, channel count, channel names and duration in seconds of raw.
    """
    file_path = Path(file_path)
    stat = file_path.stat()
    return {
        "file_name": file_path.name,
        "path": file_path.as_posix(),
        "size_bytes": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "sfreq": float(raw.info["sfreq"]),
        "n_channels": len(raw.ch_names),
        "channels": list(raw.ch_names),
        "duration_s": raw.n_times / float(raw.info["sfreq"]),
    }


def write_provenance_json(out_path: str | Path, content: dict[str, Any]) -> str:
    """Writes the provenance document of a recording atomically.

    Args:
        out_path: Destination JSON path.
        content: Provenance content (source, preprocessing, processing, environment, ...).

    Returns:
        The written path as a string (see write_json_atomic).
    """
    document = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        **content,
    }
    return write_json_atomic(out_path, document)
