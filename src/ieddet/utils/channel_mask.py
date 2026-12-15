"""Channel masks of the Falach protocol.

Recordings whose annotators reviewed only some contacts are restricted to their annotated
channels. A mask TSV holds one row per kept channel of every restricted recording (columns of
CHANNEL_MASK_COLUMNS); recordings absent from it are unrestricted. The mask is built from the
annotations, so it is an evaluation and training device, not a deployable channel selection.
"""
from pathlib import Path

import pandas as pd

from ieddet.utils.paths import resolve_repo_path

# Columns of a channel mask TSV: one row per kept channel of every restricted recording
CHANNEL_MASK_COLUMNS: list[str] = ["recording", "subject", "channel", "institution", "reason"]


def load_channel_mask(path: str | Path) -> dict[str, frozenset[str]]:
    """Loads a channel mask TSV as a mapping from recording to kept channels.

    A relative path is resolved by resolve_repo_path. A recording absent from the mask is
    unrestricted.

    Args:
        path: Path of the mask TSV with the columns of CHANNEL_MASK_COLUMNS.

    Returns:
        Mapping from recording_key to the frozenset of its kept channel names, sorted by recording.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a column of CHANNEL_MASK_COLUMNS is missing.
    """
    resolved = resolve_repo_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Channel mask not found: {path} (resolved to {resolved})")
    table = pd.read_csv(resolved, sep="\t", dtype=str)
    missing = [col for col in CHANNEL_MASK_COLUMNS if col not in table.columns]
    if missing:
        raise ValueError(f"Channel mask {resolved} lacks the columns {missing}; expected {CHANNEL_MASK_COLUMNS}.")
    return {recording: frozenset(g["channel"]) for recording, g in table.groupby("recording", sort=True)}
