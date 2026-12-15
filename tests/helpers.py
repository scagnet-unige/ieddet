"""Assertion helpers shared across test layers."""
import numpy as np


def match_recall(events: list[dict], annotations: dict[str, list[float]], tolerance_s: float = 0.25) -> float:
    """Computes the fraction of annotated (channel, onset) pairs detected on their channel.

    Args:
        events: Detected events with the keys channel and onset.
        annotations: Mapping from channel to annotated onsets in seconds.
        tolerance_s: Maximum distance in seconds between an annotation and a detection.

    Returns:
        The recall, or NaN without annotations.
    """
    hits, total = 0, 0
    for channel, onsets in annotations.items():
        predicted = np.array([e["onset"] for e in events if e["channel"] == channel])
        for onset in onsets:
            total += 1
            hits += bool(predicted.size and np.min(np.abs(predicted - onset)) <= tolerance_s)
    return hits / total if total else float("nan")
