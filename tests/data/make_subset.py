"""Builds the test fixture dataset from an annotation-dense subset of the annotated BIDS dataset.

For each selected subject, the 60 s window containing the most manual annotations is cropped,
written as EDF in the original BIDS layout, and paired with its sidecars and a time-shifted copy
of the interpretation TSV. The result mirrors the source dataset, so every loader that works on
the full dataset works unchanged on the subset.

Usage (from the repository root):
    python tests/data/make_subset.py
    python tests/data/make_subset.py --subjects 01 05 17 --window-s 60
"""
import argparse
import json
import shutil
from pathlib import Path

import mne
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "data" / "input" / "ieeg_ieds_bids_BIPOLAR"
DEFAULT_TARGET = Path(__file__).resolve().parent / "bids_subset"

# Dense, medium and sparse annotation subjects, so tests cover both rich and near-empty cases
DEFAULT_SUBJECTS = ["01", "05", "17"]


def find_densest_window(onsets: np.ndarray, total_s: float, window_s: float, step_s: float = 1.0) -> tuple[float, int]:
    """Finds the window holding the most onsets.

    Args:
        onsets: Annotated onsets in seconds.
        total_s: Duration of the recording in seconds.
        window_s: Window length in seconds.
        step_s: Step in seconds between candidate window starts.

    Returns:
        The start time in seconds and the event count of the best window (the earliest on ties).
    """
    last_start = max(0.0, total_s - window_s)
    starts = np.arange(0.0, last_start + 1e-9, step_s)
    counts = [int(np.sum((onsets >= s) & (onsets < s + window_s))) for s in starts]
    best = int(np.argmax(counts))
    return float(starts[best]), counts[best]


def extract_subject(source_root: Path, target_root: Path, subj_id: str, window_s: float) -> dict:
    """Crops one subject to its densest annotated window and writes it under the target root.

    The RecordingDuration of the sidecar is updated and the annotations are shifted to the window
    start.

    Args:
        source_root: Annotated BIDS dataset.
        target_root: Root of the subset.
        subj_id: Subject number (e.g. "05").
        window_s: Window length in seconds (capped at the recording duration).

    Returns:
        Provenance of the subject: source file, window start and length, annotation counts,
        channel count and sampling rate.

    Raises:
        FileNotFoundError: If the subject has no EDF or no interpretation TSV.
    """
    src_dir = source_root / f"sub-{subj_id}" / "ieeg"
    edf_files = sorted(src_dir.glob("*_ieeg.edf"))
    if not edf_files:
        raise FileNotFoundError(f"No EDF recording found in {src_dir}")
    edf_path = edf_files[0]

    interp_files = sorted((source_root / "derivatives").glob(f"sub-{subj_id}_*_interpretation.tsv"))
    if not interp_files:
        raise FileNotFoundError(f"No interpretation TSV found for sub-{subj_id}")
    interp_path = interp_files[0]

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    annotations = pd.read_csv(interp_path, sep="\t")
    total_s = float(raw.times[-1])
    window_s = min(window_s, total_s)

    start_s, n_events = find_densest_window(annotations["time_in_sec"].to_numpy(dtype=float), total_s, window_s)

    # Signal Cropping and Export
    raw.crop(tmin=start_s, tmax=start_s + window_s, include_tmax=False)
    dst_dir = target_root / f"sub-{subj_id}" / "ieeg"
    dst_dir.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(dst_dir / edf_path.name, raw, fmt="edf", overwrite=True, verbose="ERROR")

    # Sidecar Copy
    for sidecar in src_dir.iterdir():
        if sidecar == edf_path:
            continue
        shutil.copy2(sidecar, dst_dir / sidecar.name)

    ieeg_json = dst_dir / edf_path.with_suffix(".json").name
    if ieeg_json.exists():
        with open(ieeg_json, "r") as f:
            meta = json.load(f)
        meta["RecordingDuration"] = round(float(raw.times[-1]), 3)
        with open(ieeg_json, "w") as f:
            json.dump(meta, f, indent=4)

    # Annotation Cropping
    in_window = annotations[(annotations["time_in_sec"] >= start_s) & (annotations["time_in_sec"] < start_s + window_s)].copy()
    in_window["time_in_sec"] = (in_window["time_in_sec"] - start_s).round(4)
    dst_deriv = target_root / "derivatives"
    dst_deriv.mkdir(parents=True, exist_ok=True)
    in_window.to_csv(dst_deriv / interp_path.name, sep="\t", index=False)

    return {
        "source_file": edf_path.name,
        "window_start_s": start_s,
        "window_s": window_s,
        "n_annotations": n_events,
        "n_annotations_source": int(len(annotations)),
        "n_channels": len(raw.ch_names),
        "sfreq": raw.info["sfreq"],
    }


def build_subset(source_root: Path, target_root: Path, subjects: list[str], window_s: float) -> dict:
    """Rebuilds the full subset dataset and writes a manifest describing its provenance.

    Args:
        source_root: Annotated BIDS dataset.
        target_root: Root of the subset (replaced).
        subjects: Subject numbers to extract.
        window_s: Window length in seconds.

    Returns:
        The manifest (source root and the provenance of every subject).
    """
    if target_root.exists():
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True)

    shutil.copy2(source_root / "dataset_description.json", target_root / "dataset_description.json")

    manifest = {
        "source_root": source_root.relative_to(REPO_ROOT).as_posix() if source_root.is_relative_to(REPO_ROOT) else str(source_root),
        "subjects": {}
    }
    for subj_id in subjects:
        manifest["subjects"][f"sub-{subj_id}"] = extract_subject(source_root, target_root, subj_id, window_s)
        info = manifest["subjects"][f"sub-{subj_id}"]
        print(f"sub-{subj_id}: window {info['window_start_s']:.0f}-{info['window_start_s'] + info['window_s']:.0f} s, "
              f"{info['n_annotations']}/{info['n_annotations_source']} annotations kept")

    with open(target_root / "subset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)
    return manifest


def main() -> None:
    """Parses the command-line arguments and rebuilds the subset."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--window-s", type=float, default=60.0)
    args = parser.parse_args()

    build_subset(args.source.resolve(), args.target.resolve(), args.subjects, args.window_s)
    print(f"Subset written to {args.target}")


if __name__ == "__main__":
    main()
