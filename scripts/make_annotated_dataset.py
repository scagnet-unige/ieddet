"""Builds the bipolar annotated dataset of the thesis from the public release of Falach et al. (2024).

The release (figshare, doi:10.6084/m9.figshare.26131978.v3, file ieeg_ieds_bids_final.zip) holds
25 BIDS iEEG recordings referenced to a scalp electrode, some with bipolar derivations already in
the EDF, and the manual annotations on monopolar contact names. The thesis uses the bipolar
version of every recording:

- Recordings whose channels.tsv lists bipolar derivations ('<contact>-<contact>') keep exactly
  those channels; the others are re-referenced to pairs of successive contacts of each electrode
  (an unpaired contact stays monopolar, the case of LSTG1 in sub-25). extract_bids_bipolar_only
  writes the EDF as <stem>_desc-bipolar_ieeg.edf with its channels table, sidecars and the
  mapping CSV of every bipolar channel.
- Every annotated contact is assigned to each bipolar channel that uses it as anode or cathode
  (convert_annotations_to_bipolar), in derivatives/sub-XX_task-sleep_events_interpretation.tsv.
- The bipolar annotations are also written as per-channel event JSONs
  (manual_annotations_to_json), the ground truth read by the evaluation.

Usage:

    python scripts/make_annotated_dataset.py [--download] [--archive <zip>] [--output <dir>]
        [--json-output <dir>] [--compare <reference dataset>] [--compare-json <reference folder>]
        [--overwrite]

Without --download the archive must already be at --archive (default
data/source/ieeg_ieds_bids_final.zip); its MD5 is checked against the published value before
use. The outputs default to data/input/ieeg_ieds_bids_BIPOLAR and data/input/manual_der_JSONS.
--compare checks the dataset against another copy: identical file list, identical text files, and
EDFs with the same channels, sampling rate and samples; --compare-json checks the event JSONs
against another folder (identical files). Works from any working directory (relative
paths are taken against the repository root).
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import mne
import numpy as np

from ieddet.utils.bipolar import convert_annotations_to_bipolar, extract_bids_bipolar_only
from ieddet.utils.io import manual_annotations_to_json
from ieddet.utils.paths import REPO_ROOT

FIGSHARE_DOI: str = "10.6084/m9.figshare.26131978.v3"
ARCHIVE_URL: str = "https://ndownloader.figshare.com/files/51412736"
ARCHIVE_MD5: str = "cdf392d5f92ba106b1f6794844147109"
ARCHIVE_ROOT: str = "ieeg_ieds_bids"
DEFAULT_ARCHIVE: Path = REPO_ROOT / "data" / "source" / "ieeg_ieds_bids_final.zip"
DEFAULT_OUTPUT: Path = REPO_ROOT / "data" / "input" / "ieeg_ieds_bids_BIPOLAR"
DEFAULT_JSON_OUTPUT: Path = REPO_ROOT / "data" / "input" / "manual_der_JSONS"
# dataset_description.json of the bipolar dataset, as written for the thesis results
DATASET_DESCRIPTION: dict = {
    "Name": "iEEG IEDs Bipolar BIDS Dataset",
    "BIDSVersion": "1.8.0",
    "DatasetType": "derivative",
    "GeneratedBy": [
        {
            "Name": "Bipolar Extraction Pipeline",
            "Description": "Extracts pre-computed bipolar channels and converts events from BIDS EDFs.",
        }
    ],
}


def resolve(path: Path) -> Path:
    """Returns an absolute path, taking relative paths against the repository root.

    Args:
        path: Path given on the command line.

    Returns:
        The path itself when absolute, else the path under the repository root.
    """
    return path if path.is_absolute() else REPO_ROOT / path


def file_md5(path: Path) -> str:
    """Computes the MD5 checksum of a file.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal MD5 digest.
    """
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_archive(archive: Path, download: bool) -> None:
    """Ensures that the release archive is present and intact.

    Args:
        archive: Location of ieeg_ieds_bids_final.zip.
        download: Whether a missing archive is downloaded from figshare.

    Raises:
        FileNotFoundError: If the archive is missing and download is not set.
        ValueError: If the MD5 checksum differs from the published one.
    """
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"{archive} is missing; pass --download or download it from https://doi.org/{FIGSHARE_DOI}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".zip.tmp")
        print(f"Downloading {ARCHIVE_URL} (272 MB) ...", flush=True)
        urllib.request.urlretrieve(ARCHIVE_URL, partial)
        partial.replace(archive)
    checksum = file_md5(archive)
    if checksum != ARCHIVE_MD5:
        raise ValueError(f"MD5 of {archive} is {checksum}, expected {ARCHIVE_MD5}; download it again.")
    print(f"Archive verified: {archive} (MD5 {checksum})")


def extract_archive(archive: Path) -> Path:
    """Extracts the release next to the archive unless it is already extracted.

    Args:
        archive: Verified release archive.

    Returns:
        The extracted BIDS root (<archive folder>/ieeg_ieds_bids).
    """
    root = archive.parent / ARCHIVE_ROOT
    if not (root / "dataset_description.json").exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(archive.parent)
    return root


def build_bipolar(source: Path, output: Path, json_output: Path) -> None:
    """Writes the bipolar dataset and the ground-truth event JSONs from the extracted release.

    Args:
        source: Extracted BIDS root of the release.
        output: Destination folder of the bipolar dataset.
        json_output: Destination folder of the per-channel event JSONs.

    Raises:
        FileNotFoundError: If a subject lacks its recording, channels table or annotations.
    """
    subjects = sorted(p.name for p in source.glob("sub-*") if p.is_dir())
    (output / "derivatives").mkdir(parents=True, exist_ok=True)
    json_output.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        ieeg_dir = source / subject / "ieeg"
        edf = ieeg_dir / f"{subject}_task-sleep_ieeg.edf"
        channels = ieeg_dir / f"{subject}_task-sleep_channels.tsv"
        interpretation = source / "derivatives" / f"{subject}_task-sleep_events_interpretation.tsv"
        for path in (edf, channels, interpretation):
            if not path.exists():
                raise FileNotFoundError(path)
        out_dir = output / subject / "ieeg"
        extract_bids_bipolar_only(edf, channels, out_dir)
        mapping = out_dir / f"{subject}_task-sleep_ieeg_bipolar_mapping.csv"
        bipolar_annotations = output / "derivatives" / interpretation.name
        convert_annotations_to_bipolar(interpretation, mapping, bipolar_annotations)
        manual_annotations_to_json(bipolar_annotations, json_output / f"{subject}_task-sleep_events.json")
        print(f"{subject}: bipolar recording and annotations written", flush=True)
    with open(output / "dataset_description.json", "w") as fh:
        json.dump(DATASET_DESCRIPTION, fh, indent=4)


def compare_folders(built: Path, reference: Path) -> list[str]:
    """Compares a built folder (bipolar dataset or event JSONs) with a reference copy.

    Text files must be identical byte for byte; EDF files must hold the same channel names,
    sampling rate and samples (their headers may differ, e.g. in the recording date written by
    the EDF exporter).

    Args:
        built: Folder written by build_bipolar (dataset or event JSONs).
        reference: Reference copy of the same folder.

    Returns:
        One line per difference; empty when the folders agree.
    """
    built_files = {p.relative_to(built).as_posix() for p in built.rglob("*") if p.is_file()}
    reference_files = {p.relative_to(reference).as_posix() for p in reference.rglob("*") if p.is_file()}
    differences = [f"only in built: {f}" for f in sorted(built_files - reference_files)]
    differences += [f"only in reference: {f}" for f in sorted(reference_files - built_files)]
    for rel in sorted(built_files & reference_files):
        a, b = built / rel, reference / rel
        if rel.endswith(".edf"):
            raw_a = mne.io.read_raw_edf(a, preload=True, verbose="ERROR")
            raw_b = mne.io.read_raw_edf(b, preload=True, verbose="ERROR")
            if raw_a.ch_names != raw_b.ch_names or raw_a.info["sfreq"] != raw_b.info["sfreq"]:
                differences.append(f"EDF channels or rate differ: {rel}")
            elif not np.array_equal(raw_a.get_data(), raw_b.get_data()):
                diff = float(np.max(np.abs(raw_a.get_data() - raw_b.get_data())))
                differences.append(f"EDF samples differ (max |difference| {diff:.3g} V): {rel}")
        elif a.read_bytes() != b.read_bytes():
            differences.append(f"content differs: {rel}")
    return differences


def main(argv: list[str] | None = None) -> int:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        0 on success, 1 when a comparison finds differences.
    """
    parser = argparse.ArgumentParser(description="Build the bipolar annotated dataset from the public release.")
    parser.add_argument("--download", action="store_true", help="Download the release archive when it is missing.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="Release archive ieeg_ieds_bids_final.zip.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination of the bipolar dataset.")
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT, help="Destination of the ground-truth event JSONs.")
    parser.add_argument("--compare", type=Path, help="Reference copy of the bipolar dataset to check the result against.")
    parser.add_argument("--compare-json", type=Path, help="Reference folder of the event JSONs to check the result against.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")
    args = parser.parse_args(argv)
    archive, output, json_output = resolve(args.archive), resolve(args.output), resolve(args.json_output)
    mne.set_log_level("ERROR")

    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            print(f"{output} already exists; pass --overwrite to rebuild it, or --output for another folder.")
            if args.compare is None:
                return 0
        else:
            shutil.rmtree(output)
            shutil.rmtree(json_output, ignore_errors=True)
    if not output.exists() or not any(output.iterdir()):
        fetch_archive(archive, args.download)
        build_bipolar(extract_archive(archive), output, json_output)
        print(f"Bipolar dataset written to {output}, event JSONs to {json_output}")

    differences: list[str] = []
    for built, reference in ((output, args.compare), (json_output, args.compare_json)):
        if reference is not None:
            found = compare_folders(built, resolve(reference))
            print(f"{built} agrees with {reference}." if not found else f"{built}: {len(found)} differences.")
            differences += found
    for line in differences:
        print(line)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
