"""Downloads the release assets of ieddet and checks them against their manifests.

Usage (from the repository folder):

    python scripts/fetch_assets.py                  # the CNN weights and the detector outputs
    python scripts/fetch_assets.py --only weights   # pretrained/cnn/model.pth only
    python scripts/fetch_assets.py --only outputs   # data/output and data/running only

Assets of the GitHub release v1.0.0:
- model.pth: the weights of the CNN package, saved as pretrained/cnn/model.pth and checked against
  its SHA-256 in pretrained/MANIFEST.json;
- ieddet-outputs-v1.zip: the detector outputs read by the notebooks (data/output/detections and
  the LightGBM reference outputs in data/running), checked against RESULTS_MANIFEST.json, unpacked
  into the repository folder, and every unpacked file checked again.

A file already present with the expected digest is not downloaded again. --base-url replaces the
release URL (for example a file:// folder holding the two assets).
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
RELEASE_URL: str = "https://github.com/scagnet-unige/ieddet/releases/download/v1.0.0"
WEIGHTS_ASSET: str = "model.pth"
WEIGHTS_PATH: tuple[str, ...] = ("pretrained", "cnn", "model.pth")
PACKAGES_MANIFEST: tuple[str, ...] = ("pretrained", "MANIFEST.json")
RESULTS_MANIFEST: str = "RESULTS_MANIFEST.json"
CHUNK: int = 1 << 20


def sha256(path: Path) -> str:
    """Returns the SHA-256 digest of a file.

    Args:
        path: File.

    Returns:
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    """Downloads a file and keeps it only if its digest is the expected one.

    Args:
        url: Source URL.
        target: Destination file (its folder is created).
        expected: Expected SHA-256 digest.

    Raises:
        ValueError: If the downloaded file has another digest (nothing is written).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as handle:
        partial = Path(handle.name)
    try:
        with urllib.request.urlopen(url) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK)
        actual = sha256(partial)
        if actual != expected:
            raise ValueError(f"{url}: SHA-256 {actual} differs from the expected {expected}.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def fetch_weights(root: Path, base_url: str, force: bool = False) -> Path:
    """Downloads the CNN weights into the CNN package.

    Args:
        root: Repository folder.
        base_url: URL of the folder holding the release assets.
        force: Download even if the weights are present with the expected digest.

    Returns:
        Path of the weights.
    """
    manifest = json.loads(root.joinpath(*PACKAGES_MANIFEST).read_text(encoding="utf-8"))
    expected = manifest["packages"]["cnn"]["model.pth"]
    target = root.joinpath(*WEIGHTS_PATH)
    if not force and target.is_file() and sha256(target) == expected:
        print(f"{target} is present and verified.")
        return target
    download(f"{base_url}/{WEIGHTS_ASSET}", target, expected)
    print(f"Saved and verified {target}")
    return target


def fetch_outputs(root: Path, base_url: str, force: bool = False) -> list[str]:
    """Downloads the detector outputs, unpacks them into the repository folder and checks every file.

    Args:
        root: Repository folder.
        base_url: URL of the folder holding the release assets.
        force: Download even if every file is present with the expected digest.

    Returns:
        The unpacked files, relative to the repository folder.

    Raises:
        ValueError: If the archive holds a file outside the manifest, or an unpacked file has
            another digest.
    """
    manifest = json.loads((root / RESULTS_MANIFEST).read_text(encoding="utf-8"))
    files: dict[str, str] = manifest["files"]
    if not force and all((root / name).is_file() and sha256(root / name) == digest for name, digest in files.items()):
        print(f"The {len(files)} files of {manifest['asset']} are present and verified.")
        return sorted(files)
    with tempfile.TemporaryDirectory(dir=root) as work:
        archive = Path(work) / manifest["asset"]
        download(f"{base_url}/{manifest['asset']}", archive, manifest["sha256"])
        with zipfile.ZipFile(archive) as bundle:
            names = [name for name in bundle.namelist() if not name.endswith("/")]
            unexpected = sorted(set(names) - set(files))
            if unexpected:
                raise ValueError(f"{manifest['asset']} holds files outside {RESULTS_MANIFEST}: {unexpected[:5]}")
            for name in names:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out, CHUNK)
    wrong = sorted(name for name, digest in files.items() if not (root / name).is_file() or sha256(root / name) != digest)
    if wrong:
        raise ValueError(f"{len(wrong)} unpacked files are missing or differ from {RESULTS_MANIFEST}: {wrong[:5]}")
    print(f"Unpacked and verified {len(files)} files into {root / 'data'}")
    return sorted(files)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Args:
        argv: Arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=("weights", "outputs"), help="Fetch one asset only.")
    parser.add_argument("--base-url", default=RELEASE_URL, help="URL of the folder holding the release assets.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository folder (default: this repository).")
    parser.add_argument("--force", action="store_true", help="Download even if the files are present and verified.")
    args = parser.parse_args(argv)
    base_url = args.base_url.rstrip("/")
    try:
        if args.only in (None, "weights"):
            fetch_weights(args.root, base_url, args.force)
        if args.only in (None, "outputs"):
            fetch_outputs(args.root, base_url, args.force)
    except (OSError, ValueError) as error:
        sys.exit(f"fetch_assets: {error}")


if __name__ == "__main__":
    main()
