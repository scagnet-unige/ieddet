"""Manifest of the frozen pretrained packages (pretrained/MANIFEST.json).

The manifest records the SHA-256 of every file of every package folder, of the evaluation files the
packages were built from, and the code commit at the freeze (ieddet-package manifest). A run that
must use the frozen packages checks every package it loads against it (manifest_problems), so that
a package rebuilt or edited after the freeze is refused instead of being mixed with frozen results.
"""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from ieddet.utils.io import write_json_atomic

MANIFEST_FILE = "MANIFEST.json"
MANIFEST_SCHEMA_VERSION = 1
CHUNK_BYTES = 1 << 24


def file_sha256(path: str | Path) -> str:
    """Returns the SHA-256 of a file.

    Args:
        path: File.

    Returns:
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_digests(package_dir: str | Path) -> dict[str, str]:
    """Returns the SHA-256 of every file of a package folder.

    Args:
        package_dir: Package folder.

    Returns:
        Digest by file path relative to the folder (POSIX separators), sorted; __pycache__ and
        hidden files are left out.
    """
    package_dir = Path(package_dir)
    files = sorted(p for p in package_dir.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."))
    return {p.relative_to(package_dir).as_posix(): file_sha256(p) for p in files}


def git_state(repo: str | Path) -> dict[str, Any]:
    """Returns the commit and the uncommitted changes of a git working tree.

    Args:
        repo: Folder inside the working tree.

    Returns:
        Mapping with 'commit' (None outside a repository) and 'uncommitted' (paths of git status
        --porcelain).
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
    try:
        commit = git("rev-parse", "HEAD").strip()
        changes = [line[3:] for line in git("status", "--porcelain").splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted": []}
    return {"commit": commit, "uncommitted": changes}


def write_manifest(root: str | Path, packages: list[str], sources: dict[str, str | Path], repo: str | Path,
                   note: str = "") -> Path:
    """Writes the manifest of the packages under root.

    Args:
        root: Folder of the packages (pretrained/); the manifest is written there.
        packages: Package folder names under root.
        sources: Files the packages were built from, by label (e.g. the selection of the evaluation).
        repo: Folder inside the git working tree of the code.
        note: Free text stored with the manifest.

    Returns:
        Path of the manifest.

    Raises:
        FileNotFoundError: If a package folder or a source file is missing.
    """
    root = Path(root)
    for name in packages:
        if not (root / name).is_dir():
            raise FileNotFoundError(f"No package folder {root / name}.")
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "code": git_state(repo),
        "sources": {label: {"path": Path(p).as_posix(), "sha256": file_sha256(p)} for label, p in sources.items()},
        "packages": {name: package_digests(root / name) for name in packages},
    }
    path = root / MANIFEST_FILE
    write_json_atomic(path, manifest)
    return path


def manifest_problems(package_dir: str | Path, manifest_path: str | Path | None = None) -> list[str]:
    """Compares a package folder with its entry in the manifest.

    Args:
        package_dir: Package folder.
        manifest_path: Manifest; None reads MANIFEST.json in the parent folder of the package.

    Returns:
        One message per problem (empty when every file of the package and of the manifest entry
        matches): no manifest, no entry, a file missing, added or with another digest.
    """
    package_dir = Path(package_dir).resolve()
    manifest_path = Path(manifest_path) if manifest_path is not None else package_dir.parent / MANIFEST_FILE
    if not manifest_path.is_file():
        return [f"no manifest {manifest_path}: the packages are not frozen"]
    expected = json.loads(manifest_path.read_text(encoding="utf-8")).get("packages", {}).get(package_dir.name)
    if expected is None:
        return [f"package {package_dir.name} is not in {manifest_path}"]
    actual = package_digests(package_dir)
    problems = [f"{package_dir.name}/{f}: missing" for f in sorted(set(expected) - set(actual))]
    problems += [f"{package_dir.name}/{f}: not in the manifest" for f in sorted(set(actual) - set(expected))]
    problems += [f"{package_dir.name}/{f}: SHA-256 differs from the manifest"
                 for f in sorted(set(actual) & set(expected)) if actual[f] != expected[f]]
    return problems
