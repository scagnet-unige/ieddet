"""Tests of the manifest of the frozen packages (ieddet.utils.manifest)."""
import json
from pathlib import Path

from ieddet.utils import manifest


def _packages(root: Path) -> None:
    (root / "a").mkdir(parents=True)
    (root / "a" / "model.yaml").write_text("detector: A\n")
    (root / "a" / "weights.bin").write_bytes(bytes([0, 1]))
    (root / "b").mkdir()
    (root / "b" / "model.yaml").write_text("detector: B\n")


def test_written_manifest_matches_its_packages(tmp_path: Path) -> None:
    root = tmp_path / "pretrained"
    _packages(root)
    source = tmp_path / "selection.json"
    source.write_text("{}")
    path = manifest.write_manifest(root, ["a", "b"], {"selection": source}, tmp_path)
    content = json.loads(path.read_text())
    assert set(content["packages"]) == {"a", "b"} and set(content["packages"]["a"]) == {"model.yaml", "weights.bin"}
    assert content["sources"]["selection"]["sha256"] == manifest.file_sha256(source)
    assert manifest.manifest_problems(root / "a") == [] and manifest.manifest_problems(root / "b") == []


def test_reports_changed_added_and_missing_files(tmp_path: Path) -> None:
    root = tmp_path / "pretrained"
    _packages(root)
    manifest.write_manifest(root, ["a", "b"], {}, tmp_path)
    (root / "a" / "weights.bin").write_bytes(bytes([0, 2]))
    (root / "a" / "extra.npy").write_bytes(b"")
    (root / "b" / "model.yaml").unlink()
    assert manifest.manifest_problems(root / "a") == ["a/extra.npy: not in the manifest", "a/weights.bin: SHA-256 differs from the manifest"]
    assert manifest.manifest_problems(root / "b") == ["b/model.yaml: missing"]


def test_reports_no_manifest_and_unlisted_package(tmp_path: Path) -> None:
    root = tmp_path / "pretrained"
    _packages(root)
    assert "not frozen" in manifest.manifest_problems(root / "a")[0]
    manifest.write_manifest(root, ["a"], {}, tmp_path)
    assert manifest.manifest_problems(root / "b") == [f"package b is not in {root / manifest.MANIFEST_FILE}"]
