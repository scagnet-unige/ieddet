"""Import isolation and dependency direction of the package.

Classification stays light: importing ieddet.cli.classify loads neither the evaluation, nor
scikit-learn, LightGBM or PyTorch (the detectors are imported when a package needs them), and the
other commands load PyTorch and LightGBM only when a step needs them. The LGBM-side modules do not
import torch, ieddet.utils.paths imports no third-party package, and ieddet.training.cnn.config
does not import mne. The layers of the package (docs/ARCHITECTURE.md) are checked statically, lazy
imports inside functions included: ieddet.utils imports no other subpackage, ieddet.detectors
imports only ieddet.utils, ieddet.pipelines imports only ieddet.detectors and ieddet.utils, the CNN
trainer (ieddet.training.cnn without its export module) imports only ieddet.detectors,
ieddet.utils and ieddet.training, ieddet.training and ieddet.calibration import neither
ieddet.evaluation nor ieddet.cli, ieddet.ensemble imports neither ieddet.evaluation,
ieddet.calibration nor ieddet.cli, ieddet.evaluation imports neither ieddet.pipelines nor
ieddet.cli, and no module of the package imports scripts or tests, which are not installed with
it. No string constant of the package names a drive-letter path.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "src" / "ieddet"
DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _loaded_modules(modules: list[str], probes: list[str]) -> list[str]:
    """Imports modules in a fresh interpreter and reports which probe modules were loaded.

    Args:
        modules: Modules to import.
        probes: Module names looked up in sys.modules afterwards.

    Returns:
        The probes present in sys.modules.
    """
    code = (
        "import sys\n"
        f"sys.path[:0] = [{str(REPO_ROOT / 'src')!r}, {str(REPO_ROOT)!r}]\n"
        + "".join(f"import {m}\n" for m in modules)
        + f"print(','.join(p for p in {probes!r} if p in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True)
    line = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    return [name for name in line.split(",") if name]


def _imported_modules(path: Path) -> set[str]:
    """Lists the absolute module names imported anywhere in a source file.

    Args:
        path: Python source file.

    Returns:
        The names of every 'import x' and 'from x import y' of the file, function bodies included.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _subpackage_imports(subpackage: str) -> dict[str, set[str]]:
    """Maps every module of a subpackage of ieddet to the other subpackages of ieddet it imports.

    Args:
        subpackage: Subpackage folder name under src/ieddet (e.g. 'utils').

    Returns:
        Mapping from module path (relative to src/ieddet) to the imported subpackages other than
        subpackage itself; modules importing none are omitted.
    """
    found = {}
    for path in sorted((PACKAGE_ROOT / subpackage).rglob("*.py")):
        others = {
            name.split(".")[1] for name in _imported_modules(path)
            if name.startswith("ieddet.") and name.split(".")[1] != subpackage
        }
        if others:
            found[path.relative_to(PACKAGE_ROOT).as_posix()] = others
    return found


def test_classify_command_loads_neither_the_evaluation_nor_heavy_packages() -> None:
    """Checks that importing the classify command loads no evaluation module, scikit-learn, LightGBM or PyTorch."""
    loaded = _loaded_modules(["ieddet.cli.classify"], ["ieddet.evaluation", "ieddet.calibration", "sklearn", "lightgbm", "torch"])
    assert loaded == []


@pytest.mark.parametrize("command", ["ieddet.cli.train", "ieddet.cli.calibrate", "ieddet.cli.select", "ieddet.cli.package"])
def test_commands_load_heavy_packages_lazily(command: str) -> None:
    """Checks that importing a command loads neither PyTorch nor LightGBM."""
    assert _loaded_modules([command], ["torch", "lightgbm"]) == []


def test_lgbm_modules_do_not_import_torch() -> None:
    """Checks that the LGBM-side modules do not import torch."""
    modules = [
        "ieddet.utils.annotations", "ieddet.utils.bids", "ieddet.utils.windows", "ieddet.utils.lgbm_features",
        "ieddet.utils.channel_mask", "ieddet.detectors.lgbm",
    ]
    assert _loaded_modules(modules, ["torch"]) == []


def test_paths_module_imports_nothing_heavy() -> None:
    """Checks that ieddet.utils.paths imports no third-party package."""
    assert _loaded_modules(["ieddet.utils.paths"], ["torch", "mne", "numpy", "pandas", "yaml"]) == []


def test_cnn_trainer_config_does_not_import_mne() -> None:
    """Checks that the configuration of the CNN trainer does not import mne."""
    assert _loaded_modules(["ieddet.training.cnn.config"], ["mne"]) == []


def test_utils_import_no_other_subpackage() -> None:
    """Checks that ieddet.utils imports no other subpackage of ieddet."""
    assert _subpackage_imports("utils") == {}


def test_detectors_import_only_utils() -> None:
    """Checks that ieddet.detectors imports no subpackage of ieddet other than utils."""
    offending = {module: others - {"utils"} for module, others in _subpackage_imports("detectors").items()}
    assert {module: others for module, others in offending.items() if others} == {}


def test_pipelines_import_only_detectors_and_utils() -> None:
    """Checks that ieddet.pipelines imports no subpackage of ieddet other than detectors and utils."""
    offending = {module: others - {"detectors", "utils"} for module, others in _subpackage_imports("pipelines").items()}
    assert {module: others for module, others in offending.items() if others} == {}


def test_cnn_trainer_imports_only_detectors_utils_and_training() -> None:
    """Checks that the CNN trainer, which runs on the GPU server, imports only detectors, utils and training."""
    offending = {
        module: others - {"detectors", "utils"} for module, others in _subpackage_imports("training").items()
        if module.startswith("training/cnn/") and module != "training/cnn/export.py"
    }
    assert {module: others for module, others in offending.items() if others} == {}


def test_training_and_calibration_import_neither_evaluation_nor_cli() -> None:
    """Checks that ieddet.training and ieddet.calibration import neither ieddet.evaluation nor ieddet.cli."""
    offending = {module: others & {"evaluation", "cli"} for module, others in _subpackage_imports("training").items()}
    offending["calibration.py"] = {
        name.split(".")[1] for name in _imported_modules(PACKAGE_ROOT / "calibration.py") if name.startswith("ieddet.")
    } & {"evaluation", "cli"}
    assert {module: others for module, others in offending.items() if others} == {}


def test_ensemble_imports_neither_evaluation_nor_cli() -> None:
    """Checks that ieddet.ensemble imports neither ieddet.evaluation, ieddet.calibration nor ieddet.cli."""
    offending = {module: others & {"evaluation", "calibration", "cli"} for module, others in _subpackage_imports("ensemble").items()}
    assert {module: others for module, others in offending.items() if others} == {}


def test_evaluation_imports_neither_pipelines_nor_cli() -> None:
    """Checks that ieddet.evaluation imports neither ieddet.pipelines nor ieddet.cli."""
    offending = {module: others & {"pipelines", "cli"} for module, others in _subpackage_imports("evaluation").items()}
    assert {module: others for module, others in offending.items() if others} == {}


@pytest.mark.parametrize("path", sorted(PACKAGE_ROOT.rglob("*.py")), ids=lambda p: p.relative_to(PACKAGE_ROOT).as_posix())
def test_package_imports_no_repository_folder(path: Path) -> None:
    """Checks that no module of ieddet imports scripts or tests."""
    roots = {name.split(".")[0] for name in _imported_modules(path)}
    assert not roots & {"scripts", "tests"}


def test_cnn_export_imports_outside_the_repository(tmp_path: Path) -> None:
    """Checks that ieddet.training.cnn.export imports from a folder outside the repository."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); import ieddet.training.cnn.export"],
        capture_output=True, text=True, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr


def test_no_drive_letter_paths_in_library_code() -> None:
    """Checks that no string constant of the package starts with a drive-letter path."""
    offenders = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and DRIVE_PATH.match(node.value):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT).as_posix()}:{node.lineno}: {node.value}")
    assert offenders == []
