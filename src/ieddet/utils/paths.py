"""Package and checkout paths, and the resolution of configuration paths stored as parameter values.

Provides the package root (which holds the bundled feature-list YAML), the root of the checkout
when the package is installed in editable mode, and the resolution of configuration files stored
as parameter values (the LGBM feature-list YAML, a channel mask) from any working directory. This
module imports only the standard library, so configuration loaders can use it without importing
the numerical stack.
"""
from pathlib import Path

# Package folder (src/ieddet), which holds the bundled feature-list YAML
PACKAGE_ROOT: Path = Path(__file__).resolve().parents[1]
# Root of the checkout for an editable install (src/ieddet two levels down); outside a checkout it
# names a folder that holds none of the files looked up there
REPO_ROOT: Path = PACKAGE_ROOT.parents[1]
# Feature-list YAML bundled with the package, as stored in the parameters of LGBM runs
DEFAULT_FEATURES_YAML: str = "features.yaml"


def resolve_repo_path(path: str | Path) -> Path:
    """Resolves the location of a configuration file given by a stored parameter value.

    An absolute path is returned as given; a relative path is resolved against the working
    directory when the file exists there, otherwise against the root of the checkout.

    Args:
        path: Absolute or relative path of the configuration file.

    Returns:
        The resolved path (not checked for existence when it falls back to the checkout).
    """
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return REPO_ROOT / path


def resolve_features_yaml(path: str | Path = DEFAULT_FEATURES_YAML) -> Path:
    """Resolves the location of a feature-list YAML.

    An absolute path, or a relative path that exists in the working directory, is returned as
    given; a relative path present in the package folder (the default) resolves there.

    Args:
        path: Absolute or relative path of the feature-list YAML.

    Returns:
        The resolved path (the path as given when it is found nowhere).
    """
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    packaged = PACKAGE_ROOT / path
    return packaged if packaged.exists() else path
