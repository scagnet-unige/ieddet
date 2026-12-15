"""Files published with the repository hold no local paths and no personal addresses.

Every text file of the repository (data/, caches and the git folder excluded) is scanned for the
absolute paths of the computer the code was written on (a user folder other than the example
C:/Users/me, the thesis folders), for the names of the private repositories of the thesis, and
for e-mail addresses other than a GitHub noreply address. This file, which names the patterns, is
not scanned.
"""
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIPPED_DIRS: frozenset[str] = frozenset({".git", "data", "__pycache__", ".pytest_cache", "build", "dist", ".ipynb_checkpoints"})
TEXT_SUFFIXES: frozenset[str] = frozenset({".py", ".md", ".yaml", ".yml", ".json", ".toml", ".cff", ".txt", ".tsv", ".csv", ".ipynb", ".cfg", ""})
FORBIDDEN: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!me\b)\w+", re.IGNORECASE),
    re.compile(r"TESI_(FINAL|DATA)|AA_clean|HEAVY_RUNS_RUNNING_OUTPUT", re.IGNORECASE),
    re.compile(r"[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+(\.[\w-]+)+\.[a-z]{2,}", re.IGNORECASE),
)


def _text_files() -> list[Path]:
    """Lists the text files of the repository outside the skipped folders.

    Returns:
        Sorted paths of the files whose suffix is in TEXT_SUFFIXES.
    """
    files = []
    for path in REPO_ROOT.rglob("*"):
        relative = path.relative_to(REPO_ROOT)
        if any(part in SKIPPED_DIRS for part in relative.parts[:-1]) or relative.parts[0] in SKIPPED_DIRS:
            continue
        if path == Path(__file__).resolve():
            continue
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size < 50_000_000:
            files.append(path)
    return sorted(files)


def test_no_local_paths_or_addresses() -> None:
    """No text file of the repository matches a pattern of FORBIDDEN."""
    offenders = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN:
            for match in pattern.finditer(text):
                offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {match.group(0)!r}")
    assert not offenders, "\n".join(offenders[:50])
