# CLAUDE.md: ieddet

Public code of the IED detectors of a master's thesis (University of Genoa): three detectors, their
high-certainty ensemble, the commands from training to package, and the frozen packages
(`pretrained/`, `models-v1`). Read `README.md` and `docs/` first: `ARCHITECTURE.md` (layout,
layers, known limitations), `TRAINING.md`, `OUTPUTS.md`, `TESTING.md`.

## Rules

- **Frozen packages.** Never change a file under `pretrained/<package>/`: `pretrained/MANIFEST.json`
  records their SHA-256, and the CNN weights are a release asset checked against it. A change of
  detector output that affects the packages needs a new package build and a new release.
- **Detector output.** Behaviour-preserving changes leave `tests/integration/test_golden.py`
  green. A change that alters detector output regenerates the golden files deliberately
  (`python tests/data/make_golden.py`) and says so in the commit message.
- **Layers.** Respect the dependency table of `docs/ARCHITECTURE.md`; `tests/unit/test_import_isolation.py`
  checks it. No drive-letter paths in `src/`; every location is an argument or a configuration path.
- **Tests.** `python -m pytest` before every commit; `python -m pytest -m slow` after changes to
  training, calibration, selection or packaging. New tests that take more than a few seconds are
  marked `slow`.
- **Line endings.** `tests/data` is stored byte for byte (`.gitattributes`); edit files with tools
  that keep their line endings.
- **Style.** Google-style docstrings, type hints on every function, no emojis. Parameters are
  reported in docs as the code sets them.
- **Data.** The annotated dataset is never committed or redistributed
  (`scripts/make_annotated_dataset.py` rebuilds it); `data/` is ignored except its README. The
  pretrained packages, the release assets and `tests/data` are CC BY-NC 4.0; the code is MIT.
- **Git identity.** Commits use the noreply identity configured in this repository; never commit
  personal e-mail addresses or local paths.
