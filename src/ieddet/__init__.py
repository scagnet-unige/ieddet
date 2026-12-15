"""Automatic detection of interictal epileptiform discharges (IEDs) in intracranial EEG.

Subpackages and modules, from the base layer up:

- utils: BIDS naming and metadata, signal processing, features, output formats, paths and block
  processing; imports no other subpackage.
- detectors: the detectors (EnvelopeDetector, LGBMDetector, CNNResNetDetector) on the shared
  BaseIEDDetector interface; imports utils only.
- pipelines: dataset-level runs (classification with pretrained packages, leave-one-subject-out);
  imports detectors and utils.
- ensemble: the detection-rate transform, the score fusion and the ensemble packages; used by
  classification, so it imports neither evaluation nor calibration.
- calibration: the detection-rate copy of a leave-one-subject-out run (ieddet-calibrate).
- training: the subject folds, the LightGBM trainer, the CNN trainer and the export of its outputs
  as scored runs (ieddet-train, ieddet-calibrate cnn); the CNN trainer imports detectors and utils
  only, so that it runs on a GPU server.
- evaluation: the evaluation protocol and the operating points (ieddet-select).
- cli: the command-line entry points (ieddet-classify; ieddet-train, ieddet-calibrate,
  ieddet-select and ieddet-package, the steps from an annotated dataset to a package).

The definitions shared by the outputs and the evaluation (the readers of the long event table and
the collapse of channel events into onsets) live in utils (docs/ARCHITECTURE.md). The package never
imports the scripts or the tests, which import it (tests/unit/test_import_isolation.py).
"""

__version__: str = "1.0.0"
