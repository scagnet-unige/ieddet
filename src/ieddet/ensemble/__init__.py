"""Score-level ensemble of detectors on the detection-rate scale.

transform: the rate transform (label-free calibration of a score to detections per channel-minute).
fusion: the fusion of the candidate events of several detectors.
package: ensemble packages, applied to new recordings by ieddet-classify.

This package does not import ieddet.evaluation, so classification does not load the evaluation.
"""
