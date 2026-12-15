"""Trainer of the CNN detector (ResNet18 on time-frequency scalograms).

Stages, run by ieddet-train cnn (run) on a YAML configuration (config): cache (scalograms and
training windows, cache), train (fold models, train and data), predict (raw window probabilities
of every fold model, infer), report (result tables, report) and final (deployment model, final).
The trainer imports ieddet.detectors, ieddet.utils and ieddet.training.folds only, so that it runs
on a GPU server; ieddet.training.cnn.export turns its outputs into scored runs.
"""
