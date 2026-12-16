# Hindustani multi-segment CNN experiment

This run uses non-overlapping windows throughout each recording. All windows from a recording inherit its recording-level split. The primary metrics aggregate segment probabilities per recording; segment-level metrics are saved separately. The primary checkpoint state has the highest validation Macro-F1; the reported test tables follow the documented evaluation protocol. The convolutional encoder can be loaded with `model.encode(x)` before the temporal pooling layer.
