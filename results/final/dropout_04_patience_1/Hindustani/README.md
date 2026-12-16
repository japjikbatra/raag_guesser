# Hindustani dropout 0.4, patience 1 CNN experiment

This result uses a small two-layer 2D CNN with 16 and 32 channels, circular pitch padding, and temporal-only pooling on frame-level raw-audio tonic-relative 120-bin chromagrams. Sequences were mean-pooled to 5 frames per second. Hyperparameters were selected on validation recordings; the selected model was refit on train plus validation before one final test evaluation.

- `baseline_summary.csv`: one row for the CNN at each duration.
  It includes test inference time in seconds and milliseconds per excerpt.
  It also includes train, validation, and test metrics.
- `validation_tuning.csv`: candidate settings and validation scores.
- `metrics_by_split.csv`: readable train/validation/test metric table.
- `per_raga_recall.csv`: final test recall by raga.
- `confusion_matrices.csv`: nonzero final test confusion counts.
- `confusion_matrix_cnn.png`: four-duration confusion-matrix figure.
- `run_config.json`: preprocessing and evaluation protocol.
