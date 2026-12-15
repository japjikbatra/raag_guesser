# Hindustani context-v2 pitch12 baseline

This compact result compares logistic regression, a small MLP, and kNN using the same 12-bin tonic-relative pitch histogram. Hyperparameters were selected on the fixed validation recordings. The selected model was refit on train plus validation before one final test evaluation. The test set was not used for selection.

Rows with nonfinite pitch12 values were excluded from the affected duration-specific split and recorded in `run_config.json`.

- `baseline_summary.csv`: one intuitive row per model and duration.
- `validation_tuning.csv`: compact candidate settings and validation scores.
- `per_raga_recall.csv`: final test recall by raga.
- `confusion_matrices.csv`: nonzero final test confusion counts.
- `confusion_matrix_*.png`: one four-duration figure per model.
