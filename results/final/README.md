# Final baseline results

This directory contains the compact public-facing result set for the current
Hindustani control experiment.

The model is logistic regression trained on the official 12-bin,
tonic-relative pitch histograms. Hyperparameters were selected on the fixed
validation split, the selected model was refit on training plus validation, and
the test set was evaluated afterward.

The five durations use the same deterministic recording-level anchors:
5, 10, 20, 30, and 60 seconds.
