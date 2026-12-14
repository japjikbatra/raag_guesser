"""Evaluate saved baseline predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--duration", type=int, choices=(5, 10, 20, 30, 60), required=True)
    parser.add_argument("--model", choices=("logistic", "mlp", "knn"), default="logistic")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def evaluate(args: argparse.Namespace) -> None:
    input_dir = args.input_dir or PROJECT_ROOT / "results" / "baseline" / args.corpus
    output_dir = args.output_dir or input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = input_dir / f"predictions_{args.model}_{args.duration}s.csv"
    frame = pd.read_csv(predictions_path)
    frame = frame[frame["split"] == args.split].copy()
    if frame.empty:
        raise ValueError(f"No {args.split} rows found in {predictions_path}")

    probability_columns = [column for column in frame.columns if column.startswith("prob_")]
    class_ids = [column.removeprefix("prob_") for column in probability_columns]
    probabilities = frame[probability_columns].to_numpy(dtype=float)
    y_true = frame["y_true"].astype(str).to_numpy()
    y_pred = frame["y_pred"].astype(str).to_numpy()

    top_k = min(3, len(class_ids))
    top_indices = np.argsort(probabilities, axis=1)[:, -top_k:]
    top_k_accuracy = float(
        np.mean([truth in {class_ids[index] for index in row} for truth, row in zip(y_true, top_indices)])
    )
    labels = class_ids
    metrics = {
        "corpus": args.corpus,
        "duration_sec": args.duration,
        "model": args.model,
        "split": args.split,
        "n_examples": int(len(frame)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "top_1_accuracy": float(accuracy_score(y_true, y_pred)),
        "top_3_accuracy": top_k_accuracy,
    }

    prefix = f"{args.model}_{args.duration}s_{args.split}"
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    pd.DataFrame({"raga_id": labels, "recall": recalls}).to_csv(
        output_dir / f"{prefix}_per_raga_recall.csv", index=False
    )
    pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels
    ).to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate(parse_args())
