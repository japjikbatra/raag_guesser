"""Render saved confusion-matrix CSV files as readable PNG figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--duration", type=int, choices=(5, 10, 20, 30, 60), required=True)
    parser.add_argument("--model", choices=("logistic", "mlp", "knn"), default="logistic")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--input-dir", type=Path, default=None)
    return parser.parse_args()


def plot(args: argparse.Namespace) -> Path:
    input_dir = args.input_dir or PROJECT_ROOT / "results" / "baseline" / args.corpus
    matrix_path = input_dir / (
        f"{args.model}_{args.duration}s_{args.split}_confusion_matrix.csv"
    )
    matrix = pd.read_csv(matrix_path, index_col=0)

    predictions_path = input_dir / f"predictions_{args.model}_{args.duration}s.csv"
    predictions = pd.read_csv(predictions_path, usecols=["raga_id", "raga_name"])
    names = (
        predictions.drop_duplicates("raga_id")
        .set_index("raga_id")["raga_name"]
        .to_dict()
    )
    labels = [names.get(label, label) for label in matrix.index]

    figure, axis = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        matrix,
        cmap="Blues",
        annot=False,
        square=True,
        cbar_kws={"label": "Number of recordings"},
        ax=axis,
    )
    axis.set_title(
        f"{args.corpus} {args.model} confusion matrix ({args.duration}s, {args.split})"
    )
    axis.set_xlabel("Predicted raga")
    axis.set_ylabel("True raga")
    axis.set_xticklabels(labels, rotation=90, fontsize=7)
    axis.set_yticklabels(labels, rotation=0, fontsize=7)
    figure.tight_layout()

    output_path = input_dir / (
        f"{args.model}_{args.duration}s_{args.split}_confusion_matrix.png"
    )
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


if __name__ == "__main__":
    print(plot(parse_args()))
