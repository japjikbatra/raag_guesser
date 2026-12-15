"""Train a simple baseline on prepared 12-bin pitch histograms."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from .checkpoints import save_sklearn_checkpoint
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--duration", type=int, choices=(5, 10, 20, 30, 60), required=True)
    parser.add_argument("--model", choices=("logistic", "mlp", "knn"), default="logistic")
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def make_model(model_name: str, seed: int) -> Pipeline:
    if model_name == "logistic":
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
    elif model_name == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            batch_size=32,
            max_iter=300,
            random_state=seed,
            early_stopping=False,
        )
    else:
        estimator = KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="euclidean",
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def train_and_predict(args: argparse.Namespace) -> None:
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / args.corpus
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "baseline" / args.corpus
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / "legacy_baseline" / args.corpus
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(input_dir / "manifest.csv")
    data = np.load(input_dir / "features.npz", allow_pickle=False)
    X = np.asarray(data["X"], dtype=np.float32)
    if len(manifest) != len(X):
        raise ValueError("manifest.csv and features.npz have different row counts")

    selected = manifest[manifest["duration_sec"] == args.duration].copy()
    selected_indices = selected["row_index"].to_numpy(dtype=int)
    X_selected = X[selected_indices]

    label_encoder = LabelEncoder()
    label_encoder.fit(manifest["raga_id"].astype(str))
    y_selected = label_encoder.transform(selected["raga_id"].astype(str))

    train_mask = selected["split"].eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError("No training rows found")

    model = make_model(args.model, args.seed)
    start = time.perf_counter()
    model.fit(X_selected[train_mask], y_selected[train_mask])
    training_time_sec = time.perf_counter() - start
    checkpoint_path = checkpoint_dir / f"{args.model}_duration_{args.duration}s.joblib"
    save_sklearn_checkpoint(
        checkpoint_path,
        model,
        {
            "corpus": args.corpus,
            "baseline_name": "legacy_baseline",
            "duration_sec": args.duration,
            "model": args.model,
            "class_names": label_encoder.classes_.tolist(),
            "seed": args.seed,
            "fit_data": "train_only",
        },
    )

    prediction_frames: list[pd.DataFrame] = []
    class_ids = label_encoder.classes_.tolist()
    for split in ("validation", "test"):
        split_mask = selected["split"].eq(split).to_numpy()
        if not split_mask.any():
            continue
        start = time.perf_counter()
        probabilities = model.predict_proba(X_selected[split_mask])
        inference_time_sec = time.perf_counter() - start
        predictions = model.predict(X_selected[split_mask])
        frame = selected.loc[split_mask, [
            "row_index",
            "corpus",
            "mbid",
            "raga_id",
            "raga_name",
            "split",
            "duration_sec",
            "start_sec",
            "voiced_fraction",
        ]].copy()
        frame["y_true"] = frame["raga_id"].astype(str)
        frame["y_pred"] = label_encoder.inverse_transform(predictions)
        frame["inference_time_sec"] = inference_time_sec
        for class_index, class_id in enumerate(class_ids):
            frame[f"prob_{class_id}"] = probabilities[:, class_index]
        prediction_frames.append(frame)

    predictions_path = output_dir / f"predictions_{args.model}_{args.duration}s.csv"
    pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)

    estimator = model.named_steps["model"]
    metadata = {
        "corpus": args.corpus,
        "duration_sec": args.duration,
        "model": args.model,
        "seed": args.seed,
        "n_features": int(X.shape[1]),
        "n_train": int(train_mask.sum()),
        "n_validation": int((selected["split"] == "validation").sum()),
        "n_test": int((selected["split"] == "test").sum()),
        "training_time_sec": training_time_sec,
        "classes": class_ids,
        "normalization": "StandardScaler fitted on training rows only",
        "checkpoint_path": str(checkpoint_path),
    }
    if hasattr(estimator, "n_iter_"):
        metadata["n_iter"] = np.asarray(estimator.n_iter_).tolist()
    if hasattr(estimator, "loss_curve_"):
        metadata["final_training_loss"] = float(estimator.loss_curve_[-1])
    (output_dir / f"run_{args.model}_{args.duration}s.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Wrote predictions to %s", predictions_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_and_predict(parse_args())


if __name__ == "__main__":
    main()
