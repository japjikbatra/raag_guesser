"""Select baseline hyperparameters on validation data only.

The script searches candidate settings using the training split, scores them
on the fixed validation split, then refits the selected setting on
train+validation. The test split is touched only for the final prediction
file; no test metric is used during selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from .checkpoints import save_sklearn_checkpoint
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (5, 10, 20, 30, 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--model", choices=("logistic", "mlp", "knn", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[271, 272, 273])
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def candidate_configs(model_name: str) -> list[dict[str, Any]]:
    if model_name == "logistic":
        return [{"C": value, "max_iter": 2000} for value in (0.01, 0.1, 1.0, 10.0)]
    if model_name == "mlp":
        return [
            {
                "hidden_layer_sizes": list(hidden_layers),
                "alpha": alpha,
                "max_iter": 1000,
                "batch_size": 32,
            }
            for hidden_layers in ((16,), (32,), (32, 16))
            for alpha in (1e-4, 1e-2)
        ]
    return [
        {"n_neighbors": neighbors, "weights": weights, "metric": "euclidean"}
        for neighbors in (1, 3, 5, 7)
        for weights in ("uniform", "distance")
    ]


def make_model(model_name: str, config: dict[str, Any], seed: int) -> Pipeline:
    if model_name == "logistic":
        estimator = LogisticRegression(random_state=seed, **config)
    elif model_name == "mlp":
        estimator = MLPClassifier(random_state=seed, early_stopping=False, **config)
    else:
        estimator = KNeighborsClassifier(**config)
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def metrics_for(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    top_indices = np.argsort(probabilities, axis=1)[:, -min(3, len(labels)):]
    top3 = np.mean([truth in set(row) for truth, row in zip(y, top_indices)])
    return {
        "macro_f1": float(f1_score(y, predictions, labels=np.arange(len(labels)), average="macro", zero_division=0)),
        "top1_accuracy": float(accuracy_score(y, predictions)),
        "top3_accuracy": float(top3),
    }


def json_config(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def tune_duration(
    corpus: str,
    duration: int,
    model_name: str,
    seeds: list[int],
    input_dir: Path,
    output_dir: Path,
    checkpoint_dir: Path,
) -> None:
    manifest = pd.read_csv(input_dir / "manifest.csv")
    data = np.load(input_dir / "features.npz", allow_pickle=False)
    X = np.asarray(data["X"], dtype=np.float32)
    selected = manifest[manifest["duration_sec"] == duration].copy()
    indices = selected["row_index"].to_numpy(dtype=int)
    X = X[indices]

    label_encoder = LabelEncoder()
    label_encoder.fit(manifest["raga_id"].astype(str))
    labels = label_encoder.classes_.tolist()
    y = label_encoder.transform(selected["raga_id"].astype(str))
    train_mask = selected["split"].eq("train").to_numpy()
    validation_mask = selected["split"].eq("validation").to_numpy()
    test_mask = selected["split"].eq("test").to_numpy()

    search_rows: list[dict[str, Any]] = []
    configurations = candidate_configs(model_name)
    for candidate_index, config in enumerate(configurations):
        for seed in seeds:
            model = make_model(model_name, config, seed)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X[train_mask], y[train_mask])
            elapsed = time.perf_counter() - start
            train_metrics = metrics_for(model, X[train_mask], y[train_mask], labels)
            validation_metrics = metrics_for(model, X[validation_mask], y[validation_mask], labels)
            estimator = model.named_steps["model"]
            search_rows.append(
                {
                    "candidate_index": candidate_index,
                    "seed": seed,
                    "config": json_config(config),
                    "train_macro_f1": train_metrics["macro_f1"],
                    "train_top1_accuracy": train_metrics["top1_accuracy"],
                    "validation_macro_f1": validation_metrics["macro_f1"],
                    "validation_top1_accuracy": validation_metrics["top1_accuracy"],
                    "validation_top3_accuracy": validation_metrics["top3_accuracy"],
                    "fit_time_sec": elapsed,
                    "convergence_warning": any(
                        isinstance(item.message, ConvergenceWarning) for item in caught
                    ),
                    "n_iter": (
                        np.asarray(estimator.n_iter_).tolist()
                        if hasattr(estimator, "n_iter_")
                        else ""
                    ),
                    "final_training_loss": (
                        float(estimator.loss_curve_[-1])
                        if hasattr(estimator, "loss_curve_")
                        else ""
                    ),
                }
            )

    search_frame = pd.DataFrame(search_rows)
    search_frame["config_key"] = search_frame["config"]
    aggregate = (
        search_frame.groupby(["candidate_index", "config_key"], as_index=False)
        .agg(
            mean_validation_macro_f1=("validation_macro_f1", "mean"),
            mean_validation_top1_accuracy=("validation_top1_accuracy", "mean"),
            mean_validation_top3_accuracy=("validation_top3_accuracy", "mean"),
            mean_train_macro_f1=("train_macro_f1", "mean"),
        )
        .sort_values(
            [
                "mean_validation_macro_f1",
                "mean_validation_top1_accuracy",
                "mean_validation_top3_accuracy",
            ],
            ascending=False,
        )
    )
    winner = aggregate.iloc[0]
    selected_config = json.loads(winner["config_key"])
    final_seed = seeds[0]

    final_model = make_model(model_name, selected_config, final_seed)
    refit_mask = train_mask | validation_mask
    final_model.fit(X[refit_mask], y[refit_mask])
    checkpoint_path = checkpoint_dir / f"{model_name}_duration_{duration}s.joblib"
    save_sklearn_checkpoint(
        checkpoint_path,
        final_model,
        {
            "corpus": corpus,
            "baseline_name": "tuned_baseline",
            "duration_sec": duration,
            "model": model_name,
            "class_names": label_encoder.classes_.tolist(),
            "selected_config": selected_config,
            "seeds_used_for_selection": seeds,
            "final_seed": final_seed,
            "fit_data": "train_plus_validation",
        },
    )

    class_ids = label_encoder.classes_.tolist()
    test_probabilities = final_model.predict_proba(X[test_mask])
    test_predictions = final_model.predict(X[test_mask])
    prediction_frame = selected.loc[test_mask, [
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
    prediction_frame["y_true"] = prediction_frame["raga_id"].astype(str)
    prediction_frame["y_pred"] = label_encoder.inverse_transform(test_predictions)
    for class_index, class_id in enumerate(class_ids):
        prediction_frame[f"prob_{class_id}"] = test_probabilities[:, class_index]

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(output_dir / f"predictions_{model_name}_{duration}s.csv", index=False)
    search_frame.drop(columns=["config_key"]).to_csv(
        output_dir / f"search_{model_name}_{duration}s.csv", index=False
    )
    aggregate.to_csv(output_dir / f"search_summary_{model_name}_{duration}s.csv", index=False)
    metadata = {
        "corpus": corpus,
        "duration_sec": duration,
        "model": model_name,
        "candidate_count": len(configurations),
        "seeds_used_for_selection": seeds,
        "final_seed": final_seed,
        "selected_config": selected_config,
        "selection_metric": "mean validation macro-F1, then mean validation top-1, then mean validation top-3",
        "n_train_for_selection": int(train_mask.sum()),
        "n_validation_for_selection": int(validation_mask.sum()),
        "n_train_plus_validation_for_final_fit": int(refit_mask.sum()),
        "n_test_predictions": int(test_mask.sum()),
        "test_metrics_used_for_selection": False,
        "normalization": "StandardScaler fitted on train for selection and train+validation for final refit",
        "checkpoint_path": str(checkpoint_path),
    }
    (output_dir / f"run_{model_name}_{duration}s.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "%s %ss selected %s with validation Macro-F1 %.3f",
        model_name,
        duration,
        json_config(selected_config),
        float(winner["mean_validation_macro_f1"]),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / args.corpus
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "tuned_baseline" / args.corpus
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / "tuned_baseline" / args.corpus
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    models = ("logistic", "mlp", "knn") if args.model == "all" else (args.model,)
    for model_name in models:
        for duration in args.durations:
            tune_duration(
                args.corpus,
                duration,
                model_name,
                args.seeds,
                input_dir,
                output_dir,
                checkpoint_dir,
            )


if __name__ == "__main__":
    main()
