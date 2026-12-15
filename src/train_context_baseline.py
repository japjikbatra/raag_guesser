"""Run the compact Hindustani context-v2 pitch12 baseline comparison.

The experiment compares logistic regression, a small MLP, and kNN using the
same 12-bin tonic-relative pitch histogram. Hyperparameters are selected on
the fixed validation split for each duration and model. The selected model is
then refit on train plus validation and evaluated once on the test split.

Run from the repository root::

    ./.venv/bin/python -m src.train_context_baseline

Only compact aggregate results are written. The older baseline outputs are not
modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from .checkpoints import save_sklearn_checkpoint
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "Hindustani_context_v2"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "final" / "baseline_1" / "Hindustani"
DURATIONS = (15, 30, 60, 120)
MODELS = ("logistic", "mlp", "knn")


def write_combined_metrics_table(output_dir: Path) -> None:
    """Combine the per-corpus split tables into one compact baseline table."""
    final_dir = output_dir.parent.parent
    frames = []
    for corpus_name in ("Hindustani", "Carnatic"):
        metrics_path = final_dir / "baseline_1" / corpus_name / "metrics_by_split.csv"
        if metrics_path.exists():
            frame = pd.read_csv(metrics_path)
            frame.insert(0, "baseline", "baseline_1")
            frames.append(frame)
    if frames:
        pd.concat(frames, ignore_index=True).sort_values(
            ["corpus", "model", "duration_sec", "split"]
        ).to_csv(final_dir / "baseline_1_metrics_by_split.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def candidate_configs(model_name: str) -> list[dict[str, Any]]:
    if model_name == "logistic":
        return [{"C": value, "max_iter": 2000} for value in (0.01, 0.1, 1.0, 10.0, 100.0)]
    if model_name == "mlp":
        return [
            {
                "hidden_layer_sizes": list(hidden_layers),
                "alpha": alpha,
                "batch_size": 32,
                "max_iter": 1000,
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
        estimator = MLPClassifier(
            random_state=seed,
            activation="relu",
            solver="adam",
            early_stopping=False,
            **config,
        )
    else:
        estimator = KNeighborsClassifier(**config)
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def metrics_from_probabilities(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    class_count: int,
) -> tuple[dict[str, float], np.ndarray]:
    y_pred = np.argmax(probabilities, axis=1)
    top_k = min(3, class_count)
    top_indices = np.argsort(probabilities, axis=1)[:, -top_k:]
    labels = np.arange(class_count)
    metrics = {
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": float(
            np.mean(
                [truth in set(row) for truth, row in zip(y_true, top_indices)]
            )
        ),
    }
    return metrics, y_pred


def json_config(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True)


def load_dataset(
    input_dir: Path,
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    table = pd.read_csv(input_dir / "feature_table.csv")
    pitch_columns = [f"pitch12_{index:03d}" for index in range(12)]
    missing = [column for column in pitch_columns if column not in table.columns]
    if missing:
        raise ValueError(f"Missing pitch12 columns: {missing}")
    # The full table has one row per recording-duration pair, so uniqueness is
    # checked with the complete excerpt key rather than recording_id alone.
    if table.duplicated(["recording_id", "requested_duration_sec"]).any():
        raise ValueError("Duplicate recording-duration rows found")
    eligible = table["common_eligible"].astype(int).astype(bool).to_numpy()
    X = table[pitch_columns].to_numpy(dtype=np.float32)
    feature_eligible = eligible & np.isfinite(X).all(axis=1)
    if not feature_eligible.any():
        raise ValueError("No eligible rows contain finite pitch12 values")
    return table, pitch_columns, X, feature_eligible


def choose_configuration(
    table: pd.DataFrame,
    X: np.ndarray,
    feature_eligible: np.ndarray,
    duration: int,
    model_name: str,
    seed: int,
    class_names: list[str],
    class_to_index: dict[str, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    duration_mask = (
        table["requested_duration_sec"].eq(duration)
        & feature_eligible
    ).to_numpy()
    train_mask = duration_mask & table["split"].eq("train").to_numpy()
    validation_mask = duration_mask & table["split"].eq("validation").to_numpy()
    y = table["raga_name"].map(class_to_index).to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    configs = candidate_configs(model_name)
    for candidate_index, config in enumerate(configs):
        model = make_model(model_name, config, seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X[train_mask], y[train_mask])
        train_probabilities = model.predict_proba(X[train_mask])
        validation_probabilities = model.predict_proba(X[validation_mask])
        train_metrics, _ = metrics_from_probabilities(
            train_probabilities, y[train_mask], len(class_names)
        )
        validation_metrics, _ = metrics_from_probabilities(
            validation_probabilities, y[validation_mask], len(class_names)
        )
        rows.append(
            {
                "duration_sec": duration,
                "model": model_name,
                "candidate_index": candidate_index,
                "config": json_config(config),
                "train_macro_f1": train_metrics["macro_f1"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "validation_top1_accuracy": validation_metrics["top1_accuracy"],
                "validation_top3_accuracy": validation_metrics["top3_accuracy"],
                "convergence_warning": any(
                    isinstance(item.message, ConvergenceWarning) for item in caught
                ),
            }
        )
    winner = max(
        rows,
        key=lambda row: (
            row["validation_macro_f1"],
            row["validation_top1_accuracy"],
            row["validation_top3_accuracy"],
            -row["candidate_index"],
        ),
    )
    for row in rows:
        row["selected"] = int(row is winner)
    return json.loads(winner["config"]), rows


def fit_and_evaluate(
    table: pd.DataFrame,
    X: np.ndarray,
    feature_eligible: np.ndarray,
    duration: int,
    model_name: str,
    config: dict[str, Any],
    seed: int,
    class_names: list[str],
    class_to_index: dict[str, int],
    checkpoint_path: Path | None = None,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, float]],
]:
    duration_mask = (
        table["requested_duration_sec"].eq(duration)
        & feature_eligible
    ).to_numpy()
    train_mask = duration_mask & table["split"].eq("train").to_numpy()
    validation_mask = duration_mask & table["split"].eq("validation").to_numpy()
    test_mask = duration_mask & table["split"].eq("test").to_numpy()
    y = table["raga_name"].map(class_to_index).to_numpy(dtype=int)
    selection_model = make_model(model_name, config, seed)
    selection_model.fit(X[train_mask], y[train_mask])
    train_metrics, _ = metrics_from_probabilities(
        selection_model.predict_proba(X[train_mask]),
        y[train_mask],
        len(class_names),
    )
    validation_metrics, _ = metrics_from_probabilities(
        selection_model.predict_proba(X[validation_mask]),
        y[validation_mask],
        len(class_names),
    )

    model = make_model(model_name, config, seed)
    start = time.perf_counter()
    model.fit(X[train_mask | validation_mask], y[train_mask | validation_mask])
    fit_time = time.perf_counter() - start
    if checkpoint_path is not None:
        save_sklearn_checkpoint(
            checkpoint_path,
            model,
            {
                "corpus": str(table["corpus"].dropna().iloc[0]),
                "baseline_name": "baseline_1",
                "duration_sec": duration,
                "model": model_name,
                "feature_columns": [f"pitch12_{index:03d}" for index in range(12)],
                "class_names": class_names,
                "selected_config": config,
                "seed": seed,
                "fit_data": "train_plus_validation",
            },
        )
    start = time.perf_counter()
    test_probabilities = model.predict_proba(X[test_mask])
    inference_time = time.perf_counter() - start
    test_metrics, test_predictions = metrics_from_probabilities(
        test_probabilities, y[test_mask], len(class_names)
    )
    test_true = y[test_mask]
    matrix = confusion_matrix(
        test_true,
        test_predictions,
        labels=np.arange(len(class_names)),
    )
    recalls = recall_score(
        test_true,
        test_predictions,
        labels=np.arange(len(class_names)),
        average=None,
        zero_division=0,
    )
    summary = {
        "feature_group": "pitch12",
        "model": model_name,
        "duration_sec": duration,
        "n_features": 12,
        "n_train": int(train_mask.sum()),
        "n_validation": int(validation_mask.sum()),
        "n_test": int(test_mask.sum()),
        "selected_config": json_config(config),
        "fit_time_sec": fit_time,
        "test_inference_time_sec": inference_time,
        "test_inference_ms_per_excerpt": 1000.0 * inference_time / max(1, int(test_mask.sum())),
        "train_macro_f1": train_metrics["macro_f1"],
        "train_macro_precision": train_metrics["macro_precision"],
        "train_macro_recall": train_metrics["macro_recall"],
        "train_top1_accuracy": train_metrics["top1_accuracy"],
        "train_top3_accuracy": train_metrics["top3_accuracy"],
        "validation_macro_f1": validation_metrics["macro_f1"],
        "validation_macro_precision": validation_metrics["macro_precision"],
        "validation_macro_recall": validation_metrics["macro_recall"],
        "validation_top1_accuracy": validation_metrics["top1_accuracy"],
        "validation_top3_accuracy": validation_metrics["top3_accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_macro_precision": test_metrics["macro_precision"],
        "test_macro_recall": test_metrics["macro_recall"],
        "test_top1_accuracy": test_metrics["top1_accuracy"],
        "test_top3_accuracy": test_metrics["top3_accuracy"],
    }
    if checkpoint_path is not None:
        summary["checkpoint_path"] = str(checkpoint_path)
    split_metrics = {
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
    }
    recall_rows = [
        {
            "model": model_name,
            "duration_sec": duration,
            "raga_name": class_names[index],
            "recall": float(value),
        }
        for index, value in enumerate(recalls)
    ]
    matrix_rows = [
        {
            "model": model_name,
            "duration_sec": duration,
            "true_raga": class_names[true_index],
            "predicted_raga": class_names[pred_index],
            "count": int(matrix[true_index, pred_index]),
        }
        for true_index in range(len(class_names))
        for pred_index in range(len(class_names))
        if matrix[true_index, pred_index] != 0
    ]
    return summary, recall_rows, matrix_rows, split_metrics


def plot_confusion_panels(
    output_dir: Path,
    model_name: str,
    matrices: dict[int, np.ndarray],
    class_names: list[str],
    corpus: str,
) -> None:
    figure, axes = plt.subplots(
        1,
        len(matrices),
        figsize=(22, 6),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    image = None
    for axis, duration in zip(axes, sorted(matrices)):
        image = axis.imshow(matrices[duration], cmap="Blues", vmin=0, vmax=2)
        axis.set_title(f"{duration}s")
        axis.set_xticks(np.arange(len(class_names)))
        axis.set_yticks(np.arange(len(class_names)))
        axis.set_xticklabels(class_names, rotation=90, fontsize=5)
        axis.set_yticklabels(class_names, fontsize=5)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
    assert image is not None
    figure.colorbar(image, ax=axes.tolist(), label="Test examples", shrink=0.8)
    figure.suptitle(f"{corpus} pitch12 baseline confusion matrices: {model_name}")
    figure.savefig(output_dir / f"confusion_matrix_{model_name}.png", dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    durations = tuple(sorted(set(args.durations)))
    invalid = set(durations) - set(DURATIONS)
    if invalid:
        raise ValueError(f"Unsupported durations: {sorted(invalid)}")
    table, _, X, feature_eligible = load_dataset(args.input_dir)
    corpora = sorted(table["corpus"].dropna().unique().tolist())
    if len(corpora) != 1:
        raise ValueError(f"Expected one corpus in the feature table, found: {corpora}")
    corpus = corpora[0]
    class_names = sorted(table["raga_name"].dropna().unique().tolist())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / "baseline_1" / corpus
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    split_metric_rows: list[dict[str, Any]] = []
    matrices_by_model: dict[str, dict[int, np.ndarray]] = {model: {} for model in args.models}

    for model_name in args.models:
        for duration in durations:
            config, tuning = choose_configuration(
                table,
                X,
                feature_eligible,
                duration,
                model_name,
                args.seed,
                class_names,
                class_to_index,
            )
            tuning_rows.extend(tuning)
            selected_tuning = next(row for row in tuning if row["selected"] == 1)
            summary, recalls, matrix, split_metrics = fit_and_evaluate(
                table,
                X,
                feature_eligible,
                duration,
                model_name,
                config,
                args.seed,
                class_names,
                class_to_index,
                checkpoint_dir / f"{model_name}_duration_{duration}s.joblib",
            )
            summary["validation_macro_f1"] = selected_tuning["validation_macro_f1"]
            summary["validation_top1_accuracy"] = selected_tuning[
                "validation_top1_accuracy"
            ]
            summary["validation_top3_accuracy"] = selected_tuning[
                "validation_top3_accuracy"
            ]
            summary["selected_convergence_warning"] = bool(
                selected_tuning["convergence_warning"]
            )
            summary_rows.append(summary)
            recall_rows.extend(recalls)
            matrix_rows.extend(matrix)
            for split_name, metrics in split_metrics.items():
                split_metric_rows.append(
                    {
                        "corpus": corpus,
                        "feature_group": "pitch12",
                        "model": model_name,
                        "duration_sec": duration,
                        "split": split_name,
                        "n_samples": int(
                            summary[
                                {
                                    "train": "n_train",
                                    "validation": "n_validation",
                                    "test": "n_test",
                                }[split_name]
                            ]
                        ),
                        "macro_f1": metrics["macro_f1"],
                        "macro_precision": metrics["macro_precision"],
                        "macro_recall": metrics["macro_recall"],
                        "top1_accuracy": metrics["top1_accuracy"],
                        "top3_accuracy": metrics["top3_accuracy"],
                    }
                )
            matrices_by_model[model_name][duration] = np.zeros(
                (len(class_names), len(class_names)), dtype=int
            )
            for row in matrix:
                true_index = class_to_index[row["true_raga"]]
                pred_index = class_to_index[row["predicted_raga"]]
                matrices_by_model[model_name][duration][true_index, pred_index] = row["count"]
            LOGGER.info(
                "%s %ss: selected %s; test Macro-F1 %.3f",
                model_name,
                duration,
                json_config(config),
                summary["test_macro_f1"],
            )

    model_order = {name: index for index, name in enumerate(MODELS)}
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame["_model_order"] = summary_frame["model"].map(model_order)
    summary_frame.sort_values(["_model_order", "duration_sec"]).drop(
        columns="_model_order"
    ).to_csv(output_dir / "baseline_summary.csv", index=False)
    tuning_frame = pd.DataFrame(tuning_rows)
    tuning_frame["_model_order"] = tuning_frame["model"].map(model_order)
    tuning_frame.sort_values(
        ["_model_order", "duration_sec", "selected", "candidate_index"],
        ascending=[True, True, False, True],
    ).drop(columns="_model_order").to_csv(
        output_dir / "validation_tuning.csv", index=False
    )
    pd.DataFrame(recall_rows).sort_values(
        ["model", "duration_sec", "raga_name"]
    ).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(matrix_rows).sort_values(
        ["model", "duration_sec", "true_raga", "predicted_raga"]
    ).to_csv(output_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(split_metric_rows).sort_values(
        ["model", "duration_sec", "split"]
    ).to_csv(output_dir / "metrics_by_split.csv", index=False)
    write_combined_metrics_table(output_dir)
    for model_name, matrices in matrices_by_model.items():
        plot_confusion_panels(output_dir, model_name, matrices, class_names, corpus)

    run_config = {
        "corpus": corpus,
        "input_dir": str(args.input_dir),
        "feature_group": "pitch12",
        "durations_sec": list(durations),
        "models": list(args.models),
        "seed": args.seed,
        "validation_selection": "validation Macro-F1, then validation Top-1, then validation Top-3",
        "final_fit": "selected configuration refit on train plus validation",
        "test_used_for_selection": False,
        "standardization": "StandardScaler fitted inside each pipeline on training rows for selection and train+validation rows for final fit",
        "runtime_definition": "test_inference_time_sec and test_inference_ms_per_excerpt measure model prediction on already-loaded test features; preprocessing and training are excluded",
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "feature_eligibility": "Rows with nonfinite pitch12 values are excluded from the duration-specific model split; common_eligible remains the audio-duration check",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_policy": "one local .joblib checkpoint per model and duration; checkpoints are ignored by Git",
        "nonfinite_pitch12_rows_excluded": int(
            (
                table["common_eligible"].astype(int).astype(bool)
                & ~feature_eligible
            ).sum()
        ),
        "outputs": [
            "baseline_summary.csv",
            "validation_tuning.csv",
            "per_raga_recall.csv",
            "confusion_matrices.csv",
            "metrics_by_split.csv",
            "results/final/baseline_1_metrics_by_split.csv",
            "confusion_matrix_logistic.png",
            "confusion_matrix_mlp.png",
            "confusion_matrix_knn.png",
        ],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        f"# {corpus} context-v2 pitch12 baseline\n\n"
        "This compact result compares logistic regression, a small MLP, and kNN "
        "using the same 12-bin tonic-relative pitch histogram. Hyperparameters "
        "were selected on the fixed validation recordings. The selected model "
        "was refit on train plus validation before one final test evaluation. "
        "The test set was not used for selection.\n\n"
        "Rows with nonfinite pitch12 values were excluded from the affected "
        "duration-specific split and recorded in `run_config.json`.\n\n"
        "- `baseline_summary.csv`: one intuitive row per model and duration.\n"
        "  It includes test inference time in seconds and milliseconds per excerpt.\n"
        "  It also includes train, validation, and test metrics.\n"
        "- `validation_tuning.csv`: compact candidate settings and validation scores.\n"
        "- `metrics_by_split.csv`: readable train/validation/test metric table.\n"
        "- `per_raga_recall.csv`: final test recall by raga.\n"
        "- `confusion_matrices.csv`: nonzero final test confusion counts.\n"
        "- `confusion_matrix_*.png`: one four-duration figure per model.\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
