"""Train Baseline 1.1 on four pitch12 windows per recording."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, recall_score

from .train_context_baseline import (
    candidate_configs,
    json_config,
    make_model,
    metrics_from_probabilities,
    plot_confusion_panels,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (15, 30, 60, 120)
MODELS = ("logistic", "mlp", "knn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline-name", default="baseline_1_1")
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Local ignored directory for reusable scikit-learn checkpoints.",
    )
    return parser.parse_args()


def aggregate(
    probabilities: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped_probabilities: list[np.ndarray] = []
    grouped_labels: list[int] = []
    grouped_ids: list[str] = []
    for recording_id in sorted(set(recording_ids)):
        mask = recording_ids == recording_id
        grouped_probabilities.append(probabilities[mask].mean(axis=0))
        grouped_labels.append(int(labels[mask][0]))
        grouped_ids.append(recording_id)
    return np.stack(grouped_probabilities), np.asarray(grouped_labels), np.asarray(grouped_ids)


def evaluate(
    model: Any,
    X: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray,
    class_count: int,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(X)
    recording_probabilities, recording_labels, grouped_ids = aggregate(
        probabilities, labels, recording_ids
    )
    recording_metrics, _ = metrics_from_probabilities(
        recording_probabilities, recording_labels, class_count
    )
    segment_metrics, _ = metrics_from_probabilities(probabilities, labels, class_count)
    return recording_metrics, segment_metrics, recording_probabilities, recording_labels, grouped_ids


def run(args: argparse.Namespace) -> None:
    durations = tuple(sorted(set(args.durations)))
    if set(durations) - set(DURATIONS):
        raise ValueError(f"Supported durations are {DURATIONS}")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_baseline_1_1"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / args.baseline_name / args.corpus
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / args.baseline_name / args.corpus
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(input_dir / "feature_table.csv")
    pitch_columns = [f"pitch12_{index:03d}" for index in range(12)]
    table = table[table["status"].eq("ok")].copy()
    table = table.sort_values(["recording_id", "duration_sec", "window_index"]).reset_index(drop=True)
    X = table[pitch_columns].to_numpy(dtype=np.float32)
    class_names = sorted(table["raga_name"].dropna().unique().tolist())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    y = table["raga_name"].map(class_to_index).to_numpy(dtype=np.int64)

    summary_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    segment_metric_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []
    recall_rows: list[dict[str, object]] = []
    matrix_rows: list[dict[str, object]] = []
    matrices_by_model: dict[str, dict[int, np.ndarray]] = {model: {} for model in args.models}

    for model_name in args.models:
        for duration in durations:
            selected = table[table["duration_sec"].eq(duration)].copy()
            train_mask = selected["split"].eq("train").to_numpy()
            validation_mask = selected["split"].eq("validation").to_numpy()
            test_mask = selected["split"].eq("test").to_numpy()
            indices = selected.index.to_numpy()
            X_selected = X[indices]
            y_selected = y[indices]
            selected_ids = selected["recording_id"].astype(str).to_numpy()
            selected_config: dict[str, Any] | None = None
            selected_validation: dict[str, float] | None = None
            selected_train: dict[str, float] | None = None
            for candidate_index, config in enumerate(candidate_configs(model_name)):
                model = make_model(model_name, config, args.seed + candidate_index)
                model.fit(X_selected[train_mask], y_selected[train_mask])
                train_metrics, _, _, train_labels, _ = evaluate(
                    model, X_selected[train_mask], y_selected[train_mask], selected_ids[train_mask], len(class_names)
                )
                validation_metrics, _, _, validation_labels, _ = evaluate(
                    model, X_selected[validation_mask], y_selected[validation_mask], selected_ids[validation_mask], len(class_names)
                )
                tuning_rows.append({
                    "duration_sec": duration,
                    "model": model_name,
                    "candidate_index": candidate_index,
                    "config": json_config(config),
                    "train_recording_macro_f1": train_metrics["macro_f1"],
                    "validation_recording_macro_f1": validation_metrics["macro_f1"],
                    "validation_recording_top1_accuracy": validation_metrics["top1_accuracy"],
                    "validation_recording_top3_accuracy": validation_metrics["top3_accuracy"],
                    "selected": 0,
                })
                key = (validation_metrics["macro_f1"], validation_metrics["top1_accuracy"], validation_metrics["top3_accuracy"], -candidate_index)
                if selected_validation is None or key > (selected_validation["macro_f1"], selected_validation["top1_accuracy"], selected_validation["top3_accuracy"], -int(selected_config["candidate_index"])):
                    selected_config = {**config, "candidate_index": candidate_index}
                    selected_validation = validation_metrics
                    selected_train = train_metrics
            assert selected_config is not None and selected_validation is not None and selected_train is not None
            for row in tuning_rows:
                if row["duration_sec"] == duration and row["model"] == model_name:
                    row["selected"] = int(row["candidate_index"] == selected_config["candidate_index"])

            final_model = make_model(model_name, {key: value for key, value in selected_config.items() if key != "candidate_index"}, args.seed + duration)
            combined_mask = train_mask | validation_mask
            fit_start = time.perf_counter()
            final_model.fit(X_selected[combined_mask], y_selected[combined_mask])
            fit_time = time.perf_counter() - fit_start
            checkpoint_path = checkpoint_dir / f"{model_name}_duration_{duration}s.joblib"
            joblib.dump(
                {
                    "estimator": final_model,
                    "corpus": args.corpus,
                    "baseline_name": args.baseline_name,
                    "model": model_name,
                    "duration_sec": duration,
                    "feature_columns": pitch_columns,
                    "class_names": class_names,
                    "selected_config": selected_config,
                    "seed": args.seed + duration,
                    "fit_data": "train_plus_validation",
                },
                checkpoint_path,
            )
            split_outputs: dict[str, tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]] = {}
            inference_time = 0.0
            for split_name, mask in (("train", train_mask), ("validation", validation_mask), ("test", test_mask)):
                start = time.perf_counter()
                result = evaluate(final_model, X_selected[mask], y_selected[mask], selected_ids[mask], len(class_names))
                elapsed = time.perf_counter() - start
                if split_name == "test":
                    inference_time = elapsed
                split_outputs[split_name] = result
                recording_metrics, segment_metrics, _, _, grouped_ids = result
                metric_rows.append({"baseline": args.baseline_name, "corpus": args.corpus, "feature_group": "pitch12_four_windows", "model": model_name, "duration_sec": duration, "split": split_name, "evaluation_unit": "recording", "n_windows": int(mask.sum()), "n_recordings": len(grouped_ids), **recording_metrics})
                segment_metric_rows.append({"baseline": args.baseline_name, "corpus": args.corpus, "feature_group": "pitch12_four_windows", "model": model_name, "duration_sec": duration, "split": split_name, "evaluation_unit": "window", "n_windows": int(mask.sum()), "n_recordings": len(grouped_ids), **segment_metrics})

            test_recording, test_segment, test_probabilities, test_labels, test_ids = split_outputs["test"]
            test_predictions = np.argmax(test_probabilities, axis=1)
            matrix = confusion_matrix(test_labels, test_predictions, labels=np.arange(len(class_names)))
            matrices_by_model[model_name][duration] = matrix
            for true_index, true_name in enumerate(class_names):
                for predicted_index, predicted_name in enumerate(class_names):
                    if matrix[true_index, predicted_index]:
                        matrix_rows.append({"model": model_name, "duration_sec": duration, "true_raga": true_name, "predicted_raga": predicted_name, "count": int(matrix[true_index, predicted_index])})
            recalls = recall_score(test_labels, test_predictions, labels=np.arange(len(class_names)), average=None, zero_division=0)
            recall_rows.extend({"model": model_name, "duration_sec": duration, "raga_name": name, "recall": float(value)} for name, value in zip(class_names, recalls))
            summary_rows.append({
                "feature_group": "pitch12_four_windows",
                "model": model_name,
                "duration_sec": duration,
                "n_features": 12,
                "n_train_windows": int(train_mask.sum()),
                "n_validation_windows": int(validation_mask.sum()),
                "n_test_windows": int(test_mask.sum()),
                "n_train_recordings": int(selected.loc[train_mask, "recording_id"].nunique()),
                "n_validation_recordings": int(selected.loc[validation_mask, "recording_id"].nunique()),
                "n_test_recordings": int(selected.loc[test_mask, "recording_id"].nunique()),
                "selected_config": json_config(selected_config),
                "fit_time_sec": fit_time,
                "test_inference_time_sec": inference_time,
                "test_inference_ms_per_window": inference_time / max(1, int(test_mask.sum())) * 1000.0,
                "checkpoint_path": str(checkpoint_path),
                "train_macro_f1": split_outputs["train"][0]["macro_f1"],
                "validation_macro_f1": split_outputs["validation"][0]["macro_f1"],
                "test_macro_f1": test_recording["macro_f1"],
                "test_macro_precision": test_recording["macro_precision"],
                "test_macro_recall": test_recording["macro_recall"],
                "test_top1_accuracy": test_recording["top1_accuracy"],
                "test_top3_accuracy": test_recording["top3_accuracy"],
                "test_segment_macro_f1": test_segment["macro_f1"],
            })
            LOGGER.info("%s %ds %s: recording-level test Macro-F1 %.3f", args.corpus, duration, model_name, test_recording["macro_f1"])

    pd.DataFrame(summary_rows).to_csv(output_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(segment_metric_rows).to_csv(output_dir / "segment_metrics_by_split.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "validation_tuning.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    for model_name, matrices in matrices_by_model.items():
        plot_confusion_panels(output_dir, model_name, matrices, class_names, args.corpus)
    combined_path = output_dir.parent.parent / f"{args.baseline_name}_metrics_by_split.csv"
    pd.DataFrame(metric_rows).sort_values(["corpus", "model", "duration_sec", "split"]).to_csv(combined_path, index=False)
    run_config = {
        "corpus": args.corpus,
        "baseline_name": args.baseline_name,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "feature_group": "four non-overlapping windows of 12-bin tonic-relative pitch histograms",
        "models": args.models,
        "seed": args.seed,
        "recording_split_policy": "all windows inherit the complete recording split",
        "training_examples": "each window is a separate training example",
        "evaluation_primary": "mean window probabilities per recording",
        "validation_selection": "recording-level validation Macro-F1, then Top-1 and Top-3",
        "final_fit": "selected configuration refit on train plus validation",
        "test_used_for_selection": False,
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_policy": "one local .joblib checkpoint per model and duration; checkpoints are ignored by Git",
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        f"# {args.corpus} Baseline 1.1\n\n"
        "This run uses up to four fixed non-overlapping windows per recording. "
        "Each window is a separate pitch12 training example, while primary "
        "metrics average window probabilities at the recording level.\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
