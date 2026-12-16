"""Train the first contiguous pitch-event n-gram baseline.

The n-gram vocabulary and TF-IDF statistics are learned from training windows
only. A multinomial logistic regression is selected using recording-level
validation Macro-F1, then refit on train plus validation. Test results are
computed once at the end and primary metrics aggregate window probabilities by
source recording.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from .checkpoints import save_sklearn_checkpoint
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train_context_cnn import write_combined_metrics_table


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (15, 30, 60, 120)
CANDIDATE_C = (0.01, 0.1, 1.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline-name", default="baseline_3_ngram")
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--ngram-size", type=int, default=3)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument(
        "--candidate-c",
        type=float,
        nargs="+",
        default=list(CANDIDATE_C),
        help="Candidate logistic-regression C values searched on validation data.",
    )
    parser.add_argument(
        "--selection-unit",
        choices=("recording", "segment"),
        default="recording",
        help="Unit used for validation hyperparameter selection and primary metrics.",
    )
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def metrics(probabilities: np.ndarray, labels: np.ndarray, class_count: int) -> dict[str, float]:
    predictions = np.argmax(probabilities, axis=1)
    top = np.argsort(probabilities, axis=1)[:, -min(3, class_count):]
    class_labels = np.arange(class_count)
    return {
        "macro_f1": float(f1_score(labels, predictions, labels=class_labels, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(labels, predictions, labels=class_labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, labels=class_labels, average="macro", zero_division=0)),
        "top1_accuracy": float(accuracy_score(labels, predictions)),
        "top3_accuracy": float(np.mean([truth in row for truth, row in zip(labels, top)])),
    }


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
    model: LogisticRegression,
    transformer: TfidfTransformer,
    vectorizer: CountVectorizer,
    texts: pd.Series,
    labels: np.ndarray,
    recording_ids: np.ndarray,
    class_count: int,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    transformed = transformer.transform(vectorizer.transform(texts))
    probabilities = model.predict_proba(transformed)
    recording_probabilities, recording_labels, grouped_ids = aggregate(probabilities, labels, recording_ids)
    return (
        metrics(recording_probabilities, recording_labels, class_count),
        metrics(probabilities, labels, class_count),
        recording_probabilities,
        recording_labels,
        grouped_ids,
    )


def plot_confusion(output_dir: Path, matrices: dict[int, np.ndarray], class_names: list[str], corpus: str) -> None:
    figure, axes = plt.subplots(1, len(matrices), figsize=(22, 6), constrained_layout=True)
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
    figure.colorbar(image, ax=axes.tolist(), label="Test recordings", shrink=0.8)
    figure.suptitle(f"{corpus} Baseline 3 n-gram confusion matrices")
    figure.savefig(output_dir / "confusion_matrix_ngram.png", dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    durations = tuple(sorted(set(args.durations)))
    if set(durations) - set(DURATIONS):
        raise ValueError(f"Supported durations are {DURATIONS}")
    if args.ngram_size < 1:
        raise ValueError("--ngram-size must be positive")
    if args.min_df < 1:
        raise ValueError("--min-df must be positive")
    candidate_c_values = tuple(args.candidate_c)
    if not candidate_c_values or any(value <= 0 for value in candidate_c_values):
        raise ValueError("--candidate-c values must be positive")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_ngram_v1"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / args.baseline_name / args.corpus
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / args.baseline_name / args.corpus
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(input_dir / "feature_table.csv")
    table = table[table["status"].eq("ok")].copy()
    label_encoder = LabelEncoder().fit(table["raga_name"].astype(str))
    table["label"] = label_encoder.transform(table["raga_name"].astype(str))
    class_names = label_encoder.classes_.tolist()
    summary_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    segment_metric_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []
    recall_rows: list[dict[str, object]] = []
    matrix_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    matrices: dict[int, np.ndarray] = {}

    for duration in durations:
        selected = table[table["duration_sec"].eq(duration)].sort_values(["recording_id", "window_index"]).reset_index(drop=True)
        if selected.empty:
            raise ValueError(f"No n-gram windows for {duration}s")
        train_mask = selected["split"].eq("train").to_numpy()
        validation_mask = selected["split"].eq("validation").to_numpy()
        test_mask = selected["split"].eq("test").to_numpy()
        train_text = selected.loc[train_mask, "sequence"]
        validation_text = selected.loc[validation_mask, "sequence"]
        train_labels = selected.loc[train_mask, "label"].to_numpy()
        validation_labels = selected.loc[validation_mask, "label"].to_numpy()
        train_ids = selected.loc[train_mask, "recording_id"].astype(str).to_numpy()
        validation_ids = selected.loc[validation_mask, "recording_id"].astype(str).to_numpy()
        vectorizer = CountVectorizer(
            token_pattern=r"(?u)\S+",
            lowercase=False,
            ngram_range=(args.ngram_size, args.ngram_size),
            min_df=args.min_df,
            dtype=np.float32,
        )
        train_counts = vectorizer.fit_transform(train_text)
        transformer = TfidfTransformer(sublinear_tf=True)
        train_features = transformer.fit_transform(train_counts)
        validation_features = transformer.transform(vectorizer.transform(validation_text))
        selected_model: LogisticRegression | None = None
        selected_c: float | None = None
        selected_validation: dict[str, float] | None = None
        selected_train: dict[str, float] | None = None
        selected_fit_time = 0.0
        for candidate_index, c_value in enumerate(candidate_c_values):
            model = LogisticRegression(
                C=c_value,
                solver="saga",
                max_iter=2000,
                random_state=args.seed + duration + candidate_index,
            )
            start = time.perf_counter()
            model.fit(train_features, train_labels)
            fit_time = time.perf_counter() - start
            train_probabilities = model.predict_proba(train_features)
            validation_probabilities = model.predict_proba(validation_features)
            train_recording_probabilities, train_recording_labels, _ = aggregate(train_probabilities, train_labels, train_ids)
            validation_recording_probabilities, validation_recording_labels, _ = aggregate(validation_probabilities, validation_labels, validation_ids)
            train_recording_metrics = metrics(train_recording_probabilities, train_recording_labels, len(class_names))
            validation_recording_metrics = metrics(validation_recording_probabilities, validation_recording_labels, len(class_names))
            train_segment_metrics = metrics(train_probabilities, train_labels, len(class_names))
            validation_segment_metrics = metrics(validation_probabilities, validation_labels, len(class_names))
            train_metrics = train_segment_metrics if args.selection_unit == "segment" else train_recording_metrics
            validation_metrics = validation_segment_metrics if args.selection_unit == "segment" else validation_recording_metrics
            tuning_rows.append({
                "duration_sec": duration,
                "candidate_index": candidate_index,
                "C": c_value,
                "selection_unit": args.selection_unit,
                "train_macro_f1": train_metrics["macro_f1"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "train_recording_macro_f1": train_recording_metrics["macro_f1"],
                "validation_recording_macro_f1": validation_recording_metrics["macro_f1"],
                "train_segment_macro_f1": train_segment_metrics["macro_f1"],
                "validation_segment_macro_f1": validation_segment_metrics["macro_f1"],
                "fit_time_sec": fit_time,
                "selected": 0,
            })
            key = (validation_metrics["macro_f1"], validation_metrics["top1_accuracy"], validation_metrics["top3_accuracy"], -candidate_index)
            if selected_validation is None or key > (selected_validation["macro_f1"], selected_validation["top1_accuracy"], selected_validation["top3_accuracy"], -(candidate_c_values.index(selected_c) if selected_c is not None else -1)):
                selected_model = model
                selected_c = c_value
                selected_validation = validation_metrics
                selected_train = train_metrics
                selected_fit_time = fit_time
        assert selected_c is not None and selected_validation is not None and selected_train is not None
        for row in tuning_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["C"] == selected_c)

        combined_mask = train_mask | validation_mask
        combined_vectorizer = CountVectorizer(
            token_pattern=r"(?u)\S+", lowercase=False,
            ngram_range=(args.ngram_size, args.ngram_size),
            min_df=args.min_df,
            dtype=np.float32,
        )
        combined_counts = combined_vectorizer.fit_transform(selected.loc[combined_mask, "sequence"])
        combined_transformer = TfidfTransformer(sublinear_tf=True)
        combined_features = combined_transformer.fit_transform(combined_counts)
        final_model = LogisticRegression(
            C=selected_c, solver="saga", max_iter=2000,
            random_state=args.seed + duration,
        )
        final_model.fit(combined_features, selected.loc[combined_mask, "label"].to_numpy())
        checkpoint_path = checkpoint_dir / f"logistic_ngram_duration_{duration}s.joblib"
        save_sklearn_checkpoint(
            checkpoint_path,
            final_model,
            {
                "vectorizer": combined_vectorizer,
                "transformer": combined_transformer,
                "corpus": args.corpus,
                "baseline_name": args.baseline_name,
                "duration_sec": duration,
                "ngram_size": args.ngram_size,
                "class_names": class_names,
                "selected_C": selected_c,
                "seed": args.seed + duration,
                "fit_data": "train_plus_validation",
            },
        )

        split_outputs: dict[str, tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]] = {}
        inference_time = 0.0
        for split_name, mask in (("train", train_mask), ("validation", validation_mask), ("test", test_mask)):
            texts = selected.loc[mask, "sequence"]
            labels = selected.loc[mask, "label"].to_numpy()
            ids = selected.loc[mask, "recording_id"].astype(str).to_numpy()
            start = time.perf_counter()
            result = evaluate(final_model, combined_transformer, combined_vectorizer, texts, labels, ids, len(class_names))
            elapsed = time.perf_counter() - start
            if split_name == "test":
                inference_time = elapsed
            split_outputs[split_name] = result
            recording_metrics, segment_metrics, _, _, grouped_ids = result
            n_recordings = len(grouped_ids)
            metric_rows.append({"baseline": args.baseline_name, "corpus": args.corpus, "model": "logistic_ngram", "duration_sec": duration, "split": split_name, "evaluation_unit": "recording", "n_segments": int(mask.sum()), "n_recordings": n_recordings, **recording_metrics})
            segment_metric_rows.append({"baseline": args.baseline_name, "corpus": args.corpus, "model": "logistic_ngram", "duration_sec": duration, "split": split_name, "evaluation_unit": "segment", "n_segments": int(mask.sum()), "n_recordings": n_recordings, **segment_metrics})

        test_recording, test_segment, test_probabilities, test_labels, test_ids = split_outputs["test"]
        test_texts = selected.loc[test_mask, "sequence"]
        test_window_probabilities = final_model.predict_proba(
            combined_transformer.transform(combined_vectorizer.transform(test_texts))
        )
        test_window_rows = selected.loc[test_mask].reset_index(drop=True)
        top_k = min(3, len(class_names))
        top_indices = np.argsort(test_window_probabilities, axis=1)[:, -top_k:][:, ::-1]
        for row_index, row in test_window_rows.iterrows():
            probabilities = test_window_probabilities[row_index]
            top_row = top_indices[row_index]
            prediction = int(top_row[0])
            prediction_record = {
                "corpus": args.corpus,
                "split": "test",
                "duration_sec": duration,
                "example_id": row["example_id"],
                "recording_id": row["recording_id"],
                "window_index": int(row["window_index"]),
                "start_sec": float(row["start_sec"]),
                "recording_duration_sec": float(row["recording_duration_sec"]),
                "true_raga": row["raga_name"],
                "predicted_raga": class_names[prediction],
                "predicted_confidence": float(probabilities[prediction]),
            }
            for rank, class_index in enumerate(top_row, start=1):
                prediction_record[f"top{rank}_raga"] = class_names[int(class_index)]
                prediction_record[f"top{rank}_probability"] = float(probabilities[int(class_index)])
            prediction_rows.append(prediction_record)
        matrix = confusion_matrix(test_labels, np.argmax(test_probabilities, axis=1), labels=np.arange(len(class_names)))
        matrices[duration] = matrix
        for true_index, true_name in enumerate(class_names):
            for predicted_index, predicted_name in enumerate(class_names):
                if matrix[true_index, predicted_index]:
                    matrix_rows.append({"duration_sec": duration, "true_raga": true_name, "predicted_raga": predicted_name, "count": int(matrix[true_index, predicted_index])})
        recalls = recall_score(test_labels, np.argmax(test_probabilities, axis=1), labels=np.arange(len(class_names)), average=None, zero_division=0)
        recall_rows.extend({"duration_sec": duration, "raga_name": name, "recall": float(value)} for name, value in zip(class_names, recalls))
        primary_train = split_outputs["train"][1] if args.selection_unit == "segment" else split_outputs["train"][0]
        primary_validation = split_outputs["validation"][1] if args.selection_unit == "segment" else split_outputs["validation"][0]
        primary_test = test_segment if args.selection_unit == "segment" else test_recording
        summary_rows.append({
            "feature_group": f"tonic_relative_pitch_event_{args.ngram_size}gram_tfidf",
            "model": "logistic_ngram",
            "duration_sec": duration,
            "ngram_size": args.ngram_size,
            "min_df": args.min_df,
            "selection_unit": args.selection_unit,
            "selected_C": selected_c,
            "n_train_recordings": int(selected.loc[train_mask, "recording_id"].nunique()),
            "n_validation_recordings": int(selected.loc[validation_mask, "recording_id"].nunique()),
            "n_test_recordings": int(selected.loc[test_mask, "recording_id"].nunique()),
            "n_train_windows": int(train_mask.sum()),
            "n_validation_windows": int(validation_mask.sum()),
            "n_test_windows": int(test_mask.sum()),
            "vocabulary_size": len(combined_vectorizer.vocabulary_),
            "selected_fit_time_sec": selected_fit_time,
            "test_inference_time_sec": inference_time,
            "test_inference_ms_per_window": inference_time / max(int(test_mask.sum()), 1) * 1000.0,
            "checkpoint_path": str(checkpoint_path),
            "test_macro_f1": primary_test["macro_f1"],
            "test_top1_accuracy": primary_test["top1_accuracy"],
            "test_top3_accuracy": primary_test["top3_accuracy"],
            "test_recording_macro_f1": test_recording["macro_f1"],
            "test_recording_top1_accuracy": test_recording["top1_accuracy"],
            "test_recording_top3_accuracy": test_recording["top3_accuracy"],
            "test_segment_macro_f1": test_segment["macro_f1"],
            "train_macro_f1": primary_train["macro_f1"],
            "validation_macro_f1": primary_validation["macro_f1"],
            "train_recording_macro_f1": split_outputs["train"][0]["macro_f1"],
            "validation_recording_macro_f1": split_outputs["validation"][0]["macro_f1"],
            "train_segment_macro_f1": split_outputs["train"][1]["macro_f1"],
            "validation_segment_macro_f1": split_outputs["validation"][1]["macro_f1"],
        })
        LOGGER.info("%s %ds: %d windows; recording-level test Macro-F1 %.3f", args.corpus, duration, int(test_mask.sum()), test_recording["macro_f1"])

    pd.DataFrame(summary_rows).to_csv(output_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(segment_metric_rows).to_csv(output_dir / "segment_metrics_by_split.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "validation_tuning.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(prediction_rows).sort_values(
        ["duration_sec", "recording_id", "window_index"]
    ).to_csv(output_dir / "test_window_predictions.csv", index=False)
    plot_confusion(output_dir, matrices, class_names, args.corpus)
    write_combined_metrics_table(output_dir, args.baseline_name)
    run_config = {
        "corpus": args.corpus,
        "baseline_name": args.baseline_name,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "feature_group": f"tonic-relative pitch-event {args.ngram_size}-gram TF-IDF",
        "model": "multinomial logistic regression",
        "loss": "multiclass log-loss",
        "regularization": "L2 through LogisticRegression(C)",
        "candidate_C": list(candidate_c_values),
        "ngram_size": args.ngram_size,
        "min_df": args.min_df,
        "selection_unit": args.selection_unit,
        "seed": args.seed,
        "recording_split_policy": "windows inherit complete-recording split",
        "evaluation_primary": "mean window probabilities per recording",
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__},
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_policy": "one local .joblib checkpoint per duration; checkpoints are ignored by Git",
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        f"# {args.corpus} {args.baseline_name}\n\n"
        f"This run uses contiguous {args.ngram_size}-grams of tonic-relative pitch events. "
        "The vocabulary and TF-IDF statistics are learned from training windows only. "
        "Window probabilities are averaged within each recording for primary metrics.\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
