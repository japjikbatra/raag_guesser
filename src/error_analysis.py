"""Create compact error-analysis tables and plots from saved predictions.

This script does not train models.  It uses the saved multi-window CNN test
predictions when they are available and reports exactly which analyses could
be produced from the files on disk.

Run from the repository root::

    ./.venv/bin/python -m src.error_analysis --corpus Hindustani

Outputs are written below ``results/final/error_analysis``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "final" / "error_analysis"
MODEL_COMPARISON_DIRS = {
    "baseline_1_1": PROJECT_ROOT / "results" / "final" / "baseline_1_1",
    "multi_window_cnn": PROJECT_ROOT / "results" / "final" / "multi_segment_cnn",
    "dropout_04_patience_1": PROJECT_ROOT / "results" / "final" / "dropout_04_patience_1",
    "dropout_04_patience_3": PROJECT_ROOT / "results" / "final" / "dropout_04_patience_3",
    "cnn_attention": PROJECT_ROOT / "results" / "final" / "cnn_attention",
    "cnn_lstm": PROJECT_ROOT / "results" / "final" / "cnn_lstm",
    "cnn_tcn": PROJECT_ROOT / "results" / "final" / "cnn_tcn",
    "direct_lstm": PROJECT_ROOT / "results" / "final" / "direct_lstm",
    "ngram_v1": PROJECT_ROOT / "results" / "final" / "ngram_v1",
    "ngram_min_df2": PROJECT_ROOT / "results" / "final" / "ngram_v2_min_df2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-chromagrams", type=int, default=4)
    return parser.parse_args()


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def write_model_comparison(corpus: str, output_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model_name, root in MODEL_COMPARISON_DIRS.items():
        path = root / corpus / "metrics_by_split.csv"
        frame = read_csv(path)
        if frame is None:
            continue
        selected = frame[frame["split"].eq("test")].copy()
        if "evaluation_unit" in selected.columns:
            selected = selected[selected["evaluation_unit"].eq("recording")]
        if selected.empty:
            continue
        selected.insert(0, "analysis_model", model_name)
        frames.append(selected)
    if not frames:
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True).sort_values(
            ["duration_sec", "analysis_model"]
        )
    result.to_csv(output_dir / "model_comparison_test_metrics.csv", index=False)
    return result


def write_prediction_tables(
    corpus: str,
    model_dir: Path,
    output_dir: Path,
    max_chromagrams: int,
) -> dict[str, object]:
    recording = read_csv(model_dir / corpus / "test_recording_predictions.csv")
    windows = read_csv(model_dir / corpus / "test_predictions.csv")
    if recording is None:
        message = (
            f"No test_recording_predictions.csv found for {corpus}; "
            "individual error cases cannot be generated."
        )
        (output_dir / "availability.txt").write_text(message + "\n", encoding="utf-8")
        return {"recording_predictions": False, "window_predictions": windows is not None}

    recording["correct"] = recording["true_raga"].eq(recording["predicted_raga"])
    recording["true_in_top3"] = recording.apply(
        lambda row: row["true_raga"] in {row["top1_raga"], row["top2_raga"], row["top3_raga"]},
        axis=1,
    )
    recording["top1_top2_margin"] = (
        recording["top1_probability"] - recording["top2_probability"]
    )
    recording["confidence_bucket"] = pd.cut(
        recording["predicted_confidence"],
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=["low", "medium", "high"],
    ).astype(str)
    recording.sort_values(
        ["duration_sec", "correct", "predicted_confidence"],
        ascending=[True, True, False],
    ).to_csv(output_dir / "recording_predictions_with_diagnostics.csv", index=False)

    errors = recording[~recording["correct"]].copy()
    errors["error_type"] = np.where(
        errors["true_in_top3"], "wrong_top1_but_true_in_top3", "true_missing_from_top3"
    )
    errors.sort_values(
        ["duration_sec", "predicted_confidence"], ascending=[True, False]
    ).to_csv(output_dir / "error_cases.csv", index=False)

    confusion_rows: list[dict[str, object]] = []
    per_raga_rows: list[dict[str, object]] = []
    for duration, group in recording.groupby("duration_sec", sort=True):
        labels = sorted(set(group["true_raga"]) | set(group["predicted_raga"]))
        matrix = confusion_matrix(
            group["true_raga"], group["predicted_raga"], labels=labels
        )
        for true_index, true_name in enumerate(labels):
            for predicted_index, predicted_name in enumerate(labels):
                count = int(matrix[true_index, predicted_index])
                if count:
                    confusion_rows.append(
                        {
                            "duration_sec": duration,
                            "true_raga": true_name,
                            "predicted_raga": predicted_name,
                            "count": count,
                            "is_error": true_name != predicted_name,
                        }
                    )
        precision, recall, f1, support = precision_recall_fscore_support(
            group["true_raga"],
            group["predicted_raga"],
            labels=labels,
            zero_division=0,
        )
        for name, p, r, f, n in zip(labels, precision, recall, f1, support):
            per_raga_rows.append(
                {
                    "duration_sec": duration,
                    "raga_name": name,
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f),
                    "support": int(n),
                }
            )

    pd.DataFrame(confusion_rows).sort_values(
        ["duration_sec", "count"], ascending=[True, False]
    ).to_csv(output_dir / "top_confusions.csv", index=False)
    pd.DataFrame(per_raga_rows).to_csv(output_dir / "per_raga_metrics.csv", index=False)

    if windows is not None:
        windows["correct"] = windows["true_raga"].eq(windows["predicted_raga"])
        windows["true_in_top3"] = windows.apply(
            lambda row: row["true_raga"]
            in {row["top1_raga"], row["top2_raga"], row["top3_raga"]},
            axis=1,
        )
        windows["top1_top2_margin"] = (
            windows["top1_probability"] - windows["top2_probability"]
        )
        windows[~windows["correct"]].sort_values(
            ["duration_sec", "predicted_confidence"], ascending=[True, False]
        ).to_csv(output_dir / "window_error_cases.csv", index=False)
        plot_error_chromagrams(corpus, windows, output_dir, max_chromagrams)

    plot_confusions(recording, output_dir, corpus)
    return {"recording_predictions": True, "window_predictions": windows is not None}


def plot_confusions(recording: pd.DataFrame, output_dir: Path, corpus: str) -> None:
    durations = sorted(recording["duration_sec"].unique())
    if not durations:
        return
    class_names = sorted(set(recording["true_raga"]) | set(recording["predicted_raga"]))
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(18, 15),
        constrained_layout=True,
    )
    axes_flat = axes.ravel()
    image = None
    for axis, duration in zip(axes_flat, durations):
        group = recording[recording["duration_sec"].eq(duration)]
        matrix = confusion_matrix(
            group["true_raga"], group["predicted_raga"], labels=class_names
        )
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
        axis.set_title(f"{duration} seconds")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_xticks(np.arange(len(class_names)))
        axis.set_yticks(np.arange(len(class_names)))
        axis.set_xticklabels(class_names, rotation=90, fontsize=5)
        axis.set_yticklabels(class_names, fontsize=5)
    for axis in axes_flat[len(durations) :]:
        axis.axis("off")
    if image is not None:
        figure.colorbar(image, ax=axes_flat.tolist(), shrink=0.7, label="Test recordings")
    figure.suptitle(f"Multi-window CNN error analysis: {corpus}")
    figure.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(figure)


def plot_error_chromagrams(
    corpus: str,
    windows: pd.DataFrame,
    output_dir: Path,
    max_chromagrams: int,
) -> None:
    errors = windows[~windows["correct"]].copy()
    errors = errors.sort_values("predicted_confidence", ascending=False).head(max_chromagrams)
    if errors.empty:
        return
    figure, axes = plt.subplots(
        len(errors),
        1,
        figsize=(16, max(4, 3 * len(errors))),
        squeeze=False,
        constrained_layout=True,
    )
    plotted = 0
    for axis, (_, row) in zip(axes[:, 0], errors.iterrows()):
        path = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / f"{corpus}_multi_segment_v1"
            / "recordings"
            / f"{row['recording_id']}.npz"
        )
        if not path.exists():
            axis.axis("off")
            continue
        try:
            with np.load(path, allow_pickle=False) as cache:
                chroma = cache["chroma120_5fps"]
            start = int(round(float(row["start_sec"]) * 5))
            frames = int(round(float(row["duration_sec"]) * 5))
            excerpt = chroma[start : start + frames].T
            if excerpt.size == 0:
                axis.axis("off")
                continue
            display = 10.0 * np.log10(np.maximum(excerpt, 1e-12))
            display -= np.nanmax(display)
            image = axis.imshow(
                display,
                origin="lower",
                aspect="auto",
                extent=[0, float(row["duration_sec"]), 0, 120],
                vmin=-60,
                vmax=0,
                cmap="magma",
            )
            axis.set_title(
                f"true={row['true_raga']} | predicted={row['predicted_raga']} | "
                f"confidence={float(row['predicted_confidence']):.3f} | "
                f"recording={row['recording_id']} | window={row['window_index']}"
            )
            axis.set_ylabel("10-cent bin")
            axis.set_xlabel("Seconds within window")
            plotted += 1
        except (OSError, KeyError, ValueError) as error:
            LOGGER.warning("Could not plot %s: %s", path, error)
            axis.axis("off")
    if plotted:
        figure.colorbar(image, ax=axes[:, 0].tolist(), label="Relative chroma energy")
        figure.suptitle(f"Representative multi-window CNN errors: {corpus}")
        figure.savefig(output_dir / "representative_error_chromagrams.png", dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or DEFAULT_OUTPUT / args.corpus
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = write_model_comparison(args.corpus, output_dir)
    availability = write_prediction_tables(
        args.corpus,
        PROJECT_ROOT / "results" / "final" / "multi_segment_cnn",
        output_dir,
        args.max_chromagrams,
    )
    config = {
        "corpus": args.corpus,
        "model": "multi_window_cnn",
        "model_predictions_dir": "results/final/multi_segment_cnn",
        "comparison_models": sorted(comparison["analysis_model"].unique())
        if not comparison.empty and "analysis_model" in comparison
        else [],
        "prediction_availability": availability,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote error-analysis outputs to {output_dir}")
    if not availability["recording_predictions"]:
        print("No recording-level multi-window CNN predictions were available for this corpus.")


if __name__ == "__main__":
    main()
