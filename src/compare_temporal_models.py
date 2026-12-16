"""Create one comparison table for the Hindustani temporal CNN experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "final" / "temporal_comparison_Hindustani.csv",
    )
    return parser.parse_args()


def load_model_table(path: Path, model_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["model"] = model_name
    return frame[
        [
            "model",
            "duration_sec",
            "test_segment_macro_f1",
            "test_segment_top1_accuracy",
            "test_segment_top3_accuracy",
            "test_macro_f1",
            "test_top1_accuracy",
            "test_top3_accuracy",
            "total_parameters",
            "trainable_parameters",
            "selected_fit_time_sec",
            "inference_ms_per_segment",
        ]
    ].rename(
        columns={
            "test_segment_macro_f1": "segment_macro_f1",
            "test_segment_top1_accuracy": "segment_top1_accuracy",
            "test_segment_top3_accuracy": "segment_top3_accuracy",
            "test_macro_f1": "recording_macro_f1",
            "test_top1_accuracy": "recording_top1_accuracy",
            "test_top3_accuracy": "recording_top3_accuracy",
            "selected_fit_time_sec": "training_time_sec",
        }
    )


def main() -> None:
    args = parse_args()
    final_dir = PROJECT_ROOT / "results" / "final"
    baseline = pd.read_csv(final_dir / "multi_segment_cnn" / "Hindustani" / "baseline_summary.csv")
    baseline["model"] = "cnn2d"
    baseline["total_parameters"] = 37566
    baseline["trainable_parameters"] = 37566
    baseline = baseline[
        [
            "model",
            "duration_sec",
            "test_segment_macro_f1",
            "test_segment_top1_accuracy",
            "test_segment_top3_accuracy",
            "test_macro_f1",
            "test_top1_accuracy",
            "test_top3_accuracy",
            "total_parameters",
            "trainable_parameters",
            "selected_tuning_fit_time_sec",
            "test_inference_ms_per_segment",
        ]
    ].rename(
        columns={
            "test_segment_macro_f1": "segment_macro_f1",
            "test_segment_top1_accuracy": "segment_top1_accuracy",
            "test_segment_top3_accuracy": "segment_top3_accuracy",
            "test_macro_f1": "recording_macro_f1",
            "test_top1_accuracy": "recording_top1_accuracy",
            "test_top3_accuracy": "recording_top3_accuracy",
            "selected_tuning_fit_time_sec": "training_time_sec",
            "test_inference_ms_per_segment": "inference_ms_per_segment",
        }
    )
    tables = [baseline]
    for model_name in ("cnn_lstm", "cnn_tcn"):
        tables.append(
            load_model_table(
                final_dir / model_name / "Hindustani" / "baseline_summary.csv",
                model_name,
            )
        )
    comparison = pd.concat(tables, ignore_index=True).sort_values(
        ["duration_sec", "model"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output, index=False)
    print(comparison.to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
