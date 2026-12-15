"""Export raw-audio segment summaries and metadata as an inspection CSV.

The CSV is a human-readable derived view. The NPZ feature matrix remains the
compact source used by modeling code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def export_table(input_dir: Path, output_path: Path) -> None:
    manifest = pd.read_csv(input_dir / "segments_manifest.csv")
    with np.load(input_dir / "segment_summaries.npz", allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        feature_names = [str(value) for value in data["feature_names"]]

    if len(manifest) != len(X):
        raise ValueError(
            f"Manifest rows ({len(manifest)}) do not match feature rows ({len(X)})"
        )
    if len(feature_names) != X.shape[1]:
        raise ValueError(
            f"Feature names ({len(feature_names)}) do not match columns ({X.shape[1]})"
        )

    feature_frame = pd.DataFrame(X, columns=feature_names)
    table = pd.concat(
        [manifest.reset_index(drop=True), feature_frame],
        axis=1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False, float_format="%.8g")
    print(f"Wrote {len(table)} rows and {len(table.columns)} columns to {output_path}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / "raw_audio" / args.corpus
    output = args.output or input_dir / "feature_table.csv"
    export_table(input_dir, output)


if __name__ == "__main__":
    main()
