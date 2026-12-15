"""Small helpers for local, Git-ignored model checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_sklearn_checkpoint(
    path: Path,
    estimator: Any,
    metadata: dict[str, Any],
) -> None:
    """Save a fitted scikit-learn estimator together with reload metadata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator": estimator, **metadata}, path)
