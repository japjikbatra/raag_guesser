"""Build and smoke-test the compact Hindustani context-feature cache.

This version deliberately reuses the existing recording-level split and the
existing max-120-second anchors in the raw-audio manifest.  It never creates a
new split and never overwrites the earlier official-pitch or raw-audio caches.

The default command builds the versioned manifest and processes two recordings
only.  The complete extraction requires the explicit ``--full`` flag.

Run from the repository root::

    ./.venv/bin/python -m src.prepare_context_v2

Generated data is written below ``data/processed/Hindustani_context_v2`` and
is ignored by Git.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .prepare_baseline import (
    AUDIO_ROOT,
    FEATURE_ROOT,
    assign_splits,
    build_file_index,
    choose_anchor,
    estimate_duration,
    load_raga_names,
    read_pitch_file,
    read_recording_rows,
    read_tonic,
    relative_to_project,
    resolve_audio_path,
    sidecar_path,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "hindustani_context_v2.json"
DEFAULT_CONFIGS = {
    "Hindustani": PROJECT_ROOT / "configs" / "hindustani_context_v2.json",
    "Carnatic": PROJECT_ROOT / "configs" / "carnatic_context_v2.json",
}
RAW_CACHE_ROOT = PROJECT_ROOT / "data" / "processed" / "raw_audio"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_ROOT / "Hindustani_context_v2"
DEFAULT_SMOKE_MBIDS = (
    "a0052c33-34b7-4e68-9dcd-121410c6ce36",
    "a5b15aae-c911-4df5-944d-1d0d95b8b5b0",
)
DEFAULT_SMOKE_MBIDS_BY_CORPUS = {
    "Hindustani": DEFAULT_SMOKE_MBIDS,
    "Carnatic": (
        "323ff36b-db5c-4d91-a33a-239a944810e2",
        "cb280397-4e13-448e-9bd7-97105b2347dc",
    ),
}
DURATIONS = (15, 30, 60, 120)
SAMPLE_RATE = 22_050
N_FFT = 2_048
HOP_LENGTH = 512
PITCH_FRAME_TOLERANCE_SEC = 0.02
PITCH_QUANTIZATION_CENTS = 10
HOLD_THRESHOLD_CENTS = 20
REST_THRESHOLD_SEC = 0.1

MELODIC_NAMES = (
    "voiced_frame_proportion",
    "median_relative_pitch_cents",
    "relative_pitch_std_cents",
    "relative_pitch_iqr_cents",
    "relative_pitch_p05_p95_range_cents",
    "mean_absolute_interval_cents",
    "interval_std_cents",
    "upward_movement_proportion",
    "downward_movement_proportion",
    "held_movement_proportion",
    "mean_pitch_event_duration_sec",
    "pitch_event_duration_std_sec",
    "pitch_events_per_second",
)
AUDIO_CHANNEL_NAMES = (
    "rms",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "zero_crossing_rate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        choices=("Hindustani", "Carnatic"),
        default=None,
        help="Corpus to process; defaults to the corpus in --config.",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Process every eligible recording. Omit this for the two-recording smoke test.",
    )
    parser.add_argument(
        "--mbid",
        action="append",
        dest="mbids",
        help="Recording ID to process in smoke mode; may be supplied twice.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def probe_audio_duration(path: Path) -> float | None:
    """Read the container duration without decoding the audio samples."""

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None or not path.is_file():
        return None
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        value = float(result.stdout.strip())
        return value if math.isfinite(value) and value > 0 else None
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def validate_split_integrity(rows: Iterable[dict[str, str]]) -> None:
    split_by_id: dict[str, str] = {}
    for row in rows:
        mbid = row["mbid"]
        split = row["split"]
        previous = split_by_id.setdefault(mbid, split)
        if previous != split:
            raise ValueError(f"Recording appears in multiple splits: {mbid}")


def build_carnatic_source_manifest(
    output_dir: Path,
    seed: int,
    max_context_sec: int,
) -> Path:
    """Create or reuse the frozen Carnatic recording manifest.

    The local Carnatic archive has no pre-existing split manifest.  This
    records the project's deterministic per-class split and max-context
    anchors once so later runs reuse exactly the same values.
    """

    manifest_path = output_dir / "recordings_manifest.csv"
    errors_path = output_dir / "errors.csv"
    if manifest_path.is_file():
        return output_dir

    corpus = "Carnatic"
    names = load_raga_names(corpus)
    source_rows = read_recording_rows(corpus)
    split_by_mbid = assign_splits(source_rows, seed)
    feature_partition = FEATURE_ROOT / corpus / "features"
    audio_partition = AUDIO_ROOT / corpus / "audio"
    pitch_index = build_file_index(feature_partition, ".pitch")
    tonic_index = build_file_index(feature_partition, ".tonicFine")
    audio_index = build_file_index(audio_partition, ".mp3")

    rows: list[dict[str, object]] = []
    for source in source_rows:
        mbid = source["mbid"]
        split = split_by_mbid[mbid]
        pitch_path = sidecar_path(
            feature_partition, source["relative_stem"], ".pitch", pitch_index
        )
        tonic_path = sidecar_path(
            feature_partition, source["relative_stem"], ".tonicFine", tonic_index
        )
        audio_path = resolve_audio_path(
            audio_partition, source["relative_stem"], audio_index
        )
        pitch_times, _ = read_pitch_file(pitch_path)
        duration_sec = estimate_duration(pitch_times)
        anchor_sec = choose_anchor(
            duration_sec,
            key=f"anchor:{seed}:{mbid}:{split}",
            max_context_seconds=max_context_sec,
        )
        rows.append(
            {
                "corpus": corpus,
                "mbid": mbid,
                "raga_id": source["raga_id"],
                "raga_name": names.get(source["raga_id"], ""),
                "split": split,
                "recording_duration_sec": f"{duration_sec:.6f}",
                "anchor_sec": f"{anchor_sec:.6f}",
                "pitch_path": relative_to_project(pitch_path),
                "tonic_path": relative_to_project(tonic_path),
                "audio_path": relative_to_project(audio_path) if audio_path else "",
                "split_seed": seed,
                "anchor_max_context_sec": max_context_sec,
                "status": "resolved",
            }
        )

    validate_split_integrity([{ "mbid": row["mbid"], "split": row["split"] } for row in rows])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        manifest_path,
        rows,
        [
            "corpus",
            "mbid",
            "raga_id",
            "raga_name",
            "split",
            "recording_duration_sec",
            "anchor_sec",
            "pitch_path",
            "tonic_path",
            "audio_path",
            "split_seed",
            "anchor_max_context_sec",
            "status",
        ],
    )
    write_csv(errors_path, [], ["mbid", "audio_path", "error_type", "error"])
    return output_dir


def build_manifest(
    source_dir: Path,
    output_dir: Path,
    durations: tuple[int, ...],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build duration rows from the already-created raw recording manifest."""

    source_rows = read_csv(source_dir / "recordings_manifest.csv")
    validate_split_integrity(source_rows)
    error_rows = read_csv(source_dir / "errors.csv")
    errors_by_id = {row["mbid"]: row for row in error_rows}

    manifest_rows: list[dict[str, object]] = []
    for source in source_rows:
        mbid = source["mbid"]
        pitch_path = PROJECT_ROOT / source["pitch_path"]
        tonic_path = PROJECT_ROOT / source["tonic_path"]
        audio_path = PROJECT_ROOT / source["audio_path"] if source["audio_path"] else None

        pitch_valid = False
        tonic_valid = False
        pitch_duration = None
        try:
            pitch_times, _ = read_pitch_file(pitch_path)
            pitch_duration = estimate_duration(pitch_times)
            pitch_valid = True
        except (OSError, ValueError):
            pitch_times = np.empty(0, dtype=np.float64)
        try:
            tonic_hz = read_tonic(tonic_path)
            tonic_valid = bool(np.isfinite(tonic_hz) and tonic_hz > 0)
        except (OSError, ValueError):
            tonic_hz = None

        audio_duration = probe_audio_duration(audio_path) if audio_path else None
        audio_valid = audio_path is not None and audio_path.is_file() and audio_duration is not None
        anchor = float(source["anchor_sec"])
        for duration in durations:
            available_audio = (
                max(0.0, float(audio_duration) - anchor)
                if audio_duration is not None
                else 0.0
            )
            available_pitch = (
                max(0.0, float(pitch_duration) - anchor)
                if pitch_duration is not None
                else 0.0
            )
            available_duration = min(available_audio, available_pitch)
            actual_duration = min(float(duration), available_duration)
            common_eligible = bool(
                audio_valid
                and pitch_valid
                and tonic_valid
                and available_duration + PITCH_FRAME_TOLERANCE_SEC >= duration
            )
            if common_eligible:
                status = "eligible"
            elif not audio_valid:
                status = "invalid_audio"
            elif not pitch_valid:
                status = "invalid_pitch_sidecar"
            elif not tonic_valid:
                status = "missing_tonic"
            else:
                status = "too_short_for_requested_duration"

            manifest_rows.append(
                {
                    "recording_id": mbid,
                    "corpus": source["corpus"],
                    "raga_id": source["raga_id"],
                    "raga_name": source["raga_name"],
                    "split": source["split"],
                    "anchor_sec": f"{anchor:.6f}",
                    "requested_duration_sec": duration,
                    "actual_duration_sec": f"{actual_duration:.6f}",
                    "available_duration_sec": f"{available_duration:.6f}",
                    "audio_duration_sec": (
                        f"{float(audio_duration):.6f}" if audio_duration is not None else ""
                    ),
                    "pitch_duration_sec": (
                        f"{float(pitch_duration):.6f}" if pitch_duration is not None else ""
                    ),
                    "audio_valid": int(audio_valid),
                    "pitch_sidecar_valid": int(pitch_valid),
                    "tonic_available": int(tonic_valid),
                    "common_eligible": int(common_eligible),
                    "status": status,
                    "audio_path": relative_path(audio_path) if audio_path else "",
                    "pitch_path": relative_path(pitch_path),
                    "tonic_path": relative_path(tonic_path),
                    "feature_cache_path": relative_path(
                        output_dir / "recordings" / f"{mbid}.npz"
                    ),
                }
            )

    excluded = []
    for mbid, row in errors_by_id.items():
        excluded.append(
            {
                "recording_id": mbid,
                "audio_path": row.get("audio_path", ""),
                "error_type": row.get("error_type", ""),
                "error": row.get("error", ""),
                "reason": "corrupt_audio_not_processed",
            }
        )
    write_csv(
        output_dir / "excluded_recordings.csv",
        excluded,
        ["recording_id", "audio_path", "error_type", "error", "reason"],
    )
    write_csv(
        output_dir / "errors.csv",
        error_rows,
        ["mbid", "audio_path", "error_type", "error"],
    )

    fieldnames = list(manifest_rows[0]) if manifest_rows else []
    write_csv(output_dir / "manifest.csv", manifest_rows, fieldnames)
    return manifest_rows, error_rows


def decode_audio(path: Path, start_sec: float, duration_sec: float) -> np.ndarray:
    """Decode one excerpt as mono float32 at the configured sample rate."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for raw-audio smoke extraction")
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-ss",
        f"{start_sec:.6f}",
        "-t",
        f"{duration_sec:.6f}",
        "-vn",
        "-sn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    if not result.stdout:
        raise RuntimeError("ffmpeg returned no audio samples")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def stft_chroma_120(power: np.ndarray, tonic_hz: float) -> np.ndarray:
    """Fold STFT power into 120 ten-cent pitch-class bins.

    Librosa 1.0.1 exposes ``bins_per_octave`` for CQT chroma but not for
    ``chroma_stft``.  This explicit STFT folding preserves the configured
    FFT/hop representation and makes the 120-bin operation version-stable.
    """

    frequencies = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    valid = frequencies > 0
    midi = 69.0 + 12.0 * np.log2(frequencies[valid] / 440.0)
    absolute_bins = np.floor(np.mod(midi * 10.0, 120.0)).astype(np.int32)
    basis = np.zeros((120, int(np.sum(valid))), dtype=np.float32)
    basis[absolute_bins, np.arange(absolute_bins.size)] = 1.0
    chroma = basis @ power[valid, :]
    tonic_midi = 69.0 + 12.0 * np.log2(tonic_hz / 440.0)
    tonic_bin = int(np.rint(tonic_midi * 10.0)) % 120
    return np.roll(chroma, -tonic_bin, axis=0)


def audio_features(y: np.ndarray, tonic_hz: float) -> dict[str, np.ndarray]:
    if y.size < N_FFT:
        y = np.pad(y, (0, N_FFT - y.size))
    spectrum = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, center=False)
    power = np.abs(spectrum) ** 2
    chroma = stft_chroma_120(power, tonic_hz).astype(np.float32)

    mel = librosa.feature.melspectrogram(
        S=power,
        sr=SAMPLE_RATE,
        n_mels=128,
        fmax=SAMPLE_RATE / 2,
    )
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel, ref=1.0),
        n_mfcc=13,
    )
    channels = {
        "rms": librosa.feature.rms(S=power)[0],
        "spectral_centroid": librosa.feature.spectral_centroid(
            S=power, sr=SAMPLE_RATE
        )[0],
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(
            S=power, sr=SAMPLE_RATE
        )[0],
        "spectral_rolloff": librosa.feature.spectral_rolloff(
            S=power, sr=SAMPLE_RATE
        )[0],
        "zero_crossing_rate": librosa.feature.zero_crossing_rate(
            y, frame_length=N_FFT, hop_length=HOP_LENGTH, center=False
        )[0],
    }
    frame_count = min(
        chroma.shape[1],
        mfcc.shape[1],
        *(values.shape[0] for values in channels.values()),
    )
    return {
        "chroma120": np.nan_to_num(chroma[:, :frame_count]).astype(np.float32),
        "mfcc": np.nan_to_num(mfcc[:, :frame_count]).astype(np.float32),
        "audio_channels": np.vstack(
            [np.nan_to_num(channels[name][:frame_count]) for name in AUDIO_CHANNEL_NAMES]
        ).astype(np.float32),
        "frame_times_sec": (
            np.arange(frame_count, dtype=np.float32) * HOP_LENGTH / SAMPLE_RATE
        ),
    }


def pitch_excerpt(
    times: np.ndarray,
    pitches: np.ndarray,
    tonic_hz: float,
    start_sec: float,
    duration_sec: float,
) -> dict[str, np.ndarray]:
    mask = (times >= start_sec) & (times < start_sec + duration_sec)
    excerpt_times = times[mask] - start_sec
    excerpt_pitches = pitches[mask]
    voiced = np.isfinite(excerpt_pitches) & (excerpt_pitches > 0)
    relative = np.full(excerpt_pitches.shape, np.nan, dtype=np.float32)
    relative[voiced] = (
        1200.0 * np.log2(excerpt_pitches[voiced] / tonic_hz)
    ).astype(np.float32)
    quantized = np.full(excerpt_pitches.shape, -1, dtype=np.int32)
    quantized[voiced] = np.rint(
        relative[voiced] / PITCH_QUANTIZATION_CENTS
    ).astype(np.int32)
    direction = np.full(excerpt_pitches.shape, "REST", dtype="U5")
    voiced_indices = np.flatnonzero(voiced)
    if voiced_indices.size:
        direction[voiced_indices[0]] = "HOLD"
        for previous, current in zip(voiced_indices[:-1], voiced_indices[1:]):
            if excerpt_times[current] - excerpt_times[previous] > REST_THRESHOLD_SEC:
                direction[current] = "REST"
                continue
            delta = relative[current] - relative[previous]
            if delta > HOLD_THRESHOLD_CENTS:
                direction[current] = "UP"
            elif delta < -HOLD_THRESHOLD_CENTS:
                direction[current] = "DOWN"
            else:
                direction[current] = "HOLD"
    events = build_events(excerpt_times, relative, voiced, quantized)
    return {
        "times_sec": excerpt_times.astype(np.float32),
        "pitch_hz": excerpt_pitches.astype(np.float32),
        "relative_cents": relative,
        "voiced_mask": voiced.astype(np.uint8),
        "quantized_pitch_bin": quantized,
        "movement_direction": direction,
        **events,
    }


def build_events(
    times: np.ndarray,
    relative: np.ndarray,
    voiced: np.ndarray,
    quantized: np.ndarray,
) -> dict[str, np.ndarray]:
    if not times.size:
        empty_float = np.empty(0, dtype=np.float32)
        empty_int = np.empty(0, dtype=np.int32)
        return {
            "event_start_sec": empty_float,
            "event_end_sec": empty_float,
            "event_duration_sec": empty_float,
            "event_token_bin": empty_int,
            "event_direction": np.empty(0, dtype="U5"),
        }
    steps = np.diff(times)
    frame_step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
    voiced_indices = np.flatnonzero(voiced)
    if not voiced_indices.size:
        return {
            "event_start_sec": np.array([0.0], dtype=np.float32),
            "event_end_sec": np.array([times[-1] + frame_step], dtype=np.float32),
            "event_duration_sec": np.array([times[-1] + frame_step], dtype=np.float32),
            "event_token_bin": np.array([-1], dtype=np.int32),
            "event_direction": np.array(["REST"], dtype="U5"),
        }

    starts: list[float] = []
    ends: list[float] = []
    tokens: list[int] = []
    directions: list[str] = []
    run_start = int(voiced_indices[0])
    previous = run_start

    def append_run(first: int, last: int) -> None:
        starts.append(float(times[first]))
        ends.append(float(times[last] + frame_step))
        tokens.append(int(quantized[first]))
        if last == first:
            directions.append("HOLD")
        else:
            delta = float(relative[last] - relative[first])
            directions.append(
                "UP" if delta > HOLD_THRESHOLD_CENTS else
                "DOWN" if delta < -HOLD_THRESHOLD_CENTS else "HOLD"
            )

    for current in voiced_indices[1:]:
        current = int(current)
        gap = float(times[current] - times[previous])
        same_token = int(quantized[current]) == int(quantized[previous])
        if gap > REST_THRESHOLD_SEC:
            append_run(run_start, previous)
            starts.append(float(times[previous] + frame_step))
            ends.append(float(times[current]))
            tokens.append(-1)
            directions.append("REST")
            run_start = current
        elif not same_token:
            append_run(run_start, previous)
            run_start = current
        previous = current
    append_run(run_start, previous)
    return {
        "event_start_sec": np.asarray(starts, dtype=np.float32),
        "event_end_sec": np.asarray(ends, dtype=np.float32),
        "event_duration_sec": np.asarray(ends, dtype=np.float32)
        - np.asarray(starts, dtype=np.float32),
        "event_token_bin": np.asarray(tokens, dtype=np.int32),
        "event_direction": np.asarray(directions, dtype="U5"),
    }


def normalized_distribution(relative: np.ndarray, voiced: np.ndarray, bins: int) -> np.ndarray:
    values = relative[voiced]
    result = np.full(bins, np.nan, dtype=np.float32)
    if not values.size:
        return result
    folded = np.mod(values, 1200.0)
    indices = np.floor(folded / (1200.0 / bins)).astype(int)
    indices = np.clip(indices, 0, bins - 1)
    counts = np.bincount(indices, minlength=bins).astype(np.float32)
    return counts / counts.sum()


def melodic_summary(
    pitch: dict[str, np.ndarray],
    duration_sec: float,
) -> np.ndarray:
    times = pitch["times_sec"]
    relative = pitch["relative_cents"]
    voiced = pitch["voiced_mask"].astype(bool)
    values = relative[voiced]
    voiced_proportion = float(voiced.mean()) if voiced.size else 0.0
    if not values.size:
        return np.array(
            [voiced_proportion] + [np.nan] * (len(MELODIC_NAMES) - 1),
            dtype=np.float32,
        )

    intervals = np.diff(values).astype(np.float32)
    if intervals.size:
        abs_mean = float(np.mean(np.abs(intervals)))
        interval_std = float(np.std(intervals))
        upward = float(np.mean(intervals > HOLD_THRESHOLD_CENTS))
        downward = float(np.mean(intervals < -HOLD_THRESHOLD_CENTS))
        held = float(
            np.mean(np.abs(intervals) <= HOLD_THRESHOLD_CENTS)
        )
    else:
        abs_mean = interval_std = upward = downward = held = np.nan
    event_durations = pitch["event_duration_sec"][pitch["event_token_bin"] >= 0]
    if event_durations.size:
        event_mean = float(np.mean(event_durations))
        event_std = float(np.std(event_durations))
        events_per_second = float(event_durations.size / duration_sec)
    else:
        event_mean = event_std = events_per_second = np.nan
    return np.array(
        [
            voiced_proportion,
            float(np.median(values)),
            float(np.std(values)),
            float(np.percentile(values, 75) - np.percentile(values, 25)),
            float(np.percentile(values, 95) - np.percentile(values, 5)),
            abs_mean,
            interval_std,
            upward,
            downward,
            held,
            event_mean,
            event_std,
            events_per_second,
        ],
        dtype=np.float32,
    )


def summary_vector(
    pitch: dict[str, np.ndarray],
    audio: dict[str, np.ndarray],
    duration_sec: int,
) -> tuple[np.ndarray, dict[str, object]]:
    pitch_mask = pitch["times_sec"] < duration_sec
    audio_mask = audio["frame_times_sec"] < duration_sec
    frame_keys = (
        "times_sec",
        "pitch_hz",
        "relative_cents",
        "voiced_mask",
        "quantized_pitch_bin",
        "movement_direction",
    )
    pitch_slice = {key: pitch[key][pitch_mask] for key in frame_keys}
    event_mask = pitch["event_start_sec"] < duration_sec
    for key in (
        "event_start_sec",
        "event_end_sec",
        "event_duration_sec",
        "event_token_bin",
        "event_direction",
    ):
        pitch_slice[key] = pitch[key][event_mask]
    audio_chroma = audio["chroma120"][:, audio_mask]
    audio_mfcc = audio["mfcc"][:, audio_mask]
    audio_channels = audio["audio_channels"][:, audio_mask]
    pitch12 = normalized_distribution(
        pitch_slice["relative_cents"], pitch_slice["voiced_mask"].astype(bool), 12
    )
    pitch120 = normalized_distribution(
        pitch_slice["relative_cents"], pitch_slice["voiced_mask"].astype(bool), 120
    )
    melodic = melodic_summary(pitch_slice, duration_sec)
    chroma_mean = (
        np.mean(audio_chroma, axis=1).astype(np.float32)
        if audio_chroma.shape[1]
        else np.full(120, np.nan, dtype=np.float32)
    )
    acoustic = []
    for values in [audio_mfcc, audio_channels]:
        if values.shape[1]:
            acoustic.extend(np.mean(values, axis=1).tolist())
            acoustic.extend(np.std(values, axis=1).tolist())
        else:
            acoustic.extend([np.nan] * (values.shape[0] * 2))
    vector = np.concatenate(
        [pitch12, pitch120, melodic, chroma_mean, np.asarray(acoustic, dtype=np.float32)]
    ).astype(np.float32)
    checks = {
        "pitch12_sum": float(np.nansum(pitch12)) if np.isfinite(pitch12).any() else None,
        "pitch120_sum": float(np.nansum(pitch120)) if np.isfinite(pitch120).any() else None,
        "pitch_frames": int(pitch_slice["times_sec"].size),
        "voiced_frames": int(np.sum(pitch_slice["voiced_mask"])),
        "audio_frames": int(audio_chroma.shape[1]),
        "event_count": int(np.sum(pitch_slice["event_token_bin"] >= 0)),
        "feature_nonfinite_values": int(np.sum(~np.isfinite(vector))),
    }
    return vector, checks


def feature_names() -> list[str]:
    names = [f"pitch12_{index:03d}" for index in range(12)]
    names += [f"pitch120_{index:03d}" for index in range(120)]
    names += [f"melodic_{name}" for name in MELODIC_NAMES]
    names += [f"chroma120_mean_{index:03d}" for index in range(120)]
    names += [f"acoustic_mfcc_mean_{index:02d}" for index in range(13)]
    names += [f"acoustic_mfcc_std_{index:02d}" for index in range(13)]
    for channel in AUDIO_CHANNEL_NAMES:
        names += [f"acoustic_{channel}_mean", f"acoustic_{channel}_std"]
    return names


def save_recording_cache(
    path: Path,
    audio: dict[str, np.ndarray],
    pitch: dict[str, np.ndarray],
    tonic_hz: float,
    max_context_sec: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        chroma120=audio["chroma120"].T.astype(np.float32),
        frame_times_sec=audio["frame_times_sec"].astype(np.float32),
        frame_rms=audio["audio_channels"][0].astype(np.float32),
        pitch_times_sec=pitch["times_sec"].astype(np.float32),
        pitch_hz=pitch["pitch_hz"].astype(np.float32),
        relative_pitch_cents=pitch["relative_cents"].astype(np.float32),
        voiced_mask=pitch["voiced_mask"].astype(np.uint8),
        quantized_pitch_bin=pitch["quantized_pitch_bin"].astype(np.int32),
        movement_direction=pitch["movement_direction"],
        event_start_sec=pitch["event_start_sec"].astype(np.float32),
        event_end_sec=pitch["event_end_sec"].astype(np.float32),
        event_duration_sec=pitch["event_duration_sec"].astype(np.float32),
        event_token_bin=pitch["event_token_bin"].astype(np.int32),
        event_direction=pitch["event_direction"],
        tonic_fine_hz=np.array([tonic_hz], dtype=np.float32),
        max_context_sec=np.array([max_context_sec], dtype=np.int32),
    )


def process_recording(
    recording_id: str,
    rows: list[dict[str, object]],
    output_dir: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    eligible = [row for row in rows if int(row["common_eligible"]) == 1]
    if not eligible:
        raise RuntimeError(f"No eligible durations for {recording_id}")
    first = eligible[0]
    audio_path = PROJECT_ROOT / str(first["audio_path"])
    pitch_path = PROJECT_ROOT / str(first["pitch_path"])
    tonic_path = PROJECT_ROOT / str(first["tonic_path"])
    start_sec = float(first["anchor_sec"])
    max_context = max(int(row["requested_duration_sec"]) for row in eligible)
    pitch_times, pitch_hz = read_pitch_file(pitch_path)
    tonic_hz = read_tonic(tonic_path)
    y = decode_audio(audio_path, start_sec, max_context)
    audio = audio_features(y, tonic_hz)
    pitch = pitch_excerpt(pitch_times, pitch_hz, tonic_hz, start_sec, max_context)
    cache_path = output_dir / "recordings" / f"{recording_id}.npz"
    save_recording_cache(cache_path, audio, pitch, tonic_hz, max_context)

    output_rows: list[dict[str, object]] = []
    checks_by_duration: dict[str, object] = {}
    for row in rows:
        output = dict(row)
        if int(row["common_eligible"]) == 1:
            vector, checks = summary_vector(
                pitch,
                audio,
                int(row["requested_duration_sec"]),
            )
            output.update(dict(zip(feature_names(), vector.tolist())))
            checks_by_duration[str(row["requested_duration_sec"])] = checks
        else:
            output.update({name: np.nan for name in feature_names()})
        output_rows.append(output)
    report = {
        "recording_id": recording_id,
        "cache_path": relative_path(cache_path),
        "cache_shapes": {
            "chroma120": list(audio["chroma120"].T.shape),
            "frame_times_sec": list(audio["frame_times_sec"].shape),
            "relative_pitch_cents": list(pitch["relative_cents"].shape),
            "event_token_bin": list(pitch["event_token_bin"].shape),
        },
        "checks_by_duration": checks_by_duration,
    }
    return output_rows, report


def plot_sanity(output_dir: Path, recording_id: str, filename: str) -> str:
    cache_path = output_dir / "recordings" / f"{recording_id}.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        chroma = cache["chroma120"].T
        times = cache["frame_times_sec"]
    display_chroma = librosa.power_to_db(chroma, ref=np.max)
    figure, axis = plt.subplots(figsize=(12, 4))
    image = axis.imshow(
        display_chroma,
        origin="lower",
        aspect="auto",
        extent=[float(times[0]), float(times[-1]), 0, 120],
        cmap="magma",
    )
    axis.set_title(f"Tonic-relative 120-bin chromagram: {recording_id}")
    axis.set_xlabel("Seconds from anchor")
    axis.set_ylabel("10-cent bin relative to tonic")
    figure.colorbar(image, ax=axis, label="Chroma energy (dB)")
    figure.tight_layout()
    path = output_dir / filename
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return relative_path(path)


def run(args: argparse.Namespace) -> None:
    corpus = args.corpus
    config_path = args.config
    if config_path is None:
        config_path = DEFAULT_CONFIGS[corpus or "Hindustani"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus = corpus or str(config["corpus"])
    if corpus != config["corpus"]:
        raise ValueError(
            f"--corpus {corpus} does not match configuration corpus {config['corpus']}"
        )
    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        context_root = DEFAULT_OUTPUT_ROOT / f"{corpus}_context_v2"
        output_dir = context_root if args.full else context_root / "smoke"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "preprocessing_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    source_dir = args.source_dir
    if corpus == "Carnatic":
        source_dir = build_carnatic_source_manifest(
            output_dir,
            seed=args.seed,
            max_context_sec=max(int(value) for value in config["durations_sec"]),
        )
    elif source_dir is None:
        source_dir = RAW_CACHE_ROOT / corpus
    manifest, source_errors = build_manifest(
        source_dir,
        output_dir,
        tuple(int(value) for value in config["durations_sec"]),
    )
    by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in manifest:
        by_id[str(row["recording_id"])].append(row)

    selected = sorted(by_id) if args.full else (
        args.mbids or list(DEFAULT_SMOKE_MBIDS_BY_CORPUS[corpus])
    )
    missing = sorted(set(selected) - set(by_id))
    if missing:
        raise ValueError(f"Requested recording IDs are not in the manifest: {missing}")

    all_feature_rows: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    for index, recording_id in enumerate(selected, start=1):
        LOGGER.info("[%d/%d] processing %s", index, len(selected), recording_id)
        rows, report = process_recording(recording_id, by_id[recording_id], output_dir)
        all_feature_rows.extend(rows)
        reports.append(report)

    metadata = {
        "corpus": config["corpus"],
        "durations_sec": config["durations_sec"],
        "mode": "full" if args.full else "smoke",
        "seed": args.seed,
        "source_recording_manifest": relative_path(output_dir / "recordings_manifest.csv")
        if corpus == "Carnatic"
        else relative_path(source_dir / "recordings_manifest.csv"),
        "recordings_in_manifest": len(by_id),
        "manifest_rows": len(manifest),
        "recordings_processed": len(selected),
        "source_error_records_preserved": len(source_errors),
        "split_counts": dict(Counter(str(row["split"]) for row in manifest if int(row["requested_duration_sec"]) == 15)),
        "eligible_counts_by_duration": {
            str(duration): sum(
                int(row["requested_duration_sec"]) == duration
                and int(row["common_eligible"]) == 1
                for row in manifest
            )
            for duration in DURATIONS
        },
    }
    fields = [
        "recording_id",
        "corpus",
        "raga_id",
        "raga_name",
        "split",
        "anchor_sec",
        "requested_duration_sec",
        "actual_duration_sec",
        "common_eligible",
        "status",
    ] + feature_names()
    table_filename = "feature_table.csv"
    report_filename = "preprocessing_report.json"
    chromagram_filename = "chromagram_example.png"
    table_path = output_dir / table_filename
    write_csv(table_path, all_feature_rows, fields)
    metadata["feature_table_path"] = relative_path(table_path)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    sanity_plot = plot_sanity(output_dir, selected[0], chromagram_filename)
    report = {
        "mode": metadata["mode"],
        "metadata": metadata,
        "processed_recordings": reports,
        "sanity_plot": sanity_plot,
        "feature_table": relative_path(table_path),
        "feature_dimensions": {
            "pitch12": 12,
            "pitch120": 120,
            "melodic": len(MELODIC_NAMES),
            "chroma120_mean": 120,
            "acoustic": 36,
            "combined_table_features": len(feature_names()),
        },
    }
    report_path = output_dir / report_filename
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Wrote manifest with %d rows to %s", len(manifest), output_dir)
    LOGGER.info("Wrote feature table with %d rows", len(all_feature_rows))
    LOGGER.info("Wrote preprocessing report to %s", report_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
