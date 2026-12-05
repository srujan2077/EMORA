"""Real KS drift: Mark 3 training distribution vs a validation slice.

STATUS: NOT YET EXECUTED ON REAL DATA.

This is the real-data counterpart to ``monitoring/evidently_report.py``, which
only runs on synthetic smoke records or caller-supplied aggregate probability
records. Here the inputs are the cached 768-d per-segment embeddings that the
frozen Mark 3 ensemble actually consumes: per-video aggregation of
``train_windows.pt`` (reference) and ``val_windows.pt`` (current), tested with a
two-sample Kolmogorov-Smirnov test per embedding dimension.

Deliberately conservative:

* The sealed test split is never read. ``enforce_sealed_paths()`` is installed
  before any file is opened, so a path accidentally pointing at test data raises
  instead of loading.
* There is no synthetic fallback. If the inputs are missing the script fails;
  ``--check`` verifies prerequisites and prints the plan without loading
  anything.
* A drift statistic says the embedding distributions differ. It says nothing
  about accuracy, quality, or production readiness, and no such claim is made.

Usage:

    python scripts/evidently_real_drift.py --check
    python scripts/evidently_real_drift.py --current-limit 100 --html
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emora.protection import enforce_sealed_paths  # noqa: E402

MODALITIES = ("text_embedding", "audio_embedding", "video_embedding")
EMBEDDING_DIM = 768
DATA_DIR = ROOT / "data" / "processed" / "mark3_temporal"
DEFAULT_REFERENCE = DATA_DIR / "train_windows.pt"
DEFAULT_CURRENT = DATA_DIR / "val_windows.pt"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "drift"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Per-dimension two-sample KS drift between the Mark 3 training and "
            "validation embedding distributions."
        )
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument(
        "--current-limit",
        type=int,
        default=None,
        help="Use only the first N current videos (validation slices only).",
    )
    parser.add_argument(
        "--pooling",
        choices=("mean", "last"),
        default="mean",
        help="Per-video aggregation over segments (default: mean of all segments).",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--html",
        action="store_true",
        help="Also render an Evidently HTML report (additional dependency cost).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify prerequisites and print the plan; load no data.",
    )
    return parser.parse_args()


def describe_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "status": "not executed (--check)",
        "reference": str(args.reference),
        "current": str(args.current),
        "modalities": list(MODALITIES),
        "embedding_dim": EMBEDDING_DIM,
        "pooling": args.pooling,
        "current_limit": args.current_limit,
        "alpha": args.alpha,
        "reference_exists": args.reference.is_file(),
        "current_exists": args.current.is_file(),
        "test_split_accessed": False,
    }


def aggregate_by_video(samples: list[dict], pooling: str) -> dict[str, dict[str, Any]]:
    """Per-video mean of per-segment embeddings, keeping modalities separate."""
    from collections import defaultdict

    buckets: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {modality: [] for modality in MODALITIES}
    )
    for index, sample in enumerate(samples):
        video_id = str(sample["video_id"])
        for modality in MODALITIES:
            tensor = sample[modality]
            if tensor.ndim != 2 or tensor.shape[1] != EMBEDDING_DIM:
                raise ValueError(
                    f"Sample {index} {modality} has shape {tuple(tensor.shape)}; "
                    f"expected (segments, {EMBEDDING_DIM})."
                )
            vector = tensor[-1] if pooling == "last" else tensor.mean(dim=0)
            buckets[video_id][modality].append(vector.double())

    aggregated: dict[str, dict[str, Any]] = {}
    for video_id, per_modality in buckets.items():
        row: dict[str, Any] = {"modality_means": {}}
        for modality, vectors in per_modality.items():
            import torch

            row["modality_means"][modality] = torch.stack(vectors).mean(dim=0)
        aggregated[video_id] = row
    return aggregated


def _columns(per_video: dict[str, dict[str, Any]]) -> list[str]:
    return [
        f"{modality}_{index:03d}"
        for modality in MODALITIES
        for index in range(EMBEDDING_DIM)
    ]


def _matrix(per_video: dict[str, dict[str, Any]], video_ids: list[str]) -> list[list[float]]:
    matrix: list[list[float]] = []
    for video_id in video_ids:
        row: list[float] = []
        for modality in MODALITIES:
            row.extend(
                float(value)
                for value in per_video[video_id]["modality_means"][modality].tolist()
            )
        matrix.append(row)
    return matrix


def benjamini_hochberg(p_values: list[float], alpha: float) -> tuple[list[bool], int]:
    """Return per-test rejection flags at FDR=alpha and the rejection count."""
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    flags = [False] * m
    threshold_index = -1
    for rank, index in enumerate(order, start=1):
        if p_values[index] <= alpha * rank / m:
            threshold_index = rank
    if threshold_index == -1:
        return flags, 0
    cutoff = p_values[order[threshold_index - 1]]
    for index, value in enumerate(p_values):
        flags[index] = value <= cutoff
    return flags, int(sum(flags))


def main() -> None:
    args = parse_args()
    # Installed before any path is opened: a mistake here must raise, not load.
    enforce_sealed_paths()

    if args.check:
        plan = describe_plan(args)
        print(json.dumps(plan, indent=2))
        if not (plan["reference_exists"] and plan["current_exists"]):
            print(
                "PREREQUISITES MISSING: the cached window artifacts are absent; "
                "nothing was loaded and no drift was computed.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(
            "PREREQUISITES PRESENT. No data was loaded and no drift was computed "
            "in --check mode."
        )
        return

    import torch
    from scipy.stats import ks_2samp

    for label, path in (("reference", args.reference), ("current", args.current)):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {label} artifact: {path}. This script has no synthetic "
                "fallback; provide the cached window files."
            )

    reference_samples = torch.load(args.reference, map_location="cpu", weights_only=False)
    current_samples = torch.load(args.current, map_location="cpu", weights_only=False)
    if not isinstance(reference_samples, list) or not reference_samples:
        raise ValueError(f"Expected a non-empty list of windows in {args.reference}")
    if not isinstance(current_samples, list) or not current_samples:
        raise ValueError(f"Expected a non-empty list of windows in {args.current}")

    reference_by_video = aggregate_by_video(reference_samples, args.pooling)
    current_by_video = aggregate_by_video(current_samples, args.pooling)
    reference_ids = sorted(reference_by_video)
    current_ids = sorted(current_by_video)
    if args.current_limit is not None:
        if args.current_limit < 2:
            raise ValueError("--current-limit must be at least 2 for a two-sample test.")
        current_ids = current_ids[: args.current_limit]

    columns = _columns(reference_by_video)
    reference_matrix = _matrix(reference_by_video, reference_ids)
    current_matrix = _matrix(current_by_video, current_ids)

    statistics: list[float] = []
    p_values: list[float] = []
    for column in range(len(columns)):
        reference_column = [row[column] for row in reference_matrix]
        current_column = [row[column] for row in current_matrix]
        result = ks_2samp(reference_column, current_column, alternative="two-sided")
        statistics.append(float(result.statistic))
        p_values.append(float(result.pvalue))

    flags, fdr_rejections = benjamini_hochberg(p_values, args.alpha)
    drifted = [index for index, flag in enumerate(flags) if flag]
    ranked = sorted(range(len(columns)), key=lambda index: statistics[index], reverse=True)

    per_modality: dict[str, dict[str, Any]] = {}
    for modality in MODALITIES:
        indices = [
            index for index, column in enumerate(columns) if column.startswith(modality)
        ]
        per_modality[modality] = {
            "columns": len(indices),
            "drifted_at_fdr": int(sum(1 for index in indices if flags[index])),
            "mean_ks_statistic": float(
                sum(statistics[index] for index in indices) / len(indices)
            ),
            "max_ks_statistic": float(max(statistics[index] for index in indices)),
        }

    summary: dict[str, Any] = {
        "status": "executed",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": {
            "path": str(args.reference.relative_to(ROOT)),
            "windows": len(reference_samples),
            "videos": len(reference_ids),
        },
        "current": {
            "path": str(args.current.relative_to(ROOT)),
            "windows": len(current_samples),
            "videos": len(current_ids),
        },
        "features": {
            "modalities": list(MODALITIES),
            "embedding_dim": EMBEDDING_DIM,
            "columns": len(columns),
            "pooling": args.pooling,
        },
        "test": {
            "name": "two-sample Kolmogorov-Smirnov (two-sided), per embedding dimension",
            "alpha": args.alpha,
            "multiple_comparisons": "Benjamini-Hochberg FDR at alpha",
            "expected_false_positives_at_alpha": round(args.alpha * len(columns), 2),
        },
        "results": {
            "columns_tested": len(columns),
            "drifted_at_fdr": len(drifted),
            "drifted_share_at_fdr": round(len(drifted) / len(columns), 4),
            "mean_ks_statistic": round(sum(statistics) / len(statistics), 6),
            "max_ks_statistic": round(max(statistics), 6),
            "per_modality": per_modality,
            "top_drifted": [
                {
                    "column": columns[index],
                    "ks_statistic": round(statistics[index], 6),
                    "p_value": float(f"{p_values[index]:.6g}"),
                    "drifted_at_fdr": flags[index],
                }
                for index in ranked[: max(1, args.top)]
            ],
        },
        "claims": {
            "test_split_accessed": False,
            "accuracy_claim": False,
            "production_claim": False,
            "note": (
                "Distribution comparison only. Drift in embeddings is not a "
                "statement about label quality, accuracy, or readiness."
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"evidently_real_drift_{stamp}.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["report"] = json_path.name

    if args.html:
        try:
            import pandas as pd
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError as exc:
            raise RuntimeError(
                "Evidently (and pandas) are required for --html; "
                "install requirements-mlops.txt."
            ) from exc
        reference_frame = pd.DataFrame(reference_matrix, columns=columns)
        current_frame = pd.DataFrame(current_matrix, columns=columns)
        snapshot = Report(metrics=[DataDriftPreset()]).run(
            current_data=current_frame, reference_data=reference_frame
        )
        html_path = args.output_dir / f"evidently_real_drift_{stamp}.html"
        snapshot.save_html(str(html_path))
        summary["html_report"] = html_path.name

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
