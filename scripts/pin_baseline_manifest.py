"""Pin the EMORA Mark 3 baseline so it can be proven unchanged.

The frozen Mark 3 baseline is
``checkpoints/mark3_step3/multiseed_20261027/seed_<seed>/split_at_gap/``
for seeds 42, 123, 456, 789, 2026. ``checkpoints/`` and ``data/processed/``
are gitignored, and DVC has no verified remote, so neither the weights nor
the split are versioned anywhere. This script closes that gap by recording
content hashes in a small JSON file that *is* versioned.

It pins three things:

1. The train/val/test split, read from ``mark2_index.csv`` -- the file the
   Mark 3 feature shards were actually built from. The split is read, never
   recomputed, so this records what was used rather than what would be
   regenerated today.
2. The five frozen checkpoint files.
3. The reports the recorded metrics came from.

Usage
-----
    python scripts/pin_baseline_manifest.py --write   # record the pin
    python scripts/pin_baseline_manifest.py --check   # verify, non-zero on drift

``--check`` is intended for CI and for the start of every future experiment.
This script never writes outside ``audit-results/baseline_pin/`` and never
touches checkpoints, features, or the protected test split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INDEX_CSV = ROOT / "data" / "processed" / "mark2" / "mark2_index.csv"
SEQUENCE_SUMMARY = ROOT / "data" / "processed" / "mark3_temporal" / "sequence_summary.json"
CHECKPOINT_ROOT = ROOT / "checkpoints" / "mark3_step3" / "multiseed_20261027"
AGGREGATE_REPORT = CHECKPOINT_ROOT / "aggregate_report.json"
FINAL_REPORT = ROOT / "reports" / "mark3_step3_final_20261027_151500.json"
PIN_PATH = ROOT / "audit-results" / "baseline_pin" / "mark3_baseline_pin.json"

CANDIDATE = "split_at_gap"
SEEDS = (42, 123, 456, 789, 2026)
EMOTIONS = ("happy", "sad", "anger", "surprise", "disgust", "fear")

# Counts recorded in data/processed/mark3_temporal/sequence_summary.json.
# The split is validated against these so a silent reshuffle cannot pass.
EXPECTED_SPLIT = {
    "train": {"videos": 800, "windows": 5004},
    "val": {"videos": 171, "windows": 973},
    "test": {"videos": 173, "windows": 884},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_payload(payload: object) -> str:
    """Hash a canonical JSON encoding, so ordering cannot change the digest."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def read_split() -> dict[str, list[str]]:
    """Return sorted unique video IDs per split, read from the index CSV."""
    if not INDEX_CSV.exists():
        raise SystemExit(f"Missing split index: {INDEX_CSV}")

    split_to_videos: dict[str, set[str]] = {}
    with INDEX_CSV.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = (row.get("split") or "").strip()
            video_id = (row.get("video_id") or "").strip()
            if not split or not video_id:
                continue
            split_to_videos.setdefault(split, set()).add(video_id)

    return {name: sorted(ids) for name, ids in sorted(split_to_videos.items())}


def checkpoint_path(seed: int) -> Path:
    return CHECKPOINT_ROOT / f"seed_{seed}" / CANDIDATE / "best.pt"


def build_pin() -> dict:
    if not CHECKPOINT_ROOT.exists():
        raise SystemExit(f"Missing checkpoint root: {CHECKPOINT_ROOT}")

    split = read_split()

    missing_splits = [name for name in EXPECTED_SPLIT if name not in split]
    if missing_splits:
        raise SystemExit(f"Split index is missing splits: {missing_splits}")

    mismatches = []
    for name, expected in EXPECTED_SPLIT.items():
        actual = len(split[name])
        if actual != expected["videos"]:
            mismatches.append(
                f"{name}: {actual} videos, expected {expected['videos']}"
            )
    if mismatches:
        raise SystemExit(
            "Split does not match the recorded Mark 3 split, refusing to pin:\n  "
            + "\n  ".join(mismatches)
        )

    checkpoints = {}
    for seed in SEEDS:
        path = checkpoint_path(seed)
        if not path.exists():
            raise SystemExit(f"Missing frozen checkpoint for seed {seed}: {path}")
        checkpoints[str(seed)] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    inputs = {
        "split_index_csv": INDEX_CSV
        if INDEX_CSV.exists()
        else None,
        "sequence_summary": SEQUENCE_SUMMARY,
        "aggregate_report": AGGREGATE_REPORT,
        "final_report": FINAL_REPORT,
    }
    artifacts = {}
    for name, path in inputs.items():
        if path is None or not path.exists():
            artifacts[name] = None
            continue
        artifacts[name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    recorded_metrics = {}
    if FINAL_REPORT.exists():
        try:
            payload = json.loads(FINAL_REPORT.read_text(encoding="utf-8"))
            for key in ("macro_f1", "micro_f1", "subset_accuracy", "windows"):
                if isinstance(payload, dict) and key in payload:
                    recorded_metrics[key] = payload[key]
        except (json.JSONDecodeError, OSError):
            recorded_metrics = {}

    python_version = sys.version.split()[0]
    try:
        import torch  # noqa: PLC0415 - optional, reported only if present

        torch_version: str | None = torch.__version__
    except ImportError:
        torch_version = None

    return {
        "manifest": "emora-mark3-baseline-pin",
        "schema_version": 1,
        "git_head_at_pin": git_head(),
        "baseline": {
            "candidate": CANDIDATE,
            "checkpoint_root": str(CHECKPOINT_ROOT.relative_to(ROOT)).replace("\\", "/"),
            "candidate_note": (
                "split_at_gap was chosen over metadata_aware on a non-significant "
                "paired difference (+0.0015 macro-F1, sd 0.0070, n=5 seeds). It is "
                "the frozen reporting baseline, not a demonstrated improvement."
            ),
        },
        "environment": {
            "python": python_version,
            "torch": torch_version,
        },
        "split": {
            "source": str(INDEX_CSV.relative_to(ROOT)).replace("\\", "/"),
            "policy": (
                "Video-level 70/15/15 split produced earlier by create_video_splits "
                "and materialised in mark2_index.csv. Recorded here by reading the "
                "index, not by re-running the splitter."
            ),
            "expected_windows": {
                name: values["windows"] for name, values in EXPECTED_SPLIT.items()
            },
            "video_ids": split,
            "video_counts": {name: len(ids) for name, ids in split.items()},
            "video_id_set_sha256": {
                name: sha256_payload(ids) for name, ids in split.items()
            },
            "all_video_ids_sha256": sha256_payload(split),
        },
        "checkpoints": checkpoints,
        "artifacts": artifacts,
        "recorded_metrics": recorded_metrics,
        "notes": [
            "checkpoints/ and data/processed/ are gitignored and DVC has no verified "
            "remote; these hashes are the only versioned record of the frozen weights.",
            "The Mark 3 test split was NOT loaded by the Step 3 lineage "
            "(test_data_loaded: false), but mark3a_concat/mark3b_gated were evaluated "
            "on test earlier - see checkpoints/mark3/mark3_pooled_summary.json. "
            "Any future locked test evaluation reuses a test set that has already "
            "been seen once.",
        ],
    }


def write_pin() -> int:
    pin = build_pin()
    PIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PIN_PATH.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PIN_PATH.relative_to(ROOT)}")
    print(f"  git head at pin : {pin['git_head_at_pin']}")
    for name, count in pin["split"]["video_counts"].items():
        print(f"  {name:<5} videos    : {count}")
    print(f"  checkpoints     : {len(pin['checkpoints'])}")
    return 0


def check_pin() -> int:
    if not PIN_PATH.exists():
        print(f"FAIL: no pinned manifest at {PIN_PATH}")
        return 1

    recorded = json.loads(PIN_PATH.read_text(encoding="utf-8"))
    current = build_pin()

    failures: list[str] = []

    if recorded["split"]["all_video_ids_sha256"] != current["split"]["all_video_ids_sha256"]:
        failures.append("split membership changed")
        for name in EXPECTED_SPLIT:
            old = recorded["split"]["video_id_set_sha256"][name]
            new = current["split"]["video_id_set_sha256"][name]
            if old != new:
                failures.append(f"  {name} video-id set differs")

    for seed, entry in current["checkpoints"].items():
        old_hash = recorded["checkpoints"].get(seed, {}).get("sha256")
        if old_hash != entry["sha256"]:
            failures.append(f"checkpoint seed {seed} hash differs")

    for name, entry in current["artifacts"].items():
        old = recorded["artifacts"].get(name)
        old_hash = old.get("sha256") if old else None
        new_hash = entry.get("sha256") if entry else None
        if old_hash != new_hash:
            failures.append(f"artifact {name} hash differs")

    if failures:
        print("FAIL: Mark 3 baseline drift detected")
        for line in failures:
            print(f"  {line}")
        return 1

    print("PASS: Mark 3 baseline matches the pin")
    print(f"  pinned at   : {recorded['git_head_at_pin']}")
    print(f"  checkpoints : {len(recorded['checkpoints'])} verified")
    for name, count in recorded["split"]["video_counts"].items():
        print(f"  {name:<5} videos: {count}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pin or verify the frozen EMORA Mark 3 baseline.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="record the pin")
    group.add_argument("--check", action="store_true", help="verify against the pin")
    args = parser.parse_args()

    return write_pin() if args.write else check_pin()


if __name__ == "__main__":
    raise SystemExit(main())
