"""Reproduce the frozen Mark 3 validation baseline (validation-only).

    python -m emora.eval.baseline

What it does
------------
1. Loads the contract in ``configs/baseline_contract.json`` (reference metrics
   plus an explicit tolerance with its reason).
2. Verifies the five checkpoint files against the SHA-256 values in the
   versioned baseline pin, and verifies the validation split's video-ID-set
   hash against the pinned value.
3. Loads ONLY ``data/processed/mark3_temporal/val_windows.pt`` plus the five
   checkpoints, runs the frozen five-model ensemble at fixed 0.5 thresholds,
   and reuses the locked evaluator's metric code unmodified.
4. Compares macro-F1 / micro-F1 / subset accuracy to the reference within the
   contract tolerance, writes a JSON report, and logs it to MLflow.

What it refuses to do
---------------------
* Never opens ``train_windows.pt``. An audit hook raises if anything tries, and
  the report records ``train_split_opened: false``.
* Never opens the protected test split or the tracked test-evaluation report.
  Both are sealed behind ``EMORA_ALLOW_TEST_SPLIT=1``; the harness never sets
  it and installs the audit hook that enforces it.
* Never changes a tolerance to make a run pass. A mismatch is a reported
  fail result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emora.eval.contract import (  # noqa: E402
    CONTRACT_PATH,
    load_contract,
    compare_metrics,
)
from emora.hashing import sha256_file, sha256_payload  # noqa: E402
from emora.pin import load_pin, test_video_id_set_sha256  # noqa: E402
from emora.protection import enforce_sealed_paths, sealed_paths  # noqa: E402

# Imported, never modified: the frozen evaluation code is the reference
# implementation of preprocessing, ensembling, and metric definitions.
from scripts.evaluate_mark3_step3_final import (  # noqa: E402
    CANDIDATE,
    EMOTION_NAMES,
    EXPECTED_MODEL_CONFIG,
    EXPERIMENT_ROOT,
    SEEDS,
    ensemble_predictions,
    finite_thresholds,
    load_models,
    loader_for,
    metric_report,
    resolve_device,
    validate_input_embeddings,
)
from scripts.train_mark3_step3_controlled import (  # noqa: E402
    DATA_DIR,
    CandidateDataset,
)

TRAIN_WINDOWS = DATA_DIR / "train_windows.pt"
VAL_WINDOWS = DATA_DIR / "val_windows.pt"
REPORT_DIR = ROOT / "reports" / "repro"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the frozen Mark 3 validation baseline."
    )
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument(
        "--tolerance-profile",
        choices=("same_hardware", "shared_hardware_ci"),
        help="Contract tolerance profile; defaults to the contract default.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="Manual absolute tolerance; requires --tolerance-reason.",
    )
    parser.add_argument("--tolerance-reason", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--experiment-root", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--tracking-uri",
        default=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
    )
    parser.add_argument("--experiment", default="EMORA-Mark3-Validation")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args(argv)


def git_value(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def checkpoint_paths(root: Path) -> list[Path]:
    paths = [root / f"seed_{seed}" / CANDIDATE / "best.pt" for seed in SEEDS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing ensemble checkpoints: {missing}")
    return paths


def verify_checkpoint_hashes(paths: list[Path], pin: dict) -> list[dict]:
    pinned = pin["checkpoints"]
    verified = []
    for path, seed in zip(paths, SEEDS):
        entry = pinned.get(str(seed))
        if entry is None:
            raise SystemExit(f"Seed {seed} is absent from the baseline pin.")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise SystemExit(
                "Checkpoint drift for seed "
                f"{seed}: {actual} != pinned {entry['sha256']} ({path})"
            )
        verified.append(
            {
                "seed": seed,
                "path": path.resolve().relative_to(ROOT).as_posix(),
                "sha256": actual,
                "matches_pin": True,
            }
        )
    return verified


def validation_fingerprint(dataset: CandidateDataset, pin: dict) -> dict:
    """Prove the val split is the frozen one, using the pinned hash."""
    video_ids = sorted({str(sample["video_id"]) for sample in dataset.samples})
    digest = sha256_payload(video_ids)
    expected_hash = pin["split"]["video_id_set_sha256"]["val"]
    expected_windows = int(pin["split"]["expected_windows"]["val"])
    if digest != expected_hash:
        raise SystemExit(
            f"Validation split drift: video-ID hash {digest} != pinned {expected_hash}"
        )
    if len(dataset.samples) != expected_windows:
        raise SystemExit(
            f"Validation split drift: {len(dataset.samples)} windows != pinned "
            f"{expected_windows}"
        )
    return {
        "windows": len(dataset.samples),
        "videos": len(video_ids),
        "video_id_set_sha256": digest,
        "matches_pin": True,
    }


def output_path(requested: Path | None) -> Path:
    if requested is not None:
        return requested if requested.is_absolute() else ROOT / requested
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPORT_DIR / f"mark3_baseline_repro_{stamp}.json"


def log_to_mlflow(args, report: dict, report_path: Path) -> str:
    import mlflow  # imported lazily so --no-mlflow needs no tracking stack

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    run_name = f"mark3-baseline-repro-{report['run']['timestamp_utc']}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "protocol": report["protocol"],
                "candidate": report["reference"]["candidate"],
                "ensemble_seeds": ",".join(map(str, SEEDS)),
                "threshold_policy": "fixed_0.5",
                "device": report["runtime"]["device"],
                "git_commit": report["run"]["git_commit"],
                "git_dirty": report["run"]["git_dirty"],
                "contract_path": report["contract"]["path"],
                "tolerance": report["contract"]["tolerance_used"],
                "tolerance_profile": report["contract"]["tolerance_profile"],
                "reference_run_id": report["reference"]["mlflow_run_id"],
                "validation_windows": report["validation"]["windows"],
                "validation_artifact_sha256": report["artifacts"][
                    "val_windows_sha256"
                ],
                "test_split_accessed": False,
                "train_split_opened": False,
            }
        )
        measured = report["measured"]["metrics"]
        mlflow.log_metrics(
            {
                "validation_macro_f1": measured["macro_f1"],
                "validation_micro_f1": measured["micro_f1"],
                "validation_subset_accuracy": measured["subset_accuracy"],
                "repro_abs_diff_macro_f1": report["comparison"]["metrics"][
                    "macro_f1"
                ]["absolute_difference"],
                "repro_abs_diff_micro_f1": report["comparison"]["metrics"][
                    "micro_f1"
                ]["absolute_difference"],
                "repro_abs_diff_subset_accuracy": report["comparison"]["metrics"][
                    "subset_accuracy"
                ]["absolute_difference"],
            }
        )
        for name, values in measured["per_emotion"].items():
            mlflow.log_metric(f"validation_{name}_f1", values["f1"])
        mlflow.log_artifact(str(report_path), artifact_path="repro")
        return run.info.run_id


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    contract = load_contract(
        args.contract,
        profile=args.tolerance_profile,
        override=args.tolerance,
        override_reason=args.tolerance_reason,
    )
    pin = load_pin()

    # Seal the test split and the test-derived report, and forbid the training
    # artifact outright. Both are hard failures, not warnings.
    enforce_sealed_paths(also_forbid=[TRAIN_WINDOWS])

    data_dir = Path(args.data_dir).resolve()
    val_path = data_dir / "val_windows.pt"
    if not val_path.is_file():
        raise SystemExit(f"Missing validation artifact: {val_path}")
    if val_path.name != "val_windows.pt":
        raise SystemExit(f"Refusing a non-validation artifact: {val_path}")

    device = resolve_device(args.device)
    compute_device = torch.device(device)
    if compute_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(compute_device)

    started = time.perf_counter()
    paths = checkpoint_paths(Path(args.experiment_root).resolve())
    verified_checkpoints = verify_checkpoint_hashes(paths, pin)
    models, checkpoint_metadata = load_models(paths, compute_device)
    dataset = CandidateDataset(val_path, CANDIDATE)
    validate_input_embeddings(dataset)
    fingerprint = validation_fingerprint(dataset, pin)
    labels, probabilities = ensemble_predictions(
        models, loader_for(dataset), compute_device
    )
    thresholds = np.full(len(EMOTION_NAMES), 0.5, dtype=np.float32)
    finite_thresholds(thresholds)
    metrics = metric_report(labels, probabilities, thresholds)
    elapsed = time.perf_counter() - started

    peak_vram_mb = None
    if compute_device.type == "cuda":
        peak_vram_mb = round(
            torch.cuda.max_memory_allocated(compute_device) / (1024 ** 2), 2
        )

    passed, comparison = compare_metrics(
        metrics, contract.reference_metrics, contract.tolerance
    )

    report_path = output_path(args.output)
    report = {
        "schema_version": 1,
        "protocol": "Frozen Mark 3 validation reproduction (validation-only)",
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(git_value("status", "--porcelain")),
        },
        "contract": {
            "path": contract.path.resolve().relative_to(ROOT).as_posix(),
            "tolerance_used": contract.tolerance,
            "tolerance_profile": contract.tolerance_profile,
            "tolerance_reason": contract.tolerance_reason,
            "tolerance_source": contract.tolerance_source,
        },
        "reference": {
            "mlflow_run_id": contract.reference["mlflow_run_id"],
            "mlflow_experiment": contract.reference["mlflow_experiment"],
            "git_commit": contract.reference["git_commit"],
            "candidate": contract.reference["candidate"],
            "ensemble_seeds": contract.reference["ensemble_seeds"],
            "threshold_policy": contract.reference["threshold_policy"],
            "validation_windows": contract.reference["validation_windows"],
            "evaluation_condition": contract.reference["evaluation_condition"],
            "metrics": contract.reference_metrics,
        },
        "validation": fingerprint,
        "artifacts": {
            "val_windows_path": val_path.relative_to(ROOT).as_posix()
            if val_path.is_relative_to(ROOT)
            else str(val_path),
            "val_windows_sha256": sha256_file(val_path),
            "checkpoints": verified_checkpoints,
            "checkpoint_headers": checkpoint_metadata,
        },
        "measured": {
            "metrics": metrics,
            "numbers_kind": "measured by this run",
        },
        "comparison": {
            "rule": "abs(measured - reference) <= tolerance per metric",
            "tolerance_used": contract.tolerance,
            "tolerance_profile": contract.tolerance_profile,
            "metrics": comparison,
            "passed": passed,
            "head_matches_pinned_commit_metrics": passed,
            "pinned_commit": contract.reference["git_commit"],
        },
        "runtime": {
            "device": str(compute_device),
            "gpu_name": torch.cuda.get_device_name(0)
            if compute_device.type == "cuda"
            else None,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "total_seconds": round(elapsed, 3),
            "timing_scope": "checkpoint verification + model load + val load + ensemble inference + metrics",
            "peak_vram_allocated_mb": peak_vram_mb,
            "peak_vram_metric": "torch.cuda.max_memory_allocated (allocator peak, not whole-device usage)",
        },
        "protection": {
            "test_split_accessed": False,
            "test_split_opened": False,
            "test_report_opened": False,
            "train_split_opened": False,
            "sealed_env_var": "EMORA_ALLOW_TEST_SPLIT",
            "sealed_paths_present": [
                path.relative_to(ROOT).as_posix() for path in sealed_paths()
            ],
            "pinned_test_video_id_set_sha256": test_video_id_set_sha256(),
            "enforcement": "process-wide audit hook (open events) + sealed_open wrapper",
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.no_mlflow:
        run_id = log_to_mlflow(args, report, report_path)
        report["mlflow"] = {"run_id": run_id, "experiment": args.experiment}
        report_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    print("EMORA Mark 3 frozen baseline reproduction (validation-only)")
    print(f"  git HEAD            : {report['run']['git_commit']}")
    print(f"  device              : {report['runtime']['device']}")
    print(f"  validation windows  : {fingerprint['windows']} / {fingerprint['videos']} videos")
    print(f"  tolerance used      : {contract.tolerance} ({contract.tolerance_profile})")
    for key, values in comparison.items():
        print(
            f"  {key:<17}: measured {values['measured']:.10f} | "
            f"reference {values['reference']:.10f} | "
            f"|diff| {values['absolute_difference']:.3e} | "
            f"{'PASS' if values['within_tolerance'] else 'FAIL'}"
        )
    print(f"  runtime             : {elapsed:.2f} s")
    print(f"  peak VRAM allocated : {peak_vram_mb} MiB" if peak_vram_mb is not None else "  peak VRAM allocated : n/a (CPU)")
    print(f"  report              : {report_path}")
    print(
        "RESULT: "
        + ("PASS - HEAD reproduces the pinned-commit validation metrics"
           if passed else "FAIL - HEAD does not reproduce the pinned-commit validation metrics")
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
