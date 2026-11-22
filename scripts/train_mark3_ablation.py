"""Mark 4 GRU-vs-Transformer ablation harness.

The two primary arms (``transformer_2x8_d256`` and ``gru_2x256_mlp2``) are
executable: each runs the controlled Mark 3 training schedule on the cached
windows and writes one JSON per (arm, seed) under ``--output-dir``. The
conditional sensitivity arm (``sensitivity_param_matched``) is still refused,
as is ``--sensitivity-strategy``: the shrink-vs-expand choice is an open
decision and is not made here.

Nothing in this module imports torch at module scope: torch and the model
modules are imported lazily inside ``main()``, so ``import
scripts.train_mark3_ablation`` succeeds without torch and does not load it.

The frozen files (``src/models/temporal_fusion_mark3.py`` and the two
``scripts/*mark3_step3*.py``) are not modified. The GRU variant is the new
module ``src/models/temporal_fusion_mark3_gru.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# --- Named arm identifiers -------------------------------------------------

TRANSFORMER_ARM = "transformer_2x8_d256"
GRU_ARM = "gru_2x256_mlp2"
SENSITIVITY_ARM = "sensitivity_param_matched"

SENSITIVITY_STRATEGIES = ("shrink-gru", "expand-attention")

EMOTION_NAMES = ["happy", "sad", "anger", "surprise", "disgust", "fear"]

VAL_WINDOWS = Path("data/processed/mark3_temporal/val_windows.pt")
SEEDS = (42, 123, 456, 789, 2026)

OUTPUT_SCHEMA_KEYS = (
    "arm",
    "seed",
    "params",
    "candidate",
    "data",
    "threshold",
    "epochs_run",
    "macro_f1",
    "micro_f1",
    "subset_accuracy",
    "per_emotion_f1",
    "git_commit",
    "timestamp_utc",
)


@dataclass(frozen=True)
class ArmSpec:
    identifier: str
    family: str
    read_head: str
    target_parameters: int | None
    conditional: bool
    notes: str


ARMS: dict[str, ArmSpec] = {
    TRANSFORMER_ARM: ArmSpec(
        identifier=TRANSFORMER_ARM,
        family="transformer",
        read_head="2-layer, 8-head, d=256 pre-LN encoder (the frozen Mark 3 read head)",
        target_parameters=1_580_032,
        conditional=False,
        notes="Reference arm. Reuses the frozen architecture unchanged.",
    ),
    GRU_ARM: ArmSpec(
        identifier=GRU_ARM,
        family="gru",
        read_head="2-layer unidirectional GRU, hidden 256, + two 4x per-step MLPs",
        target_parameters=1_840_640,
        conditional=False,
        notes=(
            "Primary GRU arm. 1,840,640 parameters vs the encoder's 1,580,032 "
            "(+16.5%); the mismatch is reported, not controlled."
        ),
    ),
    SENSITIVITY_ARM: ArmSpec(
        identifier=SENSITIVITY_ARM,
        family="matched",
        read_head="undecided: shrink the GRU arm or enlarge the attention arm",
        target_parameters=None,
        conditional=True,
        notes=(
            "Runs only if the primary arm clears the pre-registered decision "
            "rule. Parameter target and shape are an OPEN DECISION."
        ),
    ),
}


def _strategy_choice(value: str) -> str:
    if value not in SENSITIVITY_STRATEGIES:
        raise argparse.ArgumentTypeError(
            f"unknown sensitivity strategy {value!r}; "
            f"expected one of {', '.join(SENSITIVITY_STRATEGIES)}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mark 4 GRU-vs-Transformer ablation.",
        epilog="See docs/mark4/gru_vs_transformer_ablation.md.",
    )
    parser.add_argument(
        "--arm", choices=sorted(ARMS), required=True, help="Named arm identifier."
    )
    parser.add_argument(
        "--candidate",
        choices=("metadata_aware", "split_at_gap"),
        default="split_at_gap",
        help="Validation window candidate, matching the plan's protocol.",
    )
    parser.add_argument(
        "--seed", type=int, default=SEEDS[0],
        help=f"One of {SEEDS}; the ensemble is the mean over all five.",
    )
    parser.add_argument(
        "--val-windows", type=Path, default=VAL_WINDOWS,
        help="Cached validation windows (the only data this ablation may read).",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Where per-seed results are written.",
    )
    parser.add_argument(
        "--max-epochs", type=int, default=40,
        help="Ceiling from the controlled run's schedule.",
    )
    parser.add_argument(
        "--patience", type=int, default=7,
        help="Early-stopping patience from the controlled run's schedule.",
    )
    parser.add_argument(
        "--sensitivity-strategy", type=_strategy_choice, default=None,
        help=(
            "Only meaningful with --arm %s. UNDECIDED: both options are "
            "placeholders, not a recommendation." % SENSITIVITY_ARM
        ),
    )
    return parser


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = ARMS[args.arm]

    # Sensitivity arm: still refused, exact wording.
    if spec.conditional:
        reason = (
            f"arm {spec.identifier!r} is conditional and not enabled: it runs "
            "only after the primary arm clears the pre-registered decision rule "
            "(all five seeds, macro-F1 margin >= 0.005, no per-emotion drop "
            "> 0.02). Its parameter-matched shape is an OPEN DECISION"
        )
        if args.sensitivity_strategy is None:
            reason += " and no --sensitivity-strategy was chosen"
        else:
            reason += (
                f"; {args.sensitivity_strategy!r} was supplied, but selecting a "
                "strategy here is not a decision"
            )
        print(f"{spec.identifier}: {reason}.", file=sys.stderr)
        print(
            "Nothing was trained and no result was produced. "
            "See docs/mark4/gru_vs_transformer_ablation.md.",
            file=sys.stderr,
        )
        return 2

    # Data absence checks (no real data consumed here).
    val_path = args.val_windows
    if not val_path.exists():
        print(
            f"val_windows.pt absent; dvc pull required ({val_path})",
            file=sys.stderr,
        )
        return 1
    train_path = val_path.parent / "train_windows.pt"
    if not train_path.exists():
        print(
            f"train_windows.pt absent; dvc pull required ({train_path})",
            file=sys.stderr,
        )
        return 1

    # Lazy imports: torch + model modules must not load at module scope.
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    from torch.utils.data import DataLoader  # noqa: E402

    import scripts.train_mark3_step3_controlled as ctl  # noqa: E402

    if args.arm == TRANSFORMER_ARM:
        from src.models.temporal_fusion_mark3 import TemporalFusionMark3 as ModelCls
    elif args.arm == GRU_ARM:
        from src.models.temporal_fusion_mark3_gru import (
            TemporalFusionMark3GRU as ModelCls,
        )
    else:  # pragma: no cover - guarded above
        print(f"unknown arm {args.arm!r}", file=sys.stderr)
        return 2

    ctl.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = ctl.CandidateDataset(train_path, args.candidate)
    val_dataset = ctl.CandidateDataset(val_path, args.candidate)
    try:
        ctl.validate_split_isolation(train_dataset, val_dataset)
    except ValueError as exc:
        print(f"split isolation failed: {exc}", file=sys.stderr)
        return 1

    train_loader = DataLoader(
        train_dataset, batch_size=ctl.BATCH_SIZE, shuffle=True,
        num_workers=ctl.NUM_WORKERS, collate_fn=ctl.collate_windows,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=ctl.BATCH_SIZE, shuffle=False,
        num_workers=ctl.NUM_WORKERS, collate_fn=ctl.collate_windows,
        pin_memory=torch.cuda.is_available(),
    )

    train_labels = np.stack(
        [s["labels"].detach().cpu().numpy().reshape(6) for s in train_dataset.samples]
    )
    positive_counts = train_labels.sum(axis=0)
    negative_counts = len(train_labels) - positive_counts
    if np.any(positive_counts == 0):
        print("a training emotion has no positive examples", file=sys.stderr)
        return 1
    pos_weight = np.clip(negative_counts / positive_counts, 1.0, 10.0)

    model_config = {
        "input_dim": 768, "hidden_dim": 256, "num_heads": 8,
        "num_layers": 2, "num_emotions": 6, "max_sequence_length": 8,
        "dropout": 0.15,
    }
    model = ModelCls(**model_config).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ctl.LEARNING_RATE, weight_decay=ctl.WEIGHT_DECAY
    )

    fixed_thresholds = np.full(6, 0.5, dtype=np.float32)
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    epochs_run = 0
    for epoch in range(1, args.max_epochs + 1):
        epochs_run = epoch
        _, _, _ = ctl.collect(
            model, train_loader, device, criterion, optimizer, None
        )
        val_loss, val_labels, val_probabilities = ctl.collect(
            model, val_loader, device, None, None, None
        )
        val_metrics = ctl.metrics(val_labels, val_probabilities, fixed_thresholds)
        if val_metrics["macro_f1"] > best_score + 1e-6:
            best_score = val_metrics["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    _, final_labels, final_probabilities = ctl.collect(
        model, val_loader, device, None, None, None
    )
    final_metrics = ctl.metrics(final_labels, final_probabilities, fixed_thresholds)

    # NaN guard.
    for key in ("macro_f1", "micro_f1", "subset_accuracy"):
        v = final_metrics[key]
        if v != v:  # NaN check
            print(f"metric {key} is NaN; refusing to write result", file=sys.stderr)
            return 1
    for k, v in final_metrics["per_emotion_f1"].items():
        if v != v:
            print(f"per-emotion F1 {k} is NaN; refusing to write result", file=sys.stderr)
            return 1

    params = int(sum(p.numel() for p in model.temporal_encoder.parameters()))

    result = {
        "arm": args.arm,
        "seed": int(args.seed),
        "params": params,
        "candidate": args.candidate,
        "data": {
            "path": "data/processed/mark3_temporal/val_windows.pt",
            "windows": int(len(val_dataset)),
        },
        "threshold": 0.5,
        "epochs_run": int(epochs_run),
        "macro_f1": float(final_metrics["macro_f1"]),
        "micro_f1": float(final_metrics["micro_f1"]),
        "subset_accuracy": float(final_metrics["subset_accuracy"]),
        "per_emotion_f1": {
            k: float(v) for k, v in final_metrics["per_emotion_f1"].items()
        },
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Exact key set check.
    if set(result.keys()) != set(OUTPUT_SCHEMA_KEYS):
        print("internal: result key set mismatch", file=sys.stderr)
        return 1
    if set(result["per_emotion_f1"].keys()) != set(EMOTION_NAMES):
        print("internal: per_emotion_f1 key set mismatch", file=sys.stderr)
        return 1

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seed_{args.seed}.json"
    # Atomic write.
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
