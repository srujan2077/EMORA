"""Mark 4 GRU-vs-Transformer ablation harness: SCAFFOLD ONLY.

**This module does not train anything.** It defines the argument and
configuration surface the ablation will need, names the arms, and then refuses
to run. There is no training loop, no model construction, no data loading and no
metric computation here, and nothing in this file imports torch.

Why a scaffold rather than a working script: the ablation is the default track
(`docs/mark4/gru_vs_transformer_ablation.md`), and the one thing that must not
happen is a harness that has to be rewritten once the conditional
parameter-matched sensitivity arm is added. Fixing the surface now — arm names,
inputs, output shape — means the sensitivity arm becomes a new entry in `ARMS`
plus a read head, not a rebuild.

The pre-registered decision rule, the arms, and the capacity mismatch (+16.5%)
are documented in `docs/mark4/gru_vs_transformer_ablation.md`. This file does
not restate them and does not encode a verdict.

Running any arm exits non-zero with an `ArmNotEnabled` error. That is the
intended behaviour, not a bug.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# --- Named arm identifiers -------------------------------------------------
#
# These strings are the stable handles the ablation will report under, so they
# are defined once here rather than being composed at call sites. Renaming one
# later invalidates any recorded result keyed to it.

TRANSFORMER_ARM = "transformer_2x8_d256"
GRU_ARM = "gru_2x256_mlp2"
SENSITIVITY_ARM = "sensitivity_param_matched"

# The two candidate directions for the sensitivity arm. BOTH are placeholders:
# the shrink-vs-expand choice is an OPEN DECISION and is deliberately not made
# here or in the plan document. See "Sensitivity arm (conditional, NOT run)" in
# docs/mark4/gru_vs_transformer_ablation.md.
SENSITIVITY_STRATEGIES = ("shrink-gru", "expand-attention")


@dataclass(frozen=True)
class ArmSpec:
    """What an arm is, independent of whether it can currently run."""

    identifier: str
    family: str
    read_head: str
    # None means "not decided"; the sensitivity arm does not carry a
    # parameter target until the shrink/expand question is answered.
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

# Inputs the real harness will need. Declared as constants so the CLI and any
# future DVC stage refer to the same paths.
VAL_WINDOWS = Path("data/processed/mark3_temporal/val_windows.pt")
SEEDS = (42, 123, 456, 789, 2026)


class ArmNotEnabled(RuntimeError):
    """Raised when an arm is requested from this scaffold."""


def _strategy_choice(value: str) -> str:
    if value not in SENSITIVITY_STRATEGIES:
        raise argparse.ArgumentTypeError(
            f"unknown sensitivity strategy {value!r}; "
            f"expected one of {', '.join(SENSITIVITY_STRATEGIES)}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    """The ablation's argument surface, fixed now so it need not be rebuilt."""
    parser = argparse.ArgumentParser(
        description=(
            "Mark 4 GRU-vs-Transformer ablation (SCAFFOLD). Every arm refuses "
            "to run: no training loop exists yet."
        ),
        epilog=(
            "Planned, not run. See docs/mark4/gru_vs_transformer_ablation.md."
        ),
    )
    parser.add_argument(
        "--arm",
        choices=sorted(ARMS),
        required=True,
        help="Named arm identifier to run.",
    )
    parser.add_argument(
        "--candidate",
        choices=("metadata_aware", "split_at_gap"),
        default="split_at_gap",
        help="Validation window candidate, matching the plan's protocol.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEEDS[0],
        help=f"One of {SEEDS}; the ensemble is the mean over all five.",
    )
    parser.add_argument(
        "--val-windows",
        type=Path,
        default=VAL_WINDOWS,
        help="Cached validation windows (the only data this ablation may read).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Where per-seed results would be written.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=40,
        help="Ceiling from the controlled run's schedule.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Early-stopping patience from the controlled run's schedule.",
    )
    parser.add_argument(
        "--sensitivity-strategy",
        type=_strategy_choice,
        default=None,
        help=(
            "Only meaningful with --arm %s. UNDECIDED: both options are "
            "placeholders, not a recommendation." % SENSITIVITY_ARM
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate the surface, then refuse. Never trains."""
    args = build_parser().parse_args(argv)
    spec = ARMS[args.arm]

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
    else:
        reason = (
            f"arm {spec.identifier!r} is not enabled: this file is a scaffold. "
            "It defines the argument surface and arm names only - there is no "
            "training loop, no model, no data loading and no metrics yet"
        )

    print(f"{spec.identifier}: {reason}.", file=sys.stderr)
    print(
        "Nothing was trained and no result was produced. "
        "See docs/mark4/gru_vs_transformer_ablation.md.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
