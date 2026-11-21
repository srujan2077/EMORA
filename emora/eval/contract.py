"""Baseline contract: reference metrics plus an explicit, recorded tolerance.

Every number in ``configs/baseline_contract.json`` is a recorded measurement:
the reference values are the validation metrics of MLflow run
``a4e76034035844d2b0d0cb89458b94b2`` (experiment ``EMORA-Mark3-Validation``,
git commit 90c03eb), which is the validation-only preflight of the frozen
Mark 3 baseline. Nothing here is estimated.

Tolerance is a contract value, not a constant buried in code, so a run cannot
quietly loosen it. ``--tolerance`` is possible but requires a written reason,
which is copied into the JSON report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "configs" / "baseline_contract.json"

METRIC_KEYS = ("macro_f1", "micro_f1", "subset_accuracy")


@dataclass(frozen=True)
class Contract:
    path: Path
    payload: dict
    tolerance: float
    tolerance_profile: str
    tolerance_reason: str
    tolerance_source: str

    @property
    def reference(self) -> dict:
        return self.payload["reference"]

    @property
    def reference_metrics(self) -> dict[str, float]:
        return {
            key: float(self.reference["metrics"][key]) for key in METRIC_KEYS
        }


def load_contract(
    path: Path = CONTRACT_PATH,
    profile: str | None = None,
    override: float | None = None,
    override_reason: str | None = None,
) -> Contract:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported contract schema in {path}.")
    if not all(key in payload["reference"]["metrics"] for key in METRIC_KEYS):
        raise ValueError(f"Contract {path} is missing reference metrics.")

    tolerance_block = payload["tolerance"]
    profiles = tolerance_block["profiles"]
    reasons = tolerance_block["reasons"]

    if override is not None:
        if not override_reason or not override_reason.strip():
            raise ValueError(
                "Overriding the contract tolerance requires --tolerance-reason."
            )
        return Contract(
            path=path,
            payload=payload,
            tolerance=float(override),
            tolerance_profile="manual_override",
            tolerance_reason=override_reason.strip(),
            tolerance_source="command_line_override",
        )

    selected = profile or tolerance_block["default_profile"]
    if selected not in profiles:
        raise ValueError(
            f"Unknown tolerance profile {selected!r}; "
            f"available: {sorted(profiles)}"
        )
    return Contract(
        path=path,
        payload=payload,
        tolerance=float(profiles[selected]),
        tolerance_profile=selected,
        tolerance_reason=str(reasons[selected]),
        tolerance_source="configs/baseline_contract.json",
    )


def compare_metrics(
    measured: dict, reference: dict, tolerance: float
) -> tuple[bool, dict[str, dict]]:
    """Compare the three headline metrics with one absolute tolerance."""
    results: dict[str, dict] = {}
    passed = True
    for key in METRIC_KEYS:
        measured_value = float(measured[key])
        reference_value = float(reference[key])
        difference = abs(measured_value - reference_value)
        metric_passed = difference <= tolerance
        passed = passed and metric_passed
        results[key] = {
            "measured": measured_value,
            "reference": reference_value,
            "absolute_difference": difference,
            "within_tolerance": metric_passed,
        }
    return passed, results
