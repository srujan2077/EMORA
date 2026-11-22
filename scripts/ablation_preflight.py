"""Pre-flight validator for the Mark 4 GRU-vs-Transformer ablation.

Read-only: it never trains, never writes reports, and never consumes
val_windows.pt beyond an existence check. Missing outputs and a missing
val_windows.pt are *expected* on a clean clone and are reported, not treated
as failures. Hard failures (seeds drift, frozen threshold absent from the doc)
exit 1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS_PATH = ROOT / "configs" / "seeds.json"
EXPECTED_SEEDS = [42, 123, 456, 789, 2026]
VAL_WINDOWS_PATH = ROOT / "data" / "processed" / "mark3_temporal" / "val_windows.pt"
ARMS = ("transformer_2x8_d256", "gru_2x256_mlp2")
ABLATION_DOC = ROOT / "docs" / "mark4" / "gru_vs_transformer_ablation.md"
FROZEN_THRESHOLD = 0.4629447664
GITIGNORE_PATH = ROOT / ".gitignore"
REPORTS_DIR_REL = "reports/mark4/"


def main() -> int:
    hard_failures: list[str] = []
    tolerated: list[str] = []
    info: list[tuple[str, str]] = []

    # 1. seeds.json parses and equals the frozen set.
    try:
        seeds_data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
        seeds = seeds_data.get("seeds")
        if seeds != EXPECTED_SEEDS:
            hard_failures.append(
                f"seeds.json drift: got {seeds!r}, expected {EXPECTED_SEEDS!r}"
            )
        else:
            info.append(("seeds.json", f"OK {seeds}"))
    except Exception as exc:
        hard_failures.append(f"seeds.json unreadable: {exc}")

    # 2. val_windows.pt presence (tolerated absence).
    if VAL_WINDOWS_PATH.exists():
        info.append(("val_windows.pt", "present"))
    else:
        tolerated.append("val_windows.pt absent (dvc pull required)")

    # 3. Ten expected output files.
    present = 0
    missing: list[str] = []
    for arm in ARMS:
        for seed in EXPECTED_SEEDS:
            rel = f"reports/mark4/ablation/{arm}/seed_{seed}.json"
            if (ROOT / rel).exists():
                present += 1
            else:
                missing.append(rel)
    info.append(("output files", f"{present} present / {len(missing)} missing of 10"))

    # 4. Frozen threshold recorded in the ablation doc (hard check).
    try:
        doc_text = ABLATION_DOC.read_text(encoding="utf-8")
        if str(FROZEN_THRESHOLD) not in doc_text:
            hard_failures.append(
                f"frozen threshold {FROZEN_THRESHOLD} not found in {ABLATION_DOC}"
            )
        else:
            info.append(("frozen threshold", f"OK {FROZEN_THRESHOLD} in doc"))
    except Exception as exc:
        hard_failures.append(f"ablation doc unreadable: {exc}")

    # 5. reports/mark4/ not in .gitignore (report only).
    try:
        gi = GITIGNORE_PATH.read_text(encoding="utf-8")
        ignored = REPORTS_DIR_REL in gi or "reports/mark4" in gi
        info.append(("reports/mark4 in .gitignore", "YES (unexpected)" if ignored else "no"))
    except Exception as exc:
        info.append(("reports/mark4 in .gitignore", f"unreadable: {exc}"))

    # Summary table.
    print("== ablation pre-flight ==")
    for k, v in info:
        print(f"  {k:32s} {v}")
    if tolerated:
        print("  tolerated:")
        for t in tolerated:
            print(f"    - {t}")
    if missing:
        print("  missing outputs:")
        for m in missing:
            print(f"    - {m}")
    if hard_failures:
        print("  HARD FAILURES:")
        for h in hard_failures:
            print(f"    - {h}")
        return 1
    print("  result: OK (absences tolerated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
