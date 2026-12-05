"""Comparison harness for the Mark 4 GRU-vs-Transformer ablation.

Reads ``reports/mark4/ablation/*/seed_*.json``, validates each file against the
pre-registered key set, and:

- If any of the 10 expected primary files (5 seeds x 2 arms) is missing:
  prints the missing list and exits 1. Does NOT write comparison.json.
- If all 10 are present: applies the pre-registered decision rule and writes
  ``reports/mark4/ablation/comparison.json`` with the three-row table data,
  per-seed margins, worst per-emotion F1 per arm, and a verdict of exactly
  ``adopt_gru`` | ``keep_transformer`` | ``inconclusive``.

``inconclusive`` is the correct verdict when the sensitivity arm has not run:
a primary-arm win without the sensitivity arm is not sufficient to adopt, so a
would-be ``adopt_gru`` from primary data alone is recorded as ``inconclusive``
with reason ``sensitivity arm not run``. The harness never upgrades it.

No value is fabricated. A missing per-emotion F1 exits 1.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ABLATION_DIR = ROOT / "reports" / "mark4" / "ablation"
PRIMARY_ARMS = ("transformer_2x8_d256", "gru_2x256_mlp2")
SENSITIVITY_ARM = "sensitivity_param_matched"
SEEDS = (42, 123, 456, 789, 2026)
EMOTIONS = ("happy", "sad", "anger", "surprise", "disgust", "fear")
CONSUMED_KEYS = ("params", "macro_f1", "per_emotion_f1", "subset_accuracy", "seed")
FROZEN_THRESHOLD = 0.4629447664
MARGIN_MIN = 0.005
PER_EMOTION_DROP_MAX = 0.02


def _is_nan(x) -> bool:
    try:
        return x != x
    except Exception:
        return False


def main() -> int:
    # 1. Check the 10 expected primary files.
    missing: list[str] = []
    primary_files: dict[tuple[str, int], Path] = {}
    for arm in PRIMARY_ARMS:
        for seed in SEEDS:
            p = ABLATION_DIR / arm / f"seed_{seed}.json"
            primary_files[(arm, seed)] = p
            if not p.exists():
                missing.append(str(p.relative_to(ROOT)))

    if missing:
        print("missing primary output files:")
        for m in missing:
            print(f"  - {m}")
        print("comparison.json NOT written.")
        return 1

    # 2. Load and validate.
    data: dict[tuple[str, int], dict] = {}
    for arm in PRIMARY_ARMS:
        for seed in SEEDS:
            p = primary_files[(arm, seed)]
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"unreadable {p}: {exc}", file=sys.stderr)
                return 1
            if not isinstance(obj, dict):
                print(f"not an object: {p}", file=sys.stderr)
                return 1
            for k in CONSUMED_KEYS:
                if k not in obj:
                    print(f"missing key {k!r} in {p}", file=sys.stderr)
                    return 1
            pe = obj["per_emotion_f1"]
            if not isinstance(pe, dict):
                print(f"per_emotion_f1 not an object in {p}", file=sys.stderr)
                return 1
            for e in EMOTIONS:
                if e not in pe:
                    print(f"missing per-emotion F1 {e!r} in {p}", file=sys.stderr)
                    return 1
                if _is_nan(pe[e]):
                    print(f"NaN per-emotion F1 {e!r} in {p}", file=sys.stderr)
                    return 1
            if obj.get("arm") not in (None, arm):
                print(f"arm mismatch in {p}: {obj.get('arm')!r} != {arm!r}", file=sys.stderr)
                return 1
            if int(obj["seed"]) != seed:
                print(f"seed mismatch in {p}: {obj['seed']!r} != {seed}", file=sys.stderr)
                return 1
            for k in ("macro_f1", "subset_accuracy", "params"):
                if _is_nan(obj[k]):
                    print(f"NaN {k} in {p}", file=sys.stderr)
                    return 1
            data[(arm, seed)] = obj

    # 3. Sensitivity arm presence.
    sens_files = [ABLATION_DIR / SENSITIVITY_ARM / f"seed_{s}.json" for s in SEEDS]
    sensitivity_ran = all(p.exists() for p in sens_files)
    sensitivity_data = {}
    if sensitivity_ran:
        for seed in SEEDS:
            p = ABLATION_DIR / SENSITIVITY_ARM / f"seed_{seed}.json"
            try:
                o = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"unreadable {p}: {exc}", file=sys.stderr)
                return 1
            for k in CONSUMED_KEYS:
                if k not in o:
                    print(f"missing key {k!r} in {p}", file=sys.stderr)
                    return 1
            pe = o["per_emotion_f1"]
            if not isinstance(pe, dict) or any(e not in pe for e in EMOTIONS):
                print(f"incomplete per_emotion_f1 in {p}", file=sys.stderr)
                return 1
            sensitivity_data[seed] = o

    # 4. Compute primary comparison.
    t_macros = [data[("transformer_2x8_d256", s)]["macro_f1"] for s in SEEDS]
    g_macros = [data[("gru_2x256_mlp2", s)]["macro_f1"] for s in SEEDS]
    margins = [g_macros[i] - t_macros[i] for i in range(len(SEEDS))]
    all_five_wins = all(m > 0 for m in margins)
    mean_margin = sum(margins) / len(margins)

    # per-emotion five-seed means
    t_pe_mean = {e: sum(data[("transformer_2x8_d256", s)]["per_emotion_f1"][e] for s in SEEDS) / len(SEEDS) for e in EMOTIONS}
    g_pe_mean = {e: sum(data[("gru_2x256_mlp2", s)]["per_emotion_f1"][e] for s in SEEDS) / len(SEEDS) for e in EMOTIONS}
    per_emotion_drops = {e: g_pe_mean[e] - t_pe_mean[e] for e in EMOTIONS}
    no_major_drop = all(d >= -PER_EMOTION_DROP_MAX for d in per_emotion_drops.values())

    t_sa = sum(data[("transformer_2x8_d256", s)]["subset_accuracy"] for s in SEEDS) / len(SEEDS)
    g_sa = sum(data[("gru_2x256_mlp2", s)]["subset_accuracy"] for s in SEEDS) / len(SEEDS)
    sa_not_fall = g_sa >= t_sa

    primary_win = all_five_wins and mean_margin >= MARGIN_MIN and no_major_drop and sa_not_fall

    # 5. Verdict.
    if primary_win:
        if sensitivity_ran:
            verdict = "adopt_gru"
            reason = "primary decision rule satisfied and sensitivity arm completed"
        else:
            verdict = "inconclusive"
            reason = "sensitivity arm not run"
    else:
        verdict = "keep_transformer"
        # reason: which clause failed
        reasons = []
        if not all_five_wins:
            reasons.append("not all five seeds won")
        if mean_margin < MARGIN_MIN:
            reasons.append(f"mean margin {mean_margin:.6f} < {MARGIN_MIN}")
        if not no_major_drop:
            dropped = [e for e in EMOTIONS if per_emotion_drops[e] < -PER_EMOTION_DROP_MAX]
            reasons.append(f"per-emotion drop > {PER_EMOTION_DROP_MAX} in {dropped}")
        if not sa_not_fall:
            reasons.append("subset_accuracy fell")
        reason = "primary decision rule not satisfied: " + "; ".join(reasons)

    # 6. worst per-emotion F1 per arm (min over emotions of five-seed mean).
    def worst_pe(arm):
        means = {e: sum(data[(arm, s)]["per_emotion_f1"][e] for s in SEEDS) / len(SEEDS) for e in EMOTIONS}
        return min(means.values()), means

    t_worst, t_pe_means = worst_pe("transformer_2x8_d256")
    g_worst, g_pe_means = worst_pe("gru_2x256_mlp2")

    t_params = data[("transformer_2x8_d256", SEEDS[0])]["params"]
    g_params = data[("gru_2x256_mlp2", SEEDS[0])]["params"]

    # sensitivity row
    if sensitivity_ran:
        s_macros = [sensitivity_data[s]["macro_f1"] for s in SEEDS]
        s_params = sensitivity_data[SEEDS[0]]["params"]
        s_pe = {e: sum(sensitivity_data[s]["per_emotion_f1"][e] for s in SEEDS) / len(SEEDS) for e in EMOTIONS}
        s_worst = min(s_pe.values())
        s_sa = sum(sensitivity_data[s]["subset_accuracy"] for s in SEEDS) / len(SEEDS)
        s_row = {
            "arm": SENSITIVITY_ARM,
            "params": int(s_params),
            "per_seed_macro_f1": [float(x) for x in s_macros],
            "mean_margin_vs_frozen_0_5": float(sum(s_macros) / len(s_macros) - FROZEN_THRESHOLD),
            "worst_per_emotion_f1": float(s_worst),
            "per_emotion_mean_f1": {e: float(s_pe[e]) for e in EMOTIONS},
            "mean_subset_accuracy": float(s_sa),
        }
    else:
        s_row = {
            "arm": SENSITIVITY_ARM,
            "params": None,
            "per_seed_macro_f1": None,
            "mean_margin_vs_frozen_0_5": None,
            "worst_per_emotion_f1": None,
            "per_emotion_mean_f1": None,
            "mean_subset_accuracy": None,
        }

    table = [
        {
            "arm": "transformer_2x8_d256",
            "params": int(t_params),
            "per_seed_macro_f1": [float(x) for x in t_macros],
            "mean_margin_vs_frozen_0_5": float(sum(t_macros) / len(t_macros) - FROZEN_THRESHOLD),
            "worst_per_emotion_f1": float(t_worst),
            "per_emotion_mean_f1": {e: float(t_pe_means[e]) for e in EMOTIONS},
            "mean_subset_accuracy": float(t_sa),
        },
        {
            "arm": "gru_2x256_mlp2",
            "params": int(g_params),
            "per_seed_macro_f1": [float(x) for x in g_macros],
            "mean_margin_vs_frozen_0_5": float(sum(g_macros) / len(g_macros) - FROZEN_THRESHOLD),
            "worst_per_emotion_f1": float(g_worst),
            "per_emotion_mean_f1": {e: float(g_pe_means[e]) for e in EMOTIONS},
            "mean_subset_accuracy": float(g_sa),
        },
        s_row,
    ]

    result = {
        "table": table,
        "per_seed_margins": [float(m) for m in margins],
        "worst_per_emotion_f1": {
            "transformer_2x8_d256": float(t_worst),
            "gru_2x256_mlp2": float(g_worst),
        },
        "per_emotion_drops_gru_minus_transformer": {
            e: float(per_emotion_drops[e]) for e in EMOTIONS
        },
        "sensitivity_ran": bool(sensitivity_ran),
        "verdict": verdict,
        "reason": reason,
    }

    out_path = ABLATION_DIR / "comparison.json"
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    # atomic
    import os
    os.replace(tmp, out_path)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
