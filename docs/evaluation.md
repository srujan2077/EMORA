# EMORA Mark 3 Evaluation

## Evaluation contract

The reported Mark 3 result is validation-only. The fixed candidate is
`split_at_gap`, using five checkpoints with seeds `42, 123, 456, 789, 2026`.
The decision threshold is fixed at `0.5` for every emotion.

The normal validation workflow must not load the locked test split and must
never pass `--evaluate-test`.

## Hard gates

These are gates, not advice. A claim whose gate has not passed is not made,
regardless of how good an implementation looks or how plausible the numbers are.

1. **Sealed test split.** `data/processed/mark3_temporal/test_windows.pt` and
   `reports/mark3_step3_final_*.json` are readable only with
   `EMORA_ALLOW_TEST_SPLIT=1`, which no normal workflow sets. No test-set number
   appears in this repository's claims.
2. **Mark 3 frozen.** Architecture, weights, seeds `42/123/456/789/2026`,
   thresholds, and evaluation methodology are fixed. A change to any of them
   produces a different model that must be reported as such, never as "Mark 3".
3. **Feature-extractor cache equivalence.** *No raw-media, streaming, or
   cross-dataset claim may be made before the cache-equivalence check passes.*
   Mark 3 consumes 768-d vectors, so a wrong-but-768-d extractor fails silently
   and confidently. The check — sample, models, pooling parity, tolerance, and
   what a pass means — is specified in
   `docs/mark4/feature_extractor_equivalence_plan.md`. It is **BLOCKED** today:
   `data/raw/` is empty and no equivalence number exists.

## Recorded validation metrics

The local MLflow experiment is `EMORA-Mark3-Validation`. The recorded run is:

```text
Run ID: a4e76034035844d2b0d0cb89458b94b2
Validation windows: 973
Macro-F1: 0.4629447664
Micro-F1: 0.5219874358
Subset accuracy: 0.2178828366
```

These metrics are validation measurements, not test-set results. They should
not be presented as a production generalization guarantee.

## Provenance

The MLflow wrapper records:

- candidate and ensemble seeds;
- fixed threshold policy and emotion order;
- Git commit;
- evaluator SHA-256;
- validation artifact SHA-256;
- each checkpoint SHA-256;
- overall and per-emotion metrics;
- `validation/mark3_validation_report.json`.

The retrieved validation report records `test_split_accessed: false`,
`test_split_loaded: false`, and `test_metrics_logged: false`.

## Safe commands

Validation manifest generation is metadata-oriented:

```powershell
cd C:\SRUJAN\multimodal_ai
.\.venv\Scripts\python.exe scripts\create_validation_manifest.py
```

To record a validation-only MLflow run:

```powershell
.\.venv\Scripts\python.exe scripts\log_mark3_validation_mlflow.py --device cpu
```

Do not run these commands against the locked test split, and do not use
`--evaluate-test`.

## Reproduction harness

`python -m emora.eval.baseline` re-derives the three recorded metrics from the
five pinned checkpoints at fixed `0.5` thresholds and compares them to the
contract within a stated tolerance. `make repro` is the same command. See
`docs/reproducibility.md` for tolerances, runtime distribution, and what is
still unverified.

## Limitations

- Validation is conditional on the frozen checkpoints and selected
  validation artifact.
- The DVC stage now declares an output and has a lockfile, but no DVC remote is
  configured, so artifacts are local-only and not `dvc pull`-able elsewhere.
- The validation data and checkpoints are local-only until DVC artifact
  references and an approved remote are established.
- Drift monitoring is not accuracy evaluation; accuracy claims require
  ground-truth labels and a valid protocol.
- No claim is made about hosted CI, Docker runtime behavior, raw-media
  inference, or generalization beyond this validation evidence.
