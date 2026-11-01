# EMORA Mark 3 Evaluation

## Evaluation contract

The reported Mark 3 result is validation-only. The fixed candidate is
`split_at_gap`, using five checkpoints with seeds `42, 123, 456, 789, 2026`.
The decision threshold is fixed at `0.5` for every emotion.

The normal validation workflow must not load the locked test split and must
never pass `--evaluate-test`.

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

## Limitations

- Validation is conditional on the frozen checkpoints and selected
  validation artifact.
- The current DVC stage is a validation command declaration with changed
  dependencies and no output or lockfile state.
- The validation data and checkpoints are local-only until DVC artifact
  references and an approved remote are established.
- Drift monitoring is not accuracy evaluation; accuracy claims require
  ground-truth labels and a valid protocol.
- No claim is made about hosted CI, Docker runtime behavior, or generalization
  beyond this validation evidence.
