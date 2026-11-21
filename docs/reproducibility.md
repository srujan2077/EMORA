# Reproducibility: frozen Mark 3 validation baseline

This document describes the *validation-only* reproduction path added in the
Mark 4 groundwork step. It does not describe the protected test split, and
nothing here authorises reading it.

## Command

```bash
make repro          # == python -m emora.eval.baseline (from repo root)
make guard-test     # == python -m emora.protection --self-test
```

`python -m emora.eval.baseline` is the canonical entry point. The Makefile
`cd`s to the repository root before invoking it, so the working directory is
the same in a shell, in a sub-shell, and in CI.

Useful flags:

| Flag | Purpose |
| --- | --- |
| `--tolerance-profile same_hardware` | default; `1e-4` (see contract) |
| `--tolerance-profile shared_hardware_ci` | `1e-3`; different GPU/driver or CPU-only CI |
| `--tolerance X --tolerance-reason "..."` | manual bound; the reason is required and recorded |
| `--device auto\|cpu\|cuda` | inference device |
| `--no-mlflow` | skip tracking; JSON report is still written |
| `--output PATH` | explicit report path |

## What the harness does

1. Loads `configs/baseline_contract.json`: reference metrics, the tolerance in
   force, and the written reason for it.
2. Verifies the five checkpoint files against the SHA-256 values in
   `audit-results/baseline_pin/mark3_baseline_pin.json`.
3. Verifies the validation split: window count (973), video count (171), and
   the video-ID-set SHA-256 against the pinned value.
4. Loads **only** `data/processed/mark3_temporal/val_windows.pt` and the five
   checkpoints. Builds the ensemble with the locked evaluator's own functions
   (`CandidateDataset`, `ensemble_predictions`, `metric_report`) at fixed `0.5`
   thresholds, so preprocessing, ensembling, and metric definitions cannot
   drift from the frozen protocol.
5. Compares `macro_f1`, `micro_f1`, `subset_accuracy` to the reference within
   the tolerance, writes `reports/repro/mark3_baseline_repro_<UTC>.json`, and
   logs parameters, metrics, and the report to MLflow (experiment
   `EMORA-Mark3-Validation`).
6. Measures wall-clock runtime for verification + load + inference, and peak
   `torch.cuda.max_memory_allocated`.

The reference metrics are the *recorded* validation metrics of MLflow run
`a4e76034035844d2b0d0cb89458b94b2` (git commit `90c03eb`). Reproducing at
`HEAD` therefore also answers "did the pinned commit's numbers survive?".

### Failure semantics

- A metric outside tolerance is reported as `FAIL` and the process exits `1`.
  The tolerance is never widened to make a run pass; changing the bound is a
  contract edit with a new reason.
- Missing/drifted checkpoints or a drifted validation split exit before
  inference, because there would be nothing meaningful to compare.
- Peak VRAM is allocator peak, not whole-device usage. It is `null` on CPU.

## Guarded paths

`emora.protection` seals two paths:

- `data/processed/mark3_temporal/test_windows.pt`
- `reports/mark3_step3_final_*.json`

Reading either requires `EMORA_ALLOW_TEST_SPLIT=1`. Without it, `sealed_open()`
raises `SealedSplitError` naming the path, the variable, and the pinned test
video-ID-set anchor
(`b376f40c8579dbebec13f8509004bc2eb2ef2dd6daa49e5614d1870044ed5593`, read from
`audit-results/baseline_pin/mark3_baseline_pin.json`, never recomputed from the
split). `enforce_sealed_paths()` additionally installs a process-wide audit
hook, so an accidental bare `open()` also fails instead of silently reading.

`make guard-test` proves both directions in subprocesses: the same sealed paths
must be blocked with the variable unset and readable with it set to `1`.

The tracked test-evaluation report stays in the repository, pinned in
`baseline_pin.json`. It is no longer a serving input: `DEFAULT_REPORT_PATH` and
`api/config.py` now point at `configs/mark3_serving_thresholds.json`, whose
values are identical (all `0.5`).

## Design note: wiring this into CI (not implemented in this step)

The harness is deliberately **not** in `.github/workflows` yet. Doing it
properly needs three things that do not exist today:

1. **Artifact availability.** `checkpoints/` and `data/processed/` are
   gitignored and DVC has no remote, so a clean CI runner has neither the five
   `best.pt` files (~54 MB total) nor `val_windows.pt` (~41 MB). CI must obtain
   them from a cache or artifact store first, and verify them against
   `baseline_pin.json` afterwards — the same `sha256` check the harness already
   performs, so a tampered cache fails loudly.
2. **A separate workflow, `repro.yml`.** It should run on changes to
   `src/models/temporal_fusion_mark3.py`, `scripts/train_mark3_step3_controlled.py`,
   `scripts/evaluate_mark3_step3_final.py`, `emora/`, or `configs/baseline_contract.json`,
   rather than on every push, because it needs a GPU (or a long CPU fallback).
   It must invoke `make repro`, never `scripts/evaluate_mark3_step3_final.py`
   with `--evaluate-test`.
3. **Tolerance selection by runner class.** GPU runners that match the
   reference box (`RTX 4050 Laptop`, `torch 2.14.0+cu130`) use
   `--tolerance-profile same_hardware`. CPU or different-GPU runners use
   `--tolerance-profile shared_hardware_ci` and must record which profile ran;
   the JSON report already carries it. The profile is selected by the workflow,
   never by editing the numbers in the contract.

Once DVC has a real remote, the natural shape is: `dvc pull` the two
artifacts, `python scripts/pin_baseline_manifest.py --check`, then `make repro`,
then `make guard-test`. The pin check and the guard test are independent of the
reproduction result and should run even when `make repro` fails.

## Not verified in this environment

See the Step 2 report: CI execution, Docker build/run, and DVC end-to-end
versioning could not be exercised on this machine (no `docker`, no `act`, no
hosted CI logs, no DVC remote).
