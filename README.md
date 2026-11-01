# EMORA — Multimodal Emotion Intelligence

EMORA Mark 3 combines text, audio, and video signals to model emotion in
causal conversational context. It pairs a five-seed temporal-fusion ensemble
with a FastAPI service, React frontend, validation tracking, and privacy-aware
drift monitoring.

> **Review status:** local engineering workflows are verified. DVC has no
> remote, hosted CI is not confirmed, and Docker runtime validation is
> pending. Reported metrics are validation-only.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=20232A)](https://react.dev/)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)](https://mlflow.org/)
[![Evidently](https://img.shields.io/badge/Evidently-monitoring-6C47FF)](https://www.evidentlyai.com/)

## What EMORA does

Emotion is expressed through language, prosody, and visual behavior. EMORA
keeps those signals separate long enough to encode them, then combines their
768-dimensional representations over a causal window of up to eight
segments. Mark 3 returns multi-label probabilities for:

`happy` · `sad` · `anger` · `surprise` · `disgust` · `fear`

## Mark 3 at a glance

```mermaid
flowchart LR
    T[Text] --> TE[Text encoder]
    A[Audio] --> AE[Audio encoder]
    V[Video] --> VE[Video encoder]
    TE --> W[Causal window]
    AE --> W
    VE --> W
    W --> G[split_at_gap]
    G --> F[TemporalFusionMark3]
    F --> E[Five-seed ensemble]
    E --> P[Six emotion probabilities]
    P --> D[Fixed 0.5 decisions]
```

## Highlights

- **Temporal multimodal inference:** causal context, controlled gap handling,
  and a frozen five-seed ensemble (`42, 123, 456, 789, 2026`).
- **Production-shaped API:** liveness/readiness separation, health metadata,
  request IDs, upload limits, configurable paths, CORS, and structured
  request telemetry.
- **Usable frontend:** React/Vite interface for text, audio, video, and
  Mark 3 result visualization.
- **Validation provenance:** MLflow records fixed-policy metrics, hashes,
  seeds, candidate, and evaluation artifacts.
- **Drift monitoring:** Evidently reports on aggregate modality,
  sequence, gap, and prediction-probability signals without raw media.

## Validation snapshot

Recorded Mark 3 validation results under the fixed `0.5` threshold:

| Metric | Validation |
|---|---:|
| Macro-F1 | **0.4629** |
| Micro-F1 | **0.5220** |
| Subset accuracy | **0.2179** |

These are not test-set results and are not a production generalization
guarantee. See [evaluation](docs/evaluation.md) for provenance and
limitations.

## Quick start

The detailed setup guide is in [docs/setup.md](docs/setup.md).

```powershell
cd C:\SRUJAN\multimodal_ai
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

In a second PowerShell window:

```powershell
cd C:\SRUJAN\multimodal_ai\frontend
npm ci
npm run dev
```

API and request examples: [docs/api.md](docs/api.md).

## Project map

```text
api/                 FastAPI service and serving configuration
src/encoders/       Text, audio, and video encoders
src/inference/      Mark 3 model, manifest, and temporal inference
src/models/         Temporal-fusion architecture
frontend/            React/Vite application
scripts/             Validation and experiment tooling
monitoring/          Evidently schema and report CLI
tests/               API, inference, startup, and monitoring tests
docs/                Architecture, API, setup, evaluation, and MLOps guides
```

## Status and limitations

**Verified locally:** Mark 3 API/inference tests, frontend production build,
MLflow artifact retrieval, Evidently synthetic smoke report, DVC `status` and
`repro --dry`, Python compilation, and workflow YAML parsing.

**Pending:** DVC remote and artifact retrieval from a fresh clone, a reviewed
DVC lockfile/cache state, hosted GitHub Actions evidence, complete runtime
dependency locking, and Docker build/runtime verification.

The locked test split is excluded from normal workflows. No command should
use `--evaluate-test`. Datasets, checkpoints, MLflow state, caches, secrets,
and virtual environments are not committed. See
[docs/mlops/README.md](docs/mlops/README.md) for the full verification record.

## Documentation

- [Architecture](docs/architecture.md) — Mark 3 pipeline and model contract
- [API guide](docs/api.md) — routes, payloads, and response shapes
- [Setup guide](docs/setup.md) — Windows environment and troubleshooting
- [Evaluation](docs/evaluation.md) — validation protocol and metrics
- [MLOps](docs/mlops/README.md) — DVC, MLflow, Evidently, CI, and limitations
- [Raw inference reference](docs/mark3_inference.md)
- [Controlled experiment protocol](docs/mark3_step3_controlled_experiment_protocol.md)

## License

No license file is currently present. Licensing is pending a project-owner
decision.
