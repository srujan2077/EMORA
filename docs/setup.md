# EMORA Mark 3 Setup

## Requirements

- Windows PowerShell
- Python `3.12`
- Node.js/npm compatible with the committed frontend lockfile
- Local Mark 3 checkpoints and validation report for model readiness

The repository does not yet provide one complete runtime lockfile. The
existing `.venv` is the environment used for the recorded local verification.

## Backend environment

```powershell
cd C:\SRUJAN\multimodal_ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt -r requirements-mlops.txt
```

The requirements files cover CI and MLOps dependencies plus the reviewed
runtime subset. Mark 1/Mark 2 compatibility paths and encoder backends may
require additional packages in a fresh environment.

## Frontend environment

```powershell
cd C:\SRUJAN\multimodal_ai\frontend
npm ci
npm run build
```

## Run locally

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

In another PowerShell window:

```powershell
cd C:\SRUJAN\multimodal_ai\frontend
npm run dev
```

The frontend defaults to `http://127.0.0.1:8001`. Set `VITE_API_URL` to use
another backend URL. The API supports:

- `EMORA_CORS_ORIGINS`
- `EMORA_MARK3_CHECKPOINT_ROOT`
- `EMORA_MARK3_REPORT_PATH`
- `EMORA_MAX_UPLOAD_BYTES`
- `EMORA_MAX_REQUEST_BYTES`

Default Mark 3 paths are:

```text
checkpoints/mark3_step3/multiseed_20261027
reports/mark3_step3_final_20261027_151500.json
```

## Troubleshooting

- `GET /live` checks process liveness and does not require model loading.
- `GET /ready` returns `503` until the Mark 3 ensemble is ready.
- If readiness fails, verify the five `split_at_gap/best.pt` checkpoints and
  the validation report path.
- Missing raw-media dependencies or model backbones can prevent raw inference
  in a fresh environment; do not download large artifacts automatically.
- The Mark 1 dataset is separate from Mark 3 raw-media inference. Dataset
  dependent compatibility routes may return `503` when it is unavailable.

Do not access the locked test split or use `--evaluate-test`.
