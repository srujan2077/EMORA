# Run EMORA Mark 3 locally

From `C:\SRUJAN\multimodal_ai`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

In a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the Vite URL printed by the frontend command. The frontend calls
`http://127.0.0.1:8001` by default; override it with `VITE_API_URL` if needed.

Verify readiness before the demo:

```powershell
curl.exe http://127.0.0.1:8001/health
```

Expected fields include `"active_model": "Mark 3"` and
`"mark3_loaded": true`.

Mark 3 uses the five `split_at_gap` checkpoints for seeds
42, 123, 456, 789, and 2026. It averages their sigmoid probabilities and
applies independent fixed 0.5 decisions for the six emotions. Scores are not
normalized to sum to 100%.
