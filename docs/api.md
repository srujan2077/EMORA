# EMORA Mark 3 API

The FastAPI application is `api.main:app` and is normally served on port
`8001`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

## Health and readiness

### `GET /live`

Process liveness. This endpoint does not require a loaded model.

```json
{"status": "ok"}
```

### `GET /ready`

Mark 3 model readiness. It returns `503` until the configured ensemble is
loaded, and otherwise returns:

```json
{
  "status": "ready",
  "model": "Mark 3",
  "candidate": "split_at_gap",
  "ensemble_size": 5,
  "threshold_policy": "fixed_0_5"
}
```

### `GET /health`

Returns project and subsystem metadata, including `active_model`,
`mark3_loaded`, `model_loaded`, `dataset_loaded`, and the selected device.

```powershell
curl.exe http://127.0.0.1:8001/live
curl.exe http://127.0.0.1:8001/ready
curl.exe http://127.0.0.1:8001/health
```

## Mark 3 inference

### `POST /predict/mark3/raw`

Content type: `multipart/form-data`.

Fields:

- `text`: optional utterance text;
- `video`: required video upload;
- `audio`: optional audio upload. If omitted, the uploaded video is used as
  the media source for the raw pipeline.

```powershell
curl.exe -X POST http://127.0.0.1:8001/predict/mark3/raw `
  -F "text=I am excited about this result" `
  -F "audio=@C:\path\to\sample.wav" `
  -F "video=@C:\path\to\sample.mp4"
```

Response shape:

```json
{
  "success": true,
  "model": "Mark 3",
  "modalities": {"text": true, "audio": true, "video": true},
  "emotions": {
    "happy": {"probability": 0.72, "threshold": 0.5, "detected": true}
  },
  "dominant_emotion": "happy",
  "predicted_emotions": ["happy"],
  "metadata": {}
}
```

The actual response contains all six emotions and pipeline metadata.
Invalid requests return structured `4xx` responses. Request IDs are returned
in `X-Request-ID`; raw media is not written to request telemetry.

### `POST /predict/mark3/manifest`

Content type: `application/json`.

Canonical request:

```json
{
  "manifest": {
    "video_id": "conversation-001",
    "segments": [
      {
        "segment_number": 0,
        "text": "Hello",
        "media_path": "C:\\data\\segment.mp4"
      }
    ]
  },
  "target_segment_number": 0
}
```

Each segment must provide an audio-capable and video-capable source through
`media_path`, separate paths, or in-memory inputs in Python code. Segment
numbers must be strictly increasing. The target defaults to the final segment.
The endpoint also accepts the legacy unwrapped manifest shape.

## Compatibility routes

The application retains earlier routes:

- `GET /samples`
- `POST /predict` for Mark 1 dataset-backed inference
- `POST /predict/raw` for Mark 2 raw inference

These routes are compatibility surfaces and are not the Mark 3 temporal
contract.
