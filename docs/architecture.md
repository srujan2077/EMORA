# EMORA Mark 3 Architecture

## Pipeline

```mermaid
flowchart LR
    T[Text utterance] --> TE[DeBERTa text encoder]
    A[Audio waveform/file] --> AE[Wav2Vec2 audio encoder]
    V[Video frames/file] --> VE[ViT video encoder]
    TE --> W[Causal window <= 8 segments]
    AE --> W
    VE --> W
    W --> G[split_at_gap suffix transform]
    G --> M[TemporalFusionMark3]
    M --> E[Five checkpoint ensemble]
    E --> P[Mean sigmoid probabilities]
    P --> D[Fixed 0.5 multi-label decisions]
```

## Encoders

The raw-media wrappers are in `src/encoders/`:

- `TextEncoder` uses `microsoft/deberta-v3-base`, truncates to 256 tokens,
  and attention-mask-aware mean-pools to 768 dimensions.
- `AudioEncoder` uses `facebook/wav2vec2-base-960h`, expects 16 kHz mono
  audio, and mean-pools hidden states to 768 dimensions.
- `VideoEncoder` uses `google/vit-base-patch16-224-in21k`, samples up to
  eight evenly spaced RGB frames, extracts CLS embeddings, and mean-pools to
  768 dimensions.

The wrappers reproduce the documented feature extraction conventions from
the project’s historical extraction code. Exact parity against unavailable
original recordings is not claimed.

## Temporal processing

`SegmentManifest` validates a non-empty session with strictly increasing
segment numbers and usable audio/video sources. `build_causal_window` keeps
only the history ending at the target, capped at eight segments.

`prepare_raw_window` extracts one embedding per modality and segment, then
calls the existing `prepare_window` implementation. The `split_at_gap`
policy retains the contiguous suffix ending at the target when numbering
gaps occur; it does not fabricate or renumber segments.

## Fusion and ensemble contract

`TemporalFusionMark3` is configured with:

| Parameter | Value |
|---|---:|
| Input dimension | 768 |
| Hidden dimension | 256 |
| Attention heads | 8 |
| Transformer layers | 2 |
| Dropout | 0.15 |
| Maximum sequence length | 8 |
| Output emotions | 6 |

The production candidate is `split_at_gap` with five seeds:
`42, 123, 456, 789, 2026`. Each checkpoint is validated for candidate,
seed, configuration, and deterministic-training metadata before loading.
Member probabilities are arithmetically averaged.

The inference loader requires every emotion threshold to equal `0.5`. The
policy is fixed and is not tuned by the API.

## Serving flow

FastAPI routes call `Mark3RawInference`, which selects the causal window,
extracts raw features, invokes the frozen ensemble, and serializes
probabilities, threshold decisions, dominant emotion, predicted emotions,
and metadata. Synchronous model work is moved to worker threads and raw
inference is bounded by an async concurrency guard.

See [API reference](api.md) for request contracts and
[raw inference notes](mark3_inference.md) for encoder-level details.
