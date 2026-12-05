# Design B: streaming (segment-arrival) inference

**STATUS: PROPOSED — not implemented.** No streaming code exists in this
repository. Nothing below was executed, timed, or measured, except where an
existing measurement is explicitly cited and labelled as such.

> Mark 3 has no causal attention mask and no hidden state. Causality is a data
> property (windows contain only segments ≤ target). Design B streaming is
> therefore a genuine architectural addition, not a configuration change.

**Gate:** this design is subject to Hard gate 3 in `docs/evaluation.md` — *no
raw-media, streaming, or cross-dataset claim may be made before the
cache-equivalence check passes.* A streaming path consumes media, so its vectors
sit in an unverified feature space until
`docs/mark4/feature_extractor_equivalence_plan.md` passes. That plan is
**BLOCKED** today (`data/raw/` is empty). Nothing here changes that.

## Why this is architecture, not configuration

`TemporalFusionMark3` is a batch, window-level model. Every piece of its forward
pass is per-timestep except one:

| Component | Shape | Streamable? |
| --- | --- | --- |
| `text/audio/video_projection` (768→256, LayerNorm, GELU, dropout) | per timestep | yes |
| `modality_gate` (→3 softmax weights per step) | per step | yes |
| `fusion_projection` + gated sum → `fusion_norm` | per step | yes |
| `position_embedding` (relative position **within** the window, 0…7) | per step, but indexed by window position | requires a decision |
| `gap_projection` on `log1p(gap)` | per step, from segment numbers | yes |
| `TransformerEncoder` (2 layers, 8 heads, d=256, pre-LN) | **window-global self-attention** | **no** |
| read-out: last valid position + `classifier` | window-global | no |

The attention stack is the only module that mixes information across the whole
window. Its *mask* is a padding mask — there is no causal mask, because the
windows are pre-causalised upstream: `split_at_gap` keeps only the contiguous
suffix ending at the target segment, so no future segment is ever present. The
model is not "causal by construction"; it is causal because the data never
contains the future.

Streaming must therefore produce the same causal property *without* a fixed
window: at time `t` the model may see segments `1..t` and nothing else.
Replacing window-global attention with a recurrent read head is a new parameter
set trained on new objectives. That is why this is Mark 4 work and not a
`--stream` flag on Mark 3.

## Segment-arrival API (proposed)

```python
session = StreamingSession(model=..., config=...)
result = session.push(segment)     # -> StreamPrediction | None
state  = session.state_snapshot()  # -> resumable, inspectable
```

`segment` carries what the cache already stores, plus the live fields a raw path
would supply:

| Field | Type | Purpose |
| --- | --- | --- |
| `video_id` | str | session key; a change forces a reset |
| `segment_number` | int | monotonic; drives gap detection |
| `text`, `audio`, `video` | float[768] | already-extracted vectors; extraction is upstream and out of scope |
| `speaker_id` | str \| None | speaker-change reset rule; optional |
| `t_start`, `t_end` | float | latency accounting and silence detection |
| `is_speech` | bool \| None | optional; the segmenter may already know |

`push` returns `None` while the read head is cold (fewer than `min_context`
segments, proposed 2), and a prediction thereafter. Returning `None` rather than
a low-confidence guess keeps "no answer yet" distinguishable from "unsure".

The session holds: a ring buffer of the last `MAX_CONTEXT` (8) per-step fused
features, the recurrent state, and the segment numbers of the buffered steps
(for gap features). It does **not** hold raw media.

## Unidirectional GRU read head (proposed)

Replace `TransformerEncoder` + last-position read-out with a stacked,
unidirectional GRU over the fused per-step features:

```text
h_t = GRU(fused_t, h_{t-1})        # 2 layers, hidden 256, no bidirectionality
logits_t = classifier(concat(h_t, fused_t))
```

Both choices are justified by what a streaming read head costs, not by an
accuracy claim:

- **VRAM.** Attention materialises a `[B, T, T]` score tensor per layer and per
  head. At `T = 8` that is trivially small (the 973-window batch harness fits
  comfortably on an RTX 4050 Laptop), but a streaming session must be assumed to
  grow: the attention cost is `O(T²)` in activations and cache, the GRU cost is
  `O(T)` state. Changing the read head is what makes an unbounded session
  affordable without re-implementing a sliding KV cache for a 2-layer encoder
  whose entire purpose was an 8-step window.
- **Latency.** One GRU step is `T`-independent: the per-segment cost does not
  grow with session length, so a long session does not slowly fall behind. The
  attention equivalent at a fixed window requires re-running the encoder over
  the last 8 steps for every arrival — bounded, but strictly more work per step
  than one recurrent update.

**Position.** `position_embedding` is indexed by window position `0..7`, where
`MAX_CONTEXT-1` is the most recent step. In streaming there is no window start,
so the proposal is to keep indices but anchor them to *recency from the current
step* (index 7 = now, 6 = previous, …). That is a behaviour change relative to
batch inference and must be trained, not assumed.

This read head has **new parameters**. It is not a re-parameterisation of the
frozen checkpoints and cannot be produced by loading them.

## State-reset rules (proposed)

The recurrent state is a summary of the past inside one utterance. Carrying it
across a boundary is a semantic error, not a robustness question. Reset
(zero the hidden state, clear the ring buffer) when:

| Trigger | Rule (proposed) | Why |
| --- | --- | --- |
| numbering gap | `segment_number[t] - segment_number[t-1] > 1` (or a non-monotonic value) | the batch model encodes the gap explicitly (`log1p(gap-1)`) but treats a gap in *numbering* as still-connected context; a true gap in the stream means several segments never arrived, so the state no longer describes adjacent evidence |
| speaker change | `speaker_id` differs and both are non-null | emotional state is speaker-specific; mixing speakers is untested in the cache, whose windows are single-video |
| silence | no speech for ≥ `silence_reset_s` (proposed 1.0 s) across the boundary, or `is_speech=False` on the arriving segment | an utterance ended; the batch windows were built within utterances |
| video / session change | `video_id` differs | different context entirely |
| idle | no `push` for `idle_reset_s` (proposed 30 s) | avoids resuming a stale state after a pause |

If `speaker_id` is unavailable, speaker-change resets cannot fire; that
limitation must be stated in any deployment description rather than assumed
away.

## Smoothing (proposed)

Per-emotion probability EMA over arrivals, `p̃_t = α·p_t + (1-α)·p̃_{t-1}`,
proposed `α = 0.3`. Rules:

- smoothing is applied to probabilities **before** the fixed `0.5` thresholds,
  so it changes decisions and must be evaluated as a decision rule, not applied
  silently;
- it is disabled for the first `warmup` predictions (proposed 2) and re-armed
  after any state reset;
- any reported streaming metric states whether smoothing (and which `α`) was
  active. A smoother that raises F1 on validation is a *different* decision rule
  from the frozen one and cannot be reported as "Mark 3 at 0.5".

## Uncertainty surfacing (proposed)

Reported alongside each prediction, none of them a calibration claim:

- per-emotion probability and its margin to the `0.5` threshold;
- binary entropy over the six independent decisions (these are multi-label
  heads, so entropy is a convenience summary, not a distributional statement);
- `context_length` and a `cold_start` flag when `context_length < 8` — short
  context is a known weakness of the window model and should be visible to a
  consumer;
- `reset_reason` for the arrival, so a downstream consumer can tell a
  post-boundary prediction from a mid-utterance one.

No temperature, no calibration guarantee, no confidence interval is offered.
Nothing here is calibrated; see `docs/mark4/calibration_and_robustness_plan.md`.

## Latency budget (proposed, and mostly unmeasured)

No per-segment latency has been measured. The only related measurement in this
repository is the **batch** harness: five runs over 973 validation windows
reported 5.84–9.64 s harness-internal runtime (excluding interpreter and
`torch` import) on the reference machine, i.e. **~6–10 ms per window amortised
including checkpoint verification and data loading**. That is a derived upper
bound from a batch path, not a streaming measurement: it says nothing about
arrival-to-prediction latency, jitter, or the cost of capture and re-extraction.

Proposed budget, per arriving segment, to be verified before any latency figure
is quoted:

| Stage | Proposed budget | Measured? |
| --- | --- | --- |
| feature extraction for the segment | not budgeted here (upstream; this is the dominant real cost and is out of scope) | no |
| projection + gate + fusion (3 × 768→256) | ≤ 1 ms | no |
| one GRU step (2 × 256) over the last 8 fused steps | ≤ 1 ms | no |
| classifier + smoothing | ≤ 1 ms | no |
| total model-side, arrival → prediction | ≤ 5 ms | no |

These are targets, not results. The honest statement today is: **streaming
latency has not been measured**, and the batch figure above must not be quoted
as a streaming latency.

## Critical caveat: a batch-trained checkpoint does not stream

This is the part that decides whether any of the above is worth building.

Mark 3 was trained on fixed 8-step windows with a padding mask and a
last-valid-position read-out. Feeding the same weights into a recurrent
session produces a different computation: the read head has no trained
parameters, the state is uninformed, and each arrival is evaluated against a
context the weights never saw. Expect it to **underperform batch inference**;
that expectation must be stated, not discovered later and explained away.

Consequently:

1. **Training must match inference.** Either
   - *truncated BPTT with stateful batching*: iterate over each video's segments
     in order, carry the hidden state between windows, detach it at the window
     boundary, and back-propagate through the truncated window. The batch window
     layout is reused as the truncation unit, which keeps `MAX_CONTEXT = 8` and
     the existing dataset semantics; or
   - an **explicit stateful fine-tune** of the read head (minimum) or of the
     whole stack (preferred), with resets applied at the same boundaries the
     serving path applies — the training-time reset policy and the serving-time
     reset policy must be the same function, or the model learns a state
     distribution it will not see.
2. **Evaluation must be streaming.** Metrics are computed over arrival-order
   predictions with the same smoothing and reset policy as serving, and are
   reported separately from the batch validation numbers. A streaming number is
   never presented as the Mark 3 result, and the batch number is never presented
   as streaming.
3. **No quality promise is made here.** No accuracy, latency, throughput or
   "real-time" claim follows from this document. The frozen Mark 3 validation
   metrics (`macro-F1 0.4629447664`, `micro-F1 0.5219874358`, subset accuracy
   `0.2178828366` on 973 windows) are batch, window-level numbers and say
   nothing about streamed behaviour.

## What has to be true before this ships

1. Cache-equivalence check passes (Hard gate 3) — otherwise the vectors being
   streamed are unverified.
2. The recurrent read head is trained with the reset policy it will serve with.
3. Streaming metrics are recorded separately, with smoothing and reset policy
   named, on a validation-carved split that never touches the sealed test set.
4. Latency is actually measured per stage, on named hardware, and quoted as a
   distribution.
5. The new model is reported as a new mark with its own pin — not as Mark 3,
   whose architecture, weights, seeds and thresholds remain frozen.
