# Feature-extractor cache-equivalence plan

**STATUS: BLOCKED. No number exists yet. Nothing in this document has been
executed.** `data/raw/` is empty, so no clip can be decoded and no vector can be
re-extracted. Every threshold below is **proposed**, not measured.

This plan is a **gate**, not advice. The rule it enforces lives with the other
Mark 3 freeze rules in `docs/evaluation.md` ("Hard gates"): *no raw-media,
streaming, or cross-dataset claim may be made before the cache-equivalence
check passes.*

## Why a gate and not a note

Mark 3 consumes 768-d vectors, not media. A different extractor, a different
pooling rule, a different frame rate or a shifted segment boundary still
produces 768-d vectors, still loads into `TemporalFusionMark3`, and still
returns confident probabilities — in the wrong feature space. Neither shape
checks nor the pinned checkpoint hashes can catch that: they verify the *cached*
artifacts, not a fresh extraction. The only detection is to compare a fresh
extraction against the cache for the same segment, within a stated tolerance.
See `docs/mark4/raw_media_feature_space_note.md` for what the cache actually
holds.

## Protocol (proposed — never executed)

**Unit of comparison.** One segment of one validation video. For each sampled
segment we compare, per modality, the freshly extracted 768-d vector against the
cached vector for the same `(video_id, segment number)` read from
`data/processed/mark3_temporal/val_windows.pt`.

**Sample size — proposed:** 50 segments over 10 validation videos (5 segments
per video), covering all three modalities. Selection is deterministic: sort the
171 validation `video_id`s and take every 17th, then in each selected video take
the target segments of its first five windows. Selection is fixed in the script,
not drawn randomly per run, so the sample is comparable across attempts.
50 segments from 10 videos is a *coverage* choice, not a statistical one; it
cannot estimate a failure rate, only detect a systematic extractor mismatch.

**Models — fixed, not chosen here.** Whatever `scripts/extract_mark2_features.py`
records, unchanged and at the same revision:

| Modality | Model | Vector |
| --- | --- | --- |
| text | `microsoft/deberta-v3-base` | 768-d |
| audio | `facebook/wav2vec2-base-960h` (16 kHz) | 768-d |
| video | `google/vit-base-patch16-224-in21k` (8 frames) | 768-d |

The reference side of every comparison is the cache. The cache is never
re-derived to make a check pass.

**Pooling parity.** A segment's tokens/frames collapse to one vector by the
extraction script's own pooling, imported and called — not re-implemented. Any
re-implementation is a second thing that can silently disagree.

**Metrics, per modality per segment.** Report all three; a pass needs all three:

| Metric | What it catches | Why it is not sufficient alone |
| --- | --- | --- |
| cosine similarity | direction drift (wrong model, wrong layer) | blind to uniform scale; ~0.999 on vectors that differ meaningfully in magnitude |
| max absolute difference | magnitude and element-level drift | scale-sensitive; 768-d vectors with different norms are not comparable across modalities |
| relative L2 (`‖a-b‖ / ‖a‖`) | proportional drift | hides small absolute errors on large-norm vectors |

**Tolerance — proposed, to be justified from the first real run.** PASS requires,
for **every** sampled segment and **every** modality: cosine ≥ 0.9999 **and**
max-abs-diff ≤ 1e-4. If the first run shows bit-exact agreement, record the
observed maximum and set the tolerance from *that*, not from this guess. The
tolerance is never widened to convert a FAIL into a PASS; widening it is a
recorded contract edit with a written reason, in the same spirit as
`configs/baseline_contract.json`.

## Raw-media requirements (what "raw media exists" has to mean)

1. **The same dataset version as the cache** — same CMU-MOSEI release that
   produced `val_windows.pt`. A different release has different segment
   boundaries, so equivalence is undefined rather than failed.
2. **Per-video media:** the exact clip, audio decodable to 16 kHz mono, video
   with its audio track intact.
3. **Segment boundaries:** timestamps (or word alignments) for the MOSEI
   segments, so the extractor can be handed the same span the cache used.
4. **Numbering:** the cache's `context_segment_numbers` ordering must be
   reconstructable for the sampled video; without it the comparison has no
   key to join on.
5. **Labels are not required.** Equivalence is a feature-space property.

## Claims this gate unblocks

Held back until the check passes:

| Claim | Blocked because |
| --- | --- |
| "Mark 3 runs end-to-end from raw media" | needs a raw path that reproduces the *same* 768-d extraction, not merely some 768-d vectors |
| Design B streaming (see `streaming_design_b.md` when written) | a streaming path starts from media; without equivalence its vectors are in an unverified space |
| Any cross-dataset statement | out-of-domain media has no cache to compare against, so equivalence cannot even be checked there — the claim stays unavailable regardless |

Not unblocked by this gate: the sealed test split (stays sealed), calibration
claims, and any accuracy claim beyond the recorded validation metrics.

## Failure protocol

If a segment mismatches, do **not** adjust the tolerance. Stop and locate which
stage diverged, in this order: model revision → pooling → preprocessing
(16 kHz / ffmpeg decode / ViT resize-crop-normalise / 8 frames) → segment
boundary → segment numbering. Record the outcome either way; a documented
mismatch is worth more than a green check nobody can reproduce.
