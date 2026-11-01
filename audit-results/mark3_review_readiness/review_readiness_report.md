# EMORA Mark 3 review-readiness report

## Executive result

The local application starts and the Mark 3 backend is ready. The five intended
`split_at_gap` checkpoints load successfully. The frontend production build and
focused Mark 3/API tests pass.

Two confirmed reliability issues were fixed:

1. `/health` reported `Mark 1` even when Mark 3 was loaded. It now reports
   `active_model`, `version`, and `api_version` accurately.
2. Serving loaded validation-calibrated thresholds even though Phase 2 found
   that fixed 0.5 was the defensible provisional policy. Mark 3 now reads the
   explicit fixed-0.5 policy from the validation report. Frontend descriptions
   were updated to match.

No model architecture, checkpoint, training data, or production modality path
was redesigned. No new model version was created.

## What Mark 3 does

Text, audio, and video are independently encoded into 768-dimensional
features. A causal temporal window of up to eight segments is transformed with
the controlled `split_at_gap` suffix rule and passed to temporal multimodal
fusion. Five deterministic members, trained with seeds 42, 123, 456, 789, and
2026, produce sigmoid probabilities. Their probabilities are averaged
arithmetically. The six emotions are independent multi-label decisions:
happy, sad, anger, surprise, disgust, and fear. Scores are not normalized to
sum to 100%.

## Evidence

The validation-only preflight reproduced the fixed-0.5 baseline:

- Macro-F1: `0.4629447664`
- Micro-F1: `0.5219874358`
- Subset accuracy: `0.2178828366`

The existing Phase 2 grouped assessment remains the policy evidence:
cross-validated thresholds did not improve fixed 0.5, so calibrated thresholds
were not deployed.

The Sad–Anger diagnostic uses validation predictions only. Sad F1 is `0.4627`
and Anger F1 is `0.5244`. Both labels occur together in 65/973 windows
(`6.68%`); Sad-only and Anger-only occur in 171 and 174 windows respectively.
This supports overlapping cues and the multi-label formulation. It does not
justify forcing one emotion to replace the other or changing the model for one
video.

## Tests and smoke checks

- Focused Python tests: **26 passed**.
- Frontend `npm run build`: **passed**.
- Live `/health`: HTTP 200; Mark 3 active and loaded.
- Incomplete Mark 3 request: HTTP 422 with a useful “Video is required” error.
- Full raw-media browser/upload smoke test: not executed because no permitted
  local sample pair was available.

## Integrity and limitations

The locked test split was not accessed. Existing uncommitted changes were
preserved, and an isolated timestamped backup was created before edits.
Checkpoint hashes and environment versions are in `manifest.json`.

The local Mark 1 COVAREP dataset is absent, so Mark 1 dataset endpoints are not
ready; this does not block the independently loaded Mark 3 raw pipeline.
Backend startup emits dependency/lifecycle warnings that do not prevent
readiness.

## Review conclusion

The existing Mark 3 is suitable for a controlled local demonstration with the
run instructions in `run_demo.md`. It is not a guarantee of per-video
correctness, and a final generalization claim still requires a separately
approved locked-test evaluation.
