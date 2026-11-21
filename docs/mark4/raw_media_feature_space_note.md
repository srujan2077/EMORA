# Raw media → Mark 3: the feature-space gap

**DESIGN NOTE — not an implementation.** Nothing in this document was executed
on raw media in this environment: `data/raw/` is empty, so no raw-media
inference path exists to run. What follows is the reasoning a future
implementation has to satisfy before any "end-to-end from raw media" claim can
be made about Mark 3.

**Gate:** the cache-equivalence check that must pass before any of this becomes
an implementation is specified in
`docs/mark4/feature_extractor_equivalence_plan.md` — status **BLOCKED**, no
number exists yet. The rule itself lives in `docs/evaluation.md` ("Hard gates").

## What Mark 3 actually consumes

Mark 3 is a 768-d-per-modality temporal fusion model. Its input is not words,
waveforms or pixels; it is three aligned 768-d vectors per segment:

| Modality | Source model (as recorded in `scripts/extract_mark2_features.py`) | Vector |
| --- | --- | --- |
| text | `microsoft/deberta-v3-base` | 768-d |
| audio | `facebook/wav2vec2-base-960h` (16 kHz) | 768-d |
| video | `google/vit-base-patch16-224-in21k` | 768-d |

The cached artifacts in `data/processed/mark3_temporal/*_windows.pt` hold one
such vector per modality per segment, plus `video_id`, `labels` (6 emotions),
`context_segment_numbers`, `context_segment_ids`, `target_segment_number` and
`context_length`. A window is up to `MAX_CONTEXT` (8) contiguous CMU-MOSEI
segments; the `split_at_gap` candidate keeps only the contiguous suffix ending
at the target segment, and the target segment's emotion labels are the label.
The frozen checkpoints (`checkpoints/mark3_step3/multiseed_20261027`, seeds
42/123/456/789/2026) were trained and evaluated entirely in that space.

## What CMU-MOSEI publishes, and why it is a different space

The standard CMU-MOSEI feature release is not 768-d per modality. It is
word-aligned GloVe 300-d text, COVAREP 74-d acoustic, and FACET/OpenFace 35-d
facial features. The Mark 1 generation of this project consumes exactly that
stack — `scripts/train.py` records `audio_input_dim: 74`,
`vision_input_dim: 35`, `audio_stride: 10`, `vision_stride: 5` — while Mark 3
consumes the 768-d transformer-embedding stack.

So there are three different things in this repository that are all loosely
"CMU-MOSEI features":

1. the **published** aligned CMU-MOSEI feature files (300/74/35-d),
2. the **Mark 1** path that reads those files with strides, and
3. the **Mark 2/3** path that re-extracts 768-d embeddings with DeBERTa /
   wav2vec2 / ViT and caches them.

None are interchangeable. Same dataset, same videos, same labels — different
representations, different dimensionalities, different sampling of time.

## Consequences for a raw-media inference claim

A claim of the form "Mark 3 runs end-to-end from raw media" is only true if the
raw path reproduces the *same* 768-d extraction, not merely some 768-d vectors.
Concretely, that means matching:

- **the three pretrained checkpoints** and their exact revision,
- **pooling**: how a segment's frames/words/tokens collapse to one vector,
- **audio preprocessing**: 16 kHz, ffmpeg decode, and the same chunking,
- **video preprocessing**: 8 frames per segment, the ViT image processor's
  resize/crop/normalisation,
- **segment definition and numbering**: MOSEI's segment boundaries, the
  increasing `context_segment_numbers`, and the rule that the target is the
  final segment. Raw media carries no such numbering; it must be defined and
  justified, not assumed.

The failure mode is silent: a 768-d vector produced by a different extractor,
different pooling, or a different frame rate still has the right shape and
still flows through `TemporalFusionMark3` without error. Shape checks and the
existing pinned-hash checks cannot detect it, because they verify the *cached*
files, not a fresh extraction. A mismatched extractor produces confident
predictions in the wrong feature space; it does not crash.

Therefore any raw-media implementation needs, at minimum:

1. a cache-equivalence check — extract a handful of segments from raw media and
   compare against the corresponding cached vectors within a stated tolerance,
   before trusting any downstream number. The sample, models, pooling parity,
   metrics and tolerance are fixed in
   `docs/mark4/feature_extractor_equivalence_plan.md`; that check has not been
   run;
2. the frozen ensemble and the fixed `0.5` thresholds
   (`configs/mark3_serving_thresholds.json`) used unchanged;
3. an explicit statement that this is *the same distribution, re-extracted*, not
   a new or cross-dataset evaluation. Nothing here has been validated on
   out-of-domain media, and the sealed test split stays sealed.

Until (1) exists and passes, "end-to-end from raw media" should be read as
"the embedding cache can be fed to the API", which is what the repository
actually demonstrates.
