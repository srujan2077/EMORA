# Phase 2 methodology audit

## Verdict

The Phase 1 grouped result is **a genuine out-of-fold threshold assessment**,
not a same-fold threshold fit. Recomputing the reported coarse-grid thresholds
from the cached validation predictions shows that every fold's thresholds
match selection on the other four folds, not selection on the held-out fold.
The report's “stability diagnostic only” wording limits the claim, but does not
make the threshold assessment invalid.
The original Phase 1 producer script is not present in the workspace, so this
conclusion is based on the saved report/cache and an independent reproduction
of its stated sorted-video, coarse-grid procedure rather than source-level
inspection of that historical script.

The new Phase 2 procedure is a validation-only, grouped out-of-fold assessment.
Unique validation video IDs are sorted and assigned round-robin to five folds,
so every window from a video remains in one fold and assignment is independent
of labels. Each fold's thresholds are selected from the other four folds and
evaluated once on the held-out fold.

## Data and alignment

The validation dataset contains 973 windows from
171 videos. Predictions were regenerated with the existing
five-member `split_at_gap` ensemble. The Phase 1 NPZ cache was not reused for
alignment because it contains `video_ids` but no `target_segment_id` values.
The regenerated rows were checked against unique `target_segment_id` values.
The train/validation video-overlap check passed.

## Results

- Fixed 0.5 overall OOF Macro-F1: 0.462945; Micro-F1:
  0.521987; subset accuracy:
  0.217883.
- Held-out threshold policy overall OOF Macro-F1:
  0.451373; Micro-F1:
  0.516794; subset accuracy:
  0.190134.
- Held-out threshold Macro-F1 fold mean/sample SD:
  0.450632/0.061732.
- Fixed 0.5 Macro-F1 fold mean/sample SD:
  0.459533/0.061247.

The full-validation per-emotion thresholds are reported separately but are
not treated as generalization estimates. The threshold grid is 0.05 through
0.95 in increments of 0.01; ties choose the value nearest 0.5, then the lower
value.

## Leakage and claims

The old fold scores support an out-of-fold estimate for threshold policy
conditional on the fixed checkpoints, because thresholds were fit on other
folds and evaluated on the held-out fold. Group membership was preserved by
video ID. The new assessment repeats this design with a finer, explicitly
declared 0.01 grid. Neither procedure retrains models, so this is not nested
model-selection validation; repeated validation use for earlier checkpoint and
candidate selection limits broader generalization claims. Five folds and rare
emotion labels also yield noisy estimates sensitive to fold composition.

The test split was not loaded, inspected, predicted, or used.

## Recommendation

Retain fixed 0.5 as the provisional policy. Do not deploy the audit thresholds.
A separately approved one-time locked-test evaluation is required before making
any final generalization claim.
