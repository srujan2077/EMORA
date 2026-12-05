# Calibration and robustness plan

**STATUS: PLANNED.** Nothing in this document has been run. There is no ECE, no
Brier score, no temperature, no risk-coverage curve and no missing-modality
number for Mark 3 anywhere in this repository. Where a threshold or margin
appears below it is **proposed**, and is to be replaced by an observed value from
the first real run rather than treated as a target to hit.

**Gates that apply throughout:**

- The sealed test split is never used. Every protocol below is validation-only,
  and everything that fits parameters (temperature, thresholds) fits on a
  validation-carved split, never on the split it reports.
- No raw-media or streaming claim follows from any step here
  (`docs/evaluation.md`, Hard gate 3;
  `docs/mark4/feature_extractor_equivalence_plan.md` is **BLOCKED**).
- Mark 3's architecture, weights, seeds and `0.5` thresholds stay frozen
  (Hard gate 2). Any post-hoc adjustment is reported as a *different decision
  rule*, never folded into the Mark 3 result.

## The vocabulary problem

Six independent sigmoid heads at a fixed `0.5` threshold produce a multi-label
decision, not a probability distribution over classes. Therefore:

- **ECE** is computed per emotion (binary ECE over that emotion's windows), plus
  a macro average over the six. There is no single "the model's ECE".
- **Brier** is the mean squared error between each sigmoid output and its binary
  label, reported per emotion and macro-averaged.
- Nothing is called "calibrated". A low ECE on 973 validation windows is a
  *measurement on 973 validation windows*; it is not a calibration guarantee,
  and no temperature or reliability statement transfers to streamed, missing-
  modality, or raw-media inputs.

## (i) Baseline ECE and Brier

**Metric.** Per-emotion and macro ECE (15 equal-width bins, proposed), per-
emotion and macro Brier, plus the reliability diagram data (bin count, mean
confidence, empirical frequency) so the curve can be inspected rather than
summarised.

**Primacy.** **Brier is the primary calibration number** in this plan. It is a
proper scoring rule, computed per window, and its value does not depend on a
binning choice. **ECE (15 bins) is a reported sanity check, and its value is
bin-sensitive** — 15 equal-width bins over 973 windows leaves some bins sparsely
populated, so ECE can move materially with the bin count and bin edges while the
model's probabilities are unchanged. ECE is kept because a reliability diagram
needs a binned summary and because it is the conventional number readers expect;
it is not kept as the figure a decision turns on. Where the two disagree, Brier
governs and ECE is reported next to its bin definition.

**Protocol.** Five-seed ensemble probabilities on all 973 validation windows at
`0.5`, exactly as `emora/eval/baseline.py` computes them. No fitting, no
reweighting. Report per emotion, because a 6-way macro average can hide one
badly over-confident emotion — and the recorded per-emotion F1s already differ
substantially.

**Proceed/stop.** Record the numbers either way; this step has no stop rule. It
gates step (ii): proceed to temperature scaling if macro ECE ≥ **0.05**
(proposed) *or* at least two emotions show a systematic over- or under-
confidence pattern in the reliability diagram. If neither holds, record the
result and go to (iii) — a well-calibrated head does not need a temperature.

Any ECE computed with fewer than ~100 positive windows for an emotion is
reported with its bin counts and treated as indicative only; sparse bins make
ECE unstable and are a common source of flattering numbers.

## (ii) Temperature scaling and per-class thresholds

**Metric.** Post-fit ECE and Brier on the held-out carved split; `macro_f1`,
`micro_f1`, `subset_accuracy` at the tuned thresholds; and the *delta* against
(i) on the same windows.

**Protocol.** Carve validation **by video**, not by window: windows from one
video share segments, so a window-level split leaks. Proposed 50/50 by video
(≈85 videos per half) with a fixed, seeded assignment recorded in the script.
Fit one temperature `T` (single scalar, minimizing NLL over the six sigmoids) on
half A; fit per-emotion thresholds on half A; then evaluate on half B. Report
both halves so the reader can see how much of the gain is fit-set overfitting.

Threshold fitting must use a stated objective (proposed: maximize per-emotion
F1 independently, then report the resulting macro-F1) and the fitted values must
be published next to the frozen `0.5` values. The frozen thresholds in
`configs/mark3_serving_thresholds.json` are **not edited**: tuned thresholds are
a separate, reported configuration.

### The carve is a committed artifact, not a runtime seed

"50/50 by video with a fixed, seeded assignment" is only meaningful if the
assignment is *the same* on every run that reports against it. A seed consulted
at runtime is not enough: the same seed over a different window list, a different
file version, or a different shuffle implementation produces a different carve
while looking identical in the log. So:

- The carve is **one committed file**, `configs/calibration_split.json`,
  validated against `configs/calibration_split.schema.json`
  (`{ "seed": <int>, "source": "data/processed/mark3_temporal/val_windows.pt",
  "fit": [<video_id>, …], "eval": [<video_id>, …] }`).
- It is generated **once** from a fixed seed over the video IDs in
  `val_windows.pt`, committed, and read by every calibration run. Nothing
  re-draws it at runtime.
- **Changing it is a new commit with a stated reason.** Re-drawing the carve
  because a fit looked bad is a protocol change, and the numbers either side are
  not comparable.
- `fit` and `eval` are disjoint video-ID sets; a window belongs to the half its
  video belongs to, which is the whole point of carving by video rather than by
  window.

**Status: PENDING DATA — the file does not exist.** `val_windows.pt` is
DVC-tracked and absent from this checkout, so its 171 video IDs are not available
here and no split can be drawn. Nothing is generated and no video ID is invented:
a fabricated carve is worse than a missing one, because it is indistinguishable
from a real one once committed. The schema exists now so the artifact lands in a
reviewed shape; the fitting steps above stay blocked until it does.

**Proceed/stop.** Keep the temperature if ECE falls on the held-out half (B) with
no more than **0.01** macro-F1 loss (proposed). Stop and keep `0.5` if the gain
exists only on the fit half (A) — that is overfitting, and at 973 windows it is
the most likely outcome. Note explicitly: **temperature scaling cannot change a
`0.5` decision** (it is monotone), so it improves reported probabilities only;
thresholds are what move decisions.

## (iii) Selective prediction / risk–coverage

**Metric.** Risk–coverage curve: for coverage `1.0, 0.9, 0.8, 0.7, 0.5`, the
macro-F1 (and error rate) of the retained windows; plus AURC (area under the
risk–coverage curve, lower is better) and the selective metric at each coverage.

**Protocol.** Score each window by a confidence statistic — proposed: the
minimum over emotions of `|p - 0.5|` (margin to threshold), with mean binary
entropy as a secondary ordering — and abstain on the lowest-confidence windows.
Abstention is per window, and the fraction abstained is reported, because a
selective metric quoted without its coverage is meaningless. Validation windows
only; no new split is needed, but the ordering statistic must be fixed before
looking at the curve.

**Proceed/stop.** The abstention signal is useful only if risk falls monotonically
as coverage drops **and** the metric at 70% coverage exceeds full-coverage by at
least **0.03** (proposed). Stop and report "no usable confidence signal" if the
curve is flat — that is a real result about this head and should be recorded, not
tuned away with a different confidence statistic after seeing the curve.

## (iv) Missing-modality degradation

**Metric.** `macro_f1` (and per-emotion F1) under each availability condition,
as a delta against all-modalities-present; plus the spread of that delta across
modalities.

**Protocol.** Conditions: each modality dropped individually (text-only,
audio-only, video-only → equivalently: two of three absent), each *pair*
present (missing one), and graded availability at 100/75/50/25% of segments
present within a window. Availability is applied at inference on cached vectors.

**A material caveat that must travel with every number in this section:** Mark 3
was trained with all three modalities present. Zeroing a 768-d vector (or
dropping segments) is an out-of-distribution input, not a missing-data
mechanism the model was trained to handle. These numbers measure *sensitivity to
a synthetic corruption*, not performance under real missing data. Any inference
beyond that is unsupported.

**Proceed/stop.** Reliability gating — a learned per-modality reliability
estimate that reweights the gate — is justified **only if** both hold: dropping
one modality costs ≥ **0.05** macro-F1 (proposed), *and* the cost differs across
modalities by ≥ **0.03** (proposed). Large-but-uniform degradation does not need
gating; it needs all modalities. Small degradation does not need a new module at
all. If the condition is not met, stop here and record "reliability gating not
justified by measured modality dependence" — an architecture decision made from
evidence rather than enthusiasm.

## (v) ASR noise

**Metric.** `macro_f1` and per-emotion F1 on re-transcribed validation audio
versus the cached transcript path; plus WER of the re-transcription against the
reference text, so the noise level is quantified rather than assumed.

**Protocol.** Re-transcribe a validation slice with an open ASR model (proposed:
Whisper `small`, or `base` if runtime is a constraint) at a recorded
configuration, re-extract text embeddings with the same DeBERTa revision and
pooling as the cache, and re-run the frozen ensemble at `0.5`. Report results as
a separate condition; do not mix them into the Mark 3 validation numbers.

**This step is BLOCKED, and for a different reason than (i)–(iv).** It needs raw
audio. `data/raw/` is empty, and re-extracting text from ASR output is precisely
a fresh extraction — so it falls under Hard gate 3 and inherits the same
cache-equivalence requirement. Until raw audio exists *and* the equivalence check
passes, this step has no protocol that can be executed here. It is listed in
sequence because the ordering is what makes it meaningful: ASR noise on top of an
unverified feature space would produce numbers nobody can attribute.

**Proceed/stop.** Once unblocked: proceed only if WER is reported and the
condition is reproducible from a fixed seed and model revision. Stop if the
re-transcription pipeline's own text-embedding path has not been shown equivalent
to the cache — otherwise the measured delta conflates ASR noise with extractor
drift.

## Ordering and why it is this order

| Step | Depends on | Blocks |
| --- | --- | --- |
| (i) ECE/Brier | nothing (validation cached vectors) | (ii) |
| (ii) temperature + thresholds | (i) baseline numbers | a reported probability claim |
| (iii) risk–coverage | (i) — reuses the confidence ordering | an abstention/selective claim |
| (iv) missing modality | nothing beyond cached vectors | reliability gating |
| (v) ASR noise | raw audio **and** the equivalence gate | any noisy-transcript claim |

Cheap, non-destructive measurements first. Every step that fits parameters fits
on a carved half and reports the other half. Every step that could justify new
architecture (iv) must clear a stated numeric bar before the architecture is
proposed. Nothing here touches the sealed test split, and nothing here produces
a "calibrated" or "robust to real-world noise" claim: they produce specific
measurements under stated synthetic conditions, on 973 validation windows.
