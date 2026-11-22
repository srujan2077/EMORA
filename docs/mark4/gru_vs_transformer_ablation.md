# GRU vs Transformer read head: ablation plan

**STATUS: PLANNED.** No ablation run exists. No GRU variant has been trained,
and no number in this document is a measurement.

The ablation is **unblocked as a validation experiment**: the harness
(`emora/eval/baseline.py`), the DVC stage `mark3_validation_preflight`, and
`data/processed/mark3_temporal/val_windows.pt` all exist, so an architecture
comparison can be run without any raw media. That is a statement about
experiment infrastructure only.

**Gate:** this ablation does **not** transfer to raw-media inference until the
cache-equivalence check passes (`docs/evaluation.md`, Hard gate 3;
`docs/mark4/feature_extractor_equivalence_plan.md`, currently **BLOCKED**). Both
arms of the ablation consume cached 768-d vectors. A win here says nothing about
a path that starts from media.

## Question

`TemporalFusionMark3` ends with a 2-layer, 8-head `TransformerEncoder` over a
window of at most 8 fused per-step features, read out at the final valid
position. At `T ≤ 8` that is a very short sequence. Is the attention stack
actually earning its place, or would a recurrent read head — which is what
`docs/mark4/streaming_design_b.md` needs — match it?

Two reasons to ask:

1. **Streaming.** Design B requires a read head with a constant-size state. If a
   GRU matches the Transformer at `T ≤ 8`, the streaming architecture is not
   paying a measurable price for its read head.
2. **Cost.** Attention at `T = 8` is cheap, so this is not a VRAM argument at
   this window size. The argument is about whether a window-global module is
   worth carrying at all when the sequence is this short and the useful
   structure (`gap_projection`, ordering, recency) is already encoded per step.

## Protocol

| Item | Fixed as |
| --- | --- |
| data | `data/processed/mark3_temporal/val_windows.pt` only — 973 validation windows, `split_at_gap` candidate, `MAX_CONTEXT = 8` |
| split | validation only; the sealed test split is never loaded (`EMORA_ALLOW_TEST_SPLIT` unset) |
| seeds | `42, 123, 456, 789, 2026` — the same five as the frozen ensemble |
| threshold | `0.5` for every emotion, unchanged (`configs/mark3_serving_thresholds.json`) |
| metrics | `macro_f1` (primary), `micro_f1`, `subset_accuracy`; per-emotion F1 recorded |
| front-end | identical: 768→256 projections, LayerNorm, GELU, dropout 0.15, modality gate, fusion projection + norm, position embedding, gap projection |
| training | identical schedule to the controlled run (`scripts/train_mark3_step3_controlled.py`): batch 32, AdamW-eligible lr 3e-4, weight decay 1e-4, grad-clip 1.0, ≤ 40 epochs, patience 7, same loss |
| ensemble | mean of the five seeds' probabilities, then `0.5` — the same rule the Mark 3 numbers use |

**Only the read head varies.** Anything else that differs makes the comparison
uninterpretable, so the front-end, schedule, data ordering and threshold are
pinned by copying the controlled script rather than rewriting the model. The
frozen Mark 3 files themselves — `src/models/temporal_fusion_mark3.py` and the
two `scripts/*mark3_step3*.py` — are **not modified**; the GRU variant is a new
module in a new file.

### Capacity matching

Naive GRU-vs-Transformer comparisons are decided by parameter count, not by
architecture. The GRU arm is therefore matched to the attention arm on
`(layers, hidden)`:

| | Transformer (frozen) | GRU arm (proposed) |
| --- | --- | --- |
| layers | 2 | 2 |
| hidden | 256 | 256 |
| heads | 8 (per layer) | n/a |
| feed-forward | 4× hidden (1024) inside each layer | none, or one 4× per-step MLP per layer (see counts) |
| direction | per-window attention over the past | unidirectional only (streaming-compatible) |

Measured parameter counts (`sum(p.numel())` on the instantiated modules, this
environment, torch 2.14.0):

| Module | Parameters |
| --- | --- |
| `TemporalFusionMark3` — whole model | 2,703,369 |
| … of which `temporal_encoder` (2 layers, 8 heads, d=256) | 1,580,032 |
| 2-layer unidirectional GRU, hidden 256 (no per-step MLP) | 789,504 |
| one 4× per-step MLP (256→1024→256) | 525,568 |
| GRU + 2 such MLPs | 1,840,640 |

The counts are the *measured* ones above, and exact parity is **not reachable**
with these shapes: the bare GRU is 50% of the encoder (789,504 vs 1,580,032) and
GRU + 2 MLPs is 16.5% above it (1,840,640); one MLP alone lands 17% below. The
proposed arm is **GRU + 2 per-step MLPs (1,840,640, +16.5%)**, with the mismatch
reported next to every result rather than described as capacity-matched. A
slightly larger GRU arm is deliberate: it removes "the GRU lost because it was
smaller" as an explanation, so a Transformer win is evidence about the read
head, not about parameter count.

The directional asymmetry is real and cannot be removed: the batch model may
attend to *earlier* positions from the target, and so may a unidirectional GRU;
but attention can also route information non-sequentially across the window
(e.g. step 7 attending to step 1 directly), which a 2-layer GRU reaches only
through its state. That is the hypothesis under test, and it is expected to
favour the Transformer slightly.

## Expected effect size

**Small.** At `T ≤ 8` the receptive field of both arms already covers the whole
window; there is no long-range dependency for attention to exploit that a GRU
cannot carry. With 973 validation windows and six independent binary decisions
per window, the seed-to-seed spread of `macro_f1` is expected to be at least the
same order as any architecture difference. Any decision rule that reads only the
five-seed **mean** will therefore be noise-driven — five seeds that all happen
to land 0.003 higher is exactly what a tie looks like at this sample size.

This is an expectation, not a measurement. The recorded Mark 3 runs give no
seed-variance figure for this metric; if the ablation is run, per-seed values
must be recorded and the observed spread reported as the first seed-variance
estimate for Mark 3-style training.

## Decision rule (pre-registered, before running)

Adopt the GRU read head **only if all three hold**:

1. **Direction is consistent.** `macro_f1(GRU, seed s) > macro_f1(Transformer,
   seed s)` for **all five** seeds. Four of five is a tie, not a win.
2. **The margin is real.** Mean `macro_f1` improvement ≥ **0.005**
   (proposed; chosen as roughly half of one percentage point of macro-F1, which
   is larger than the seed noise the five runs above are expected to show — the
   margin must be re-stated if the observed spread turns out larger).
3. **Nothing important regresses.** No per-emotion F1 drops by more than
   **0.02** (proposed), and `subset_accuracy` does not fall.

Otherwise, **keep the Transformer**. The GRU is not adopted on a mean, not on
`micro_f1`, and not on a single seed that happened to be lucky.

**Why all five seeds and not the mean.** Five seeds estimate a distribution with
four degrees of freedom. A mean difference of 0.004 with a per-seed spread of
0.01 is indistinguishable from zero, while five consistent signs is evidence
that the difference is systematic rather than an artefact of initialisation. The
rule is deliberately hard to satisfy because the *cost* of switching is a full
re-freeze: a new architecture means new weights, new pins, new recorded metrics,
and a new mark — see below.

### Sensitivity arm (conditional, NOT run)

The +16.5% parameter excess above is **reported, not controlled**. A primary-arm
win is therefore confounded by capacity: it is equally consistent with "the GRU
read head is better" and with "the larger arm had more parameters". Nothing in
the primary protocol separates those two explanations.

A parameter-matched arm is therefore **conditional, and has not been run**:

- It runs **only if** the primary arm clears the pre-registered decision rule
  above (all five seeds, margin ≥ 0.005, no per-emotion regression > 0.02).
- Two candidate shapes, both untested: shrink the GRU arm toward the encoder's
  1,580,032 (fewer or smaller per-step MLPs, or a narrower hidden size), or
  enlarge the attention arm to the GRU arm's 1,840,640. Exact parity is not
  guaranteed reachable within these families; whatever mismatch remains is
  reported next to the result, exactly as the +16.5% is reported here.
- It re-runs **both** arms at the matched size — same data, same five seeds, same
  `0.5` thresholds, same decision rule. It is the same hypothesis with the
  confounder removed, not a new one.

**A primary-arm win without the sensitivity arm is not sufficient to adopt the
GRU for the streaming design** (`docs/mark4/streaming_design_b.md`). The decision
rule above is unchanged; this subsection only states what else must be true
before its verdict can be acted on. If the primary arm fails, the sensitivity arm
is not run — a failed arm has nothing to de-confound.

## If the GRU wins

Adopting it produces a **different model**, not a variant of Mark 3. Mark 3's
architecture, weights, seeds, thresholds and evaluation methodology are frozen
(`docs/evaluation.md`, Hard gate 2). The consequences, all mandatory:

- a new checkpoint set, a new pin (`audit-results/baseline_pin/`), a new
  contract entry with its own reference metrics and reason;
- the new models are reported as a new mark, never as "Mark 3";
- the frozen Mark 3 numbers remain the recorded validation result and are not
  retroactively restated;
- streaming work still waits on the cache-equivalence gate.

## What this ablation does not answer

- **Streaming quality.** The ablation trains on fixed windows and evaluates with
  a batch read-out. A GRU arm that wins here is a batch result; the streaming
  path additionally needs stateful training and streaming evaluation
  (`docs/mark4/streaming_design_b.md`).
- **Raw media.** Both arms consume cached vectors. Until the equivalence check
  passes, nothing here transfers to a media-in path.
- **Calibration.** Architecture choice does not make the probabilities
  calibrated; see `docs/mark4/calibration_and_robustness_plan.md`.
- **Generalisation.** 973 validation windows, one dataset, one candidate
  (`split_at_gap`). No cross-dataset statement is available.

## Cost

2 arms × 5 seeds = 10 training runs, plus 2 harness runs. Training runtime for
one run is **not measured in this environment**; the only recorded timings here
are inference-side (5 batch runs, 33.01/18.34/24.18/20.24/27.72 s wall-clock for
verification + load + inference over 973 windows). Do not state a training
budget until one run is timed.

## Sequencing against the equivalence gate, and the next decision point

Two tracks are open: the cache-equivalence check
(`docs/mark4/feature_extractor_equivalence_plan.md`, **BLOCKED** on absent raw
media) and this ablation (unblocked on cached vectors). They are **sequenced,
not parallelised**, and the reasons are ordinary:

- **Compute contention.** The ablation is 10 training runs on one single-GPU
desktop machine. A concurrent decode/extraction job shares that machine and
slows both tracks, while neither track's verdict depends on the other's
completion — so there is nothing to gain from overlapping them.
- **Human attention.** Each track ends in a verdict someone has to adjudicate —
"adopt or keep" here, "pass, or fail and locate the diverging stage" there. Two
pending verdicts compete for the same review, and the second one gets read
against the first one's half-remembered context.

An earlier and weaker justification — that the equivalence verdict would be
*buried under a week of training* — is **withdrawn**: the equivalence check is a
scripted comparison that emits a small table of per-segment, per-modality
metrics, not a long experiment, so it would not be buried by anything. The order
is kept for the two reasons above, not for that one.

**Decision rule for the gate (time-boxed).** If CMU-MOSEI media access — licence
agreement, a completed download, and segment boundaries (timestamps or word
alignments) that let a clip be handed to the extractor — is **not confirmed
within 10 business days** of the decision being taken, default to this ablation
rather than continue waiting on media.

The ablation is the fallback **precisely because it is unblocked on cached
vectors**: it needs no raw media, no extractor parity, and no gate verdict, so it
can produce a real validation result while the media question stays open.
Waiting is only worth it while there is a live prospect of media arriving inside
that window.

What the fallback does **not** do: an ablation result does not discharge Hard
gate 3 (`docs/evaluation.md`), so streaming stays **BLOCKED** either way. The
fallback buys an architecture answer, not permission.
