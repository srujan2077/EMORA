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

## Implementation status

The two primary arms are now executable and produce the pre-registered JSON
(`scripts/train_mark3_ablation.py`): `transformer_2x8_d256` reuses the frozen
`TemporalFusionMark3` unchanged, and `gru_2x256_mlp2` is a new module
(`src/models/temporal_fusion_mark3_gru.py`) that swaps only the read head.
The sensitivity arm (`sensitivity_param_matched`) remains refused by design,
and `--sensitivity-strategy` is still refused: the shrink-vs-expand choice is
an open decision and is not made here.

The comparison harness (`scripts/ablate_compare.py`) writes `comparison.json`
only when all ten primary files are present, and records the verdict
`inconclusive` (reason `sensitivity arm not run`) when the sensitivity arm has
not run. A primary-arm win without the sensitivity arm is therefore never
upgraded to `adopt_gru`.

Pre-flight requirement: run `scripts/ablation_preflight.py` before the first
training run. Comparison requirement: `scripts/ablate_compare.py` refuses to
write `comparison.json` unless all ten files are present.

No arm has been run on real data. The table above stays empty and is a format,
not a result; no metric, margin, per-emotion F1, timing or parameter count
beyond those already recorded has been produced.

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

**Open decision, deliberately not made.** Which direction the matched arm takes —
shrink the GRU toward 1,580,032, or enlarge the attention arm to 1,840,640 — is
**undecided**, and it stays undecided until the primary arm has a verdict. It is
not chosen by this document, by the harness defaults, or by a code comment
anywhere: the scaffold (`scripts/train_mark3_ablation.py`) names the arm
`sensitivity_param_matched`, exposes both candidate strategies as placeholders,
and refuses to run either. Choosing the direction now would mean choosing while
the capacity confounder is still unmeasured, which is the situation the arm
exists to correct.

**A primary-arm win without the sensitivity arm is not sufficient to adopt the
GRU for the streaming design** (`docs/mark4/streaming_design_b.md`). The decision
rule above is unchanged; this subsection only states what else must be true
before its verdict can be acted on. If the primary arm fails, the sensitivity arm
is not run — a failed arm has nothing to de-confound.

### Sensitivity arm: seeds, report format and schema (pre-registered)

The seed set, the reported shape and the output schema are fixed **here, before
any ablation number exists**, so that none of them can be chosen after seeing a
result.

**Seeds: already fixed, not open.** The five are `42, 123, 456, 789, 2026` — the
frozen ensemble's seeds, recorded in `configs/baseline_contract.json`
(`reference.ensemble_seeds`) and carried as `SEEDS` by
`scripts/evaluate_mark3_step3_final.py`, `scripts/pin_baseline_manifest.py`,
`src/inference/mark3.py` and `scripts/train_mark3_ablation.py`. The ablation
reuses them rather than introducing a set of its own; the sensitivity arm re-runs
**both** arms on the same five, so the comparison is seed-for-seed and a per-seed
sign flip cannot be averaged away.

**Report format.** Three rows, one per arm, always reported together. The
sensitivity row is reported *alongside* the primary arms — never instead of them,
and never as the only row when the primary comparison is the headline:

| Arm | params | per-seed `macro_f1` (42 / 123 / 456 / 789 / 2026) | mean margin vs frozen 0.5 | worst per-emotion F1 |
| --- | --- | --- | --- | --- |
| `transformer_2x8_d256` | | | | |
| `gru_2x256_mlp2` | | | | |
| `sensitivity_param_matched` | | | | |

(The table is empty because no arm has been run. It is a format, not a
result — filling it is the ablation's job, and a filled cell must cite the
per-seed JSON below.)

Column definitions, fixed now:

- **params** — `sum(p.numel())` of the arm's read head, measured on the
  instantiated module exactly as in the capacity table above. Not a target and
  not an estimate: if the sensitivity arm cannot reach parity, the row's `params`
  shows the mismatch that remains.
- **per-seed `macro_f1`** — one value per seed, all five listed. A mean never
  replaces the list; the decision rule's first clause is about signs, which a
  mean destroys.
- **mean margin vs frozen 0.5** — the mean over the five seeds of
  `macro_f1(arm, seed) − 0.4629447664`, where the reference is the *recorded*
  validation `macro_f1` of the frozen five-seed ensemble at fixed `0.5`
  thresholds (`configs/baseline_contract.json`, MLflow run
  `a4e76034035844d2b0d0cb89458b94b2`). The reference is a fixed recorded number,
  not a re-run, so the margin is comparable across arms but is not itself a new
  measurement of the frozen model.
- **worst per-emotion F1** — the minimum, over the six emotions (`happy`, `sad`,
  `anger`, `surprise`, `disgust`, `fear`; `configs/mark3_serving_thresholds.json`),
  of the five-seed mean per-emotion F1. It is a summary for the reader only: the
  decision rule's "no per-emotion drop > 0.02" clause is checked on per-seed
  values, not on this minimum.

**Output artifacts and the schema the comparison consumes.** When the arms are
enabled, `scripts/train_mark3_ablation.py` writes one file per (arm, seed) at

```text
reports/mark4/ablation/<arm>/seed_<seed>.json
```

and writes `reports/mark4/ablation/comparison.json` only after all five seeds of
every reported arm exist. `reports/mark4/` is not in `.gitignore` (unlike
`reports/repro/`), so the per-seed files are **committed** as the record and are
not DVC-tracked: they are small JSON, and the point is that they are readable in
the diff next to the commit that produced them.

Per-seed file keys — `<...>` marks a type, never a value:

```json
{
  "arm": "<arm identifier>",
  "seed": "<int>",
  "params": "<int>",
  "candidate": "<split_at_gap | metadata_aware>",
  "data": {"path": "data/processed/mark3_temporal/val_windows.pt", "windows": "<int>"},
  "threshold": 0.5,
  "epochs_run": "<int>",
  "macro_f1": "<float>",
  "micro_f1": "<float>",
  "subset_accuracy": "<float>",
  "per_emotion_f1": {"happy": "<float>", "sad": "<float>", "anger": "<float>", "surprise": "<float>", "disgust": "<float>", "fear": "<float>"},
  "git_commit": "<sha of the tree that ran>",
  "timestamp_utc": "<ISO-8601 UTC>"
}
```

The comparison consumes exactly five keys from each file — `params`,
`macro_f1`, `per_emotion_f1`, `subset_accuracy` and `seed` — and nothing else.
The remaining keys exist for attribution (which tree ran, on which candidate, for
how many epochs), so a surprising number can be traced without re-running
anything. `threshold` is fixed at `0.5` and is written down so a file cannot be
read under a different decision rule than it was produced under.

**Epistemic state, written before data arrives.** If the primary arm wins and the
sensitivity arm has not run, the result **neither adopts nor rejects the GRU**:
it leaves the question open, because architecture and capacity are still
confounded, and the streaming design's read-head choice stays **blocked on the
sensitivity result**. "Won, but un-deconfounded" is not a verdict to act on, and
it is not a reason to skip the arm — it is the exact situation the arm exists
for.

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
completion — so there is nothing to gain from overlapping them. This argument is
about work that consumes the machine; it does not reach the licence request (see
"The two senses of parallel" below).
- **Human attention.** Each track ends in a verdict someone has to adjudicate —
"adopt or keep" here, "pass, or fail and locate the diverging stage" there. Two
pending verdicts compete for the same review, and the second one gets read
against the first one's half-remembered context.

An earlier and weaker justification — that the equivalence verdict would be
*buried under a week of training* — is **withdrawn**: the equivalence check is a
scripted comparison that emits a small table of per-segment, per-modality
metrics, not a long experiment, so it would not be buried by anything. The order
is kept for the two reasons above, not for that one.

**Decision rule for the gate (time-boxed, now dated).** The decision was taken on
**2026-11-23 (Monday)**. If CMU-MOSEI media access — licence agreement, a
completed download, and segment boundaries (timestamps or word alignments) that
let a clip be handed to the extractor — is **not confirmed within 10 business
days** of that date, the media track stops being the constraint and this ablation
is the only track that can still move.

Counting rule, written out so a future reader can recompute the date instead of
trusting it: count **from and including** the decision date; count only
Monday–Friday; **no holidays are observed** (see below); the trigger is the
**10th** such day. The deadline is inclusive — media confirmed on the trigger
day itself is still inside the window.

| # | Date | Day |
| --- | --- | --- |
| 1 | 2026-11-23 | Monday |
| 2 | 2026-11-24 | Tuesday |
| 3 | 2026-11-25 | Wednesday |
| 4 | 2026-11-26 | Thursday |
| 5 | 2026-11-27 | Friday |
| 6 | 2026-11-30 | Monday |
| 7 | 2026-12-01 | Tuesday |
| 8 | 2026-12-02 | Wednesday |
| 9 | 2026-12-03 | Thursday |
| 10 | **2026-12-04** | **Friday** |

**Trigger date: 2026-12-04 (Friday).** The two earlier candidates were wrong, and
the calendar says why rather than the arithmetic being asserted: the date this
document was first written, **2026-11-22, was a Sunday**, and the previously
suggested **2026-12-06 was also a Sunday**. A deadline that lands on a weekend is
not a working deadline — nobody confirms a licence on a Sunday, and a "10
business days" rule that returns a Sunday has silently counted something other
than business days. The window therefore starts on the next business day, Monday
2026-11-23, and the count is inclusive from there: ten business days ending
Friday 2026-12-04.

**Holiday convention: none observed — weekends only.** The count above excludes
Saturdays and Sundays and nothing else. No holiday calendar is imported or
assumed, because which holidays apply depends on a jurisdiction this document
does not have. Stating the convention is not pedantry here: **2026-11-26 is US
Thanksgiving**, so under a US-federal holiday calendar the 10th business day
would instead be **2026-12-07 (Monday)**. That variant is recorded so the
convention is visible and a reader in another jurisdiction can adjust it
deliberately; it is **not** the rule in force, and the rule in force is
2026-12-04.

**The two senses of "parallel", separated.** The sequencing argument above has
been read as a blanket prohibition. It never was one:

- **Not parallel: the equivalence check alongside this ablation.** Overlapping
them muddies attribution — with both in flight, a failing equivalence check
arrives with no clean point at which the ablation's own result was produced, and
neither verdict can be read without the other's context. The objection is to
sharing the machine and the adjudication, not to any concurrency whatsoever.
- **Parallel, and always was: the CMU-MOSEI licence request and download.** That
is vendor-wait time — an email, a queue, someone else's approval, a multi-GB
transfer — and leaving it outstanding consumes no compute and blocks nothing
here. It should have been started the day the gate was declared BLOCKED.
**"Don't parallelize" never applied to the licence request.**

**This clock is a checkpoint, not a wait.** Starting the licence request does not
mean idling until 2026-12-04. The ablation is the **default track and starts
now**, because it is unblocked on cached vectors and its architecture answer is
what the streaming read head is waiting on. The trigger date does not decide the
fallback; it **confirms** it. If media lands inside the window, both tracks are
available and the sequencing rules above say which gets adjudicated first; if it
does not, the default was already running and the only thing spent was lead time
that would have been spent regardless.

What the fallback does **not** do: an ablation result does not discharge Hard
gate 3 (`docs/evaluation.md`), so streaming stays **BLOCKED** either way. The
fallback buys an architecture answer, not permission.
