# Reproducibility: frozen Mark 3 validation baseline

This document describes the *validation-only* reproduction path added in the
Mark 4 groundwork step. It does not describe the protected test split, and
nothing here authorises reading it.

## Command

```bash
make repro          # == python -m emora.eval.baseline (from repo root)
make guard-test     # == python -m emora.protection --self-test
```

`python -m emora.eval.baseline` is the canonical entry point. The Makefile
`cd`s to the repository root before invoking it, so the working directory is
the same in a shell, in a sub-shell, and in CI.

Where `make` is unavailable, `python scripts/run_make_targets.py repro` executes
the **same recipe lines** read out of the Makefile (see the `make` note under
"Not verified in this environment").

Useful flags:

| Flag | Purpose |
| --- | --- |
| `--tolerance-profile same_hardware` | default; `1e-4` (see contract) |
| `--tolerance-profile shared_hardware_ci` | `1e-3`; **untested path** — never executed (see below) |
| `--tolerance X --tolerance-reason "..."` | manual bound; the reason is required and recorded |
| `--device auto\|cpu\|cuda` | inference device |
| `--no-mlflow` | skip tracking; JSON report is still written |
| `--output PATH` | explicit report path |

**The `shared_hardware_ci` profile is an untested path.** It has never been run:
every recorded run happened on the single reference machine (RTX 4050 Laptop,
torch 2.14.0+cu130) using `same_hardware`. The `1e-3` value is a *proposed*
bound with a written reason in `configs/baseline_contract.json`, not a
*validated* one. A future reader must not treat a green `shared_hardware_ci`
run as evidence until such a run has actually been performed and recorded.

## Seeds

`configs/seeds.json` is the single source of truth for the seed set:
`42, 123, 456, 789, 2026`, status `fixed`. They are the frozen ensemble's seeds,
first recorded in `configs/baseline_contract.json#/reference/ensemble_seeds` and
mirrored as a `SEEDS` constant in `src/inference/mark3.py`,
`scripts/evaluate_mark3_step3_final.py`, `scripts/pin_baseline_manifest.py`,
`scripts/aggregate_mark3_step3_multiseed.py` and
`scripts/train_mark3_ablation.py`.

Every training, ablation and calibration document points at that file rather
than restating the integers, so a future change has one place to review. Nothing
reads the JSON at runtime — the mirrored constants are what execute — so editing
one without the other is a contradiction and must fail review. Changing the list
re-freezes Mark 3 and is a new mark, never an edit to the frozen one.

## What the harness does

1. Loads `configs/baseline_contract.json`: reference metrics, the tolerance in
   force, and the written reason for it.
2. Verifies the five checkpoint files against the SHA-256 values in
   `audit-results/baseline_pin/mark3_baseline_pin.json`.
3. Verifies the validation split: window count (973), video count (171), and
   the video-ID-set SHA-256 against the pinned value.
4. Loads **only** `data/processed/mark3_temporal/val_windows.pt` and the five
   checkpoints. Builds the ensemble with the locked evaluator's own functions
   (`CandidateDataset`, `ensemble_predictions`, `metric_report`) at fixed `0.5`
   thresholds, so preprocessing, ensembling, and metric definitions cannot
   drift from the frozen protocol.
5. Compares `macro_f1`, `micro_f1`, `subset_accuracy` to the reference within
   the tolerance, writes `reports/repro/mark3_baseline_repro_<UTC>.json`, and
   logs parameters, metrics, and the report to MLflow (experiment
   `EMORA-Mark3-Validation`) **unless `--no-mlflow` is passed**.
6. Measures wall-clock runtime for verification + load + inference, and peak
   `torch.cuda.max_memory_allocated`.

The reference metrics are the *recorded* validation metrics of MLflow run
`a4e76034035844d2b0d0cb89458b94b2` (git commit `90c03eb`). Reproducing at
`HEAD` therefore also answers "did the pinned commit's numbers survive?".

### `--no-mlflow` is exercised in both directions

Both paths were run explicitly; metrics are identical, only the tracking side
effect differs:

| Run | Flag | Exit | MLflow runs in `EMORA-Mark3-Validation` | Report `mlflow` block |
| --- | --- | --- | --- | --- |
| A | `--no-mlflow` | `0` (`RESULT: PASS`) | 4 → **4** (no new run) | absent |
| B | *(default)* | `0` (`RESULT: PASS`) | 4 → **5** (new run `2246801afc3a431482d36a130ec40735`) | `run_id` + `experiment` |

Both runs reported `macro_f1` 0.4629447664, `micro_f1` 0.5219874358,
`subset_accuracy` 0.2178828366, with `|diff|` of 6.793e-12, 4.900e-11 and
1.213e-11 against the reference. The DVC stage uses `--no-mlflow` deliberately:
a reproduction check should not write tracking state every time `dvc repro`
runs. Use the default (tracking on) when recording a run on purpose.

## Runtime is a distribution, not a number

The harness reports its own wall-clock for verification + load + inference,
which excludes Python start-up and the `torch` import. Both figures vary run to
run on identical hardware, so neither is "the runtime".

Five consecutive timed runs on the reference machine, process wall-clock
(`--no-mlflow`):

| Run | Wall-clock | Harness-reported runtime |
| --- | --- | --- |
| 1 | 33.01 s | 9.64 s |
| 2 | 18.34 s | 5.84 s |
| 3 | 24.18 s | 6.63 s |
| 4 | 20.24 s | 6.20 s |
| 5 | 27.72 s | 9.10 s |

Wall-clock: min 18.34 s, median 24.18 s, max 33.01 s (1.80x spread).
Harness-reported runtime across every run this session spans 2.38 s to 9.64 s
(4.03x), which exceeds 2x. Suspected cause, not investigated: GPU power-state
transitions and laptop thermals on a shared desktop machine, plus first-run CUDA
context setup. Treat the spread as a known artifact of this box and quote a
distribution, never a single number. No timing here is a performance, latency or
throughput claim.

### Failure semantics

- A metric outside tolerance is reported as `FAIL` and the process exits `1`.
  The tolerance is never widened to make a run pass; changing the bound is a
  contract edit with a new reason.
- Missing/drifted checkpoints or a drifted validation split exit before
  inference, because there would be nothing meaningful to compare.
- Peak VRAM is allocator peak, not whole-device usage. It is `null` on CPU.

## Guarded paths

`emora.protection` seals two paths:

- `data/processed/mark3_temporal/test_windows.pt`
- `reports/mark3_step3_final_*.json`

Reading either requires `EMORA_ALLOW_TEST_SPLIT=1`. Without it, `sealed_open()`
raises `SealedSplitError` naming the path, the variable, and the pinned test
video-ID-set anchor
(`b376f40c8579dbebec13f8509004bc2eb2ef2dd6daa49e5614d1870044ed5593`, read from
`audit-results/baseline_pin/mark3_baseline_pin.json`, never recomputed from the
split). `enforce_sealed_paths()` additionally installs a process-wide audit
hook, so an accidental bare `open()` also fails instead of silently reading.

`make guard-test` proves both directions in subprocesses: the same sealed paths
must be blocked with the variable unset and readable with it set to `1`.

The tracked test-evaluation report stays in the repository, pinned in
`baseline_pin.json`. It is no longer a serving input: `DEFAULT_REPORT_PATH` and
`api/config.py` now point at `configs/mark3_serving_thresholds.json`, whose
values are identical (all `0.5`).

## DVC stage: outs added, remote still unconfigured

`dvc.yaml` declares one stage, `mark3_validation_preflight`. Until Step 3 it
listed only `deps` and no `outs`, and the repository had no `dvc.lock`, so DVC
had no record that the stage had ever produced anything: every `dvc status`
reported all dependencies as modified, permanently.

The stage now is:

- `cmd`: `python -m emora.eval.baseline --no-mlflow --output reports/repro/mark3_baseline_repro.json`
  — the validation-only harness, never `--evaluate-test`;
- `deps`: the `emora/` package, `configs/baseline_contract.json`, the pin,
  `scripts/evaluate_mark3_step3_final.py`,
  `scripts/train_mark3_step3_controlled.py`,
  `src/models/temporal_fusion_mark3.py`, `val_windows.pt`, and the multiseed
  checkpoint directory;
- `outs`: `reports/repro/mark3_baseline_repro.json`.

`reports/repro/` is gitignored (generated run output), so the out is a DVC-only
artifact: `git status` stays clean while `dvc.lock` records its hash.

**No remote is configured** — `.dvc/config` is empty, so `dvc push` / `dvc pull`
are unavailable and this versioning is local-only. A portable, `dvc pull`-able
setup remains open work.

Line endings are the main cross-platform hazard in this stage; see the next
section.

## Known cross-platform traps

**1. DVC hashes raw bytes; git normalises them.** The reference machine runs
with `core.autocrlf=true`. A git checkout that rewrites a dependency from LF to
CRLF changes its DVC md5 with no semantic change — `+44` bytes when it happened
here — and `dvc status` reports the stage as modified. That happened once during
Step 3 on `configs/baseline_contract.json` and was reverted by restoring the
original bytes (`md5 4a1ed894287d48c806734b9b895e1b6f`, 3051 bytes).
**Diagnosis rule:** if `dvc status` calls a dependency modified but `git diff`
shows nothing, check line endings before believing it.

**2. `.gitattributes` covers DVC dependencies by class, not by file.**
It declares four rules:

```text
reports/repro/*.json text eol=lf
*.pt binary
*.py text eol=lf
audit-results/baseline_pin/mark3_baseline_pin.json text eol=lf
```

(The four `*.py` rules that preceded `*.py text eol=lf` are history; see
trap 2b for why they were replaced.)

What those do: a reproduction report that is ever committed (or force-added)
normalises to LF in the index — verified locally by force-adding a CRLF probe:
32 bytes with 3 CRLF in the worktree became a 29-byte index blob with 0 CRLF,
and `git ls-files --eol` reports `i/lf w/crlf attr/text eol=lf`. A `.pt` file is
never text-converted, diffed or merged (`git check-attr` resolves `binary: set`,
`text: unset`, `diff: unset`).

What they do **not** do: they cannot change DVC's hashing, which reads bytes
and ignores git attributes entirely; the attribute rules work only because they
make the *working tree* bytes equal the index bytes, so there is nothing left
for `core.autocrlf` to mangle. They also do not cover
`configs/baseline_contract.json` — the file that first tripped in Step 3. That
file stays LF-in-index/`core.autocrlf`-dependent-in-worktree and is not a
locked DVC dependency, so on a Windows clone it can still show a worktree hash
difference without a `dvc status` consequence. Fixing it would need an `eol=lf`
rule for the contract; it remains an **open trap**, recorded and not silently
patched.

**2a. The four rewritten dependencies were normalised (done).** In Step 3 the
lock recorded CRLF byte hashes for four dependencies:

```text
scripts/evaluate_mark3_step3_final.py
scripts/train_mark3_step3_controlled.py
src/models/temporal_fusion_mark3.py
audit-results/baseline_pin/mark3_baseline_pin.json
```

They are now normalised. Note what `git add --renormalize` does and does not do:
those four files were **already LF in the index** (`i/lf w/crlf`) — the CRLF
existed only in the working tree, where `core.autocrlf=true` had rewritten it on
checkout. Renormalizing therefore staged nothing at all. The fix was to add four
per-file `eol=lf` rules and re-check out the files, which made the working
tree LF (`i/lf w/lf`). Those rules were later generalised to `*.py` (trap 2b). Content did not change: the HEAD blob SHAs were identical
before and after (`fbaea4c6…`, `b3ad7ef8…`, `5410bd43…`, `42a5c5ff…`) and
`git diff HEAD` over those paths was empty. Only line endings moved — sizes fell
by exactly one byte per CRLF (15,720→15,304, 16,438→16,033, 8,496→8,247,
30,575→29,335). `dvc commit -f` then re-recorded the four LF md5s in `dvc.lock`,
after which `dvc status` reported `Data and pipelines are up to date.`

The pin file is the test-split guard anchor, so it was checked separately after
the rewrite: it still parses as JSON and still contains the pinned anchor
`b376f40c…5593`.

**The lock is now platform-stable for these four deps, but that is an inference,
not a measurement.** No Linux checkout exists here (no Docker, no WSL), so the
claim is: *the index and working tree now agree, therefore a Linux checkout
receives LF and recomputes the same md5s.* The final proof is the first CI run.

**2b. The narrow rules were correct but fragile; `*.py` is the actual fix.**
The four per-file rules in trap 2a fixed exactly the four dependencies that had
already been recorded with CRLF hashes. They did not fix the *class* of bug: any
`.py` file added to `dvc.yaml` later would be checked out CRLF on this machine
(`core.autocrlf=true`) and hash differently on Linux, and nothing would warn
anyone until a runner reported a "modified" dependency. A rule that has to be
re-derived per dependency is a rule that will be forgotten once.

The general rule `*.py text eol=lf` replaces all four. The narrow rules were
removed rather than kept alongside it, because a surviving narrow rule can mask
a failure of the broad one — the pinned file would stay `w/lf` even if the
`*.py` rule were wrong. The pin JSON is not `.py`, so it keeps its own rule.

The flip rewrote **56 files** in the working tree (measured with
`git ls-files --eol -- '*.py'`: 56 `i/lf w/crlf`, 36 `i/lf w/lf`, 1 `i/lf
w/mixed`, 1 `i/none w/none`). Like trap 2a, this was **invisible to `git diff`**:
the index was already LF, so only the working-tree bytes moved. That is why the
proof here is blob identity, not a diff:

- all 56 working-tree copies were deleted and re-checked-out one path at a time;
  every one hashed to the **same blob SHA** as before the flip;
- `git diff` and `git diff --cached` over `*.py` are both empty, and every
  working-tree `.py` hashes to its index blob (94/94);
- the four pinned deps are byte-identical (`42a5c5ff…`, `fbaea4c6…`,
  `b3ad7ef8…`, `5410bd43…`), sizes unchanged, and the pin still parses with the
  sealed anchor `b376f40c…5593` present.

**No dependency was already platform-dependent, so `dvc.lock` did not change.**
Every path listed in `dvc.yaml` and every path with a hash in `dvc.lock` was
intersected against the 56: the intersection is **empty**. That includes the
`emora` directory dep, whose seven files were already `i/lf w/lf`. So the lock
was correct before this change and is correct after it — the flip removes the
*latent* hazard for future deps, it does not repair a current hash.

The two rows that were not plain `i/lf w/crlf` are now explained rather than
left dangling:

- `scripts/aggregate_mark3_step3_multiseed.py` was `i/lf w/mixed` (mixed line
  endings, an editor artifact). Re-checkout made it `w/lf`; blob `1ead6fb6…`
  unchanged.
- `api/__init__.py` is `i/none w/none` because it is a **0-byte file** (blob
  `e69de29b…`, the canonical empty blob), not because it is missing from the
  index. `git ls-files --stage` reports mode `100644` with that blob, and
  `i/none` is simply how git classifies content with no line endings to detect.
  Nothing to convert, nothing to verify beyond the unchanged empty blob.

After the flip: 93 files `i/lf w/lf`, 1 `i/none w/none`, **0 `w/crlf`**;
`dvc status` still reports `Data and pipelines are up to date.` with
`dvc.lock` unmodified. The test suite was run before and after the rewrite and
returned the same result both times (96 passed, 4 subtests passed, exit 0).

**2c. A bulk restore rebuilds the worktree from the index, `.gitattributes`
included.** `git checkout -- .` and `git restore .` do not mean "put the files
back the way they were": they write the worktree *from the index*, which means
an uncommitted edit to `.gitattributes` is silently discarded and the same
command then re-checks-out every file under the **old** rules. That is not a
theoretical hazard here — it happened during the `*.py` cleanup and invalidated
a measurement mid-run: after a bulk `git checkout -- .`, a re-measurement showed
the `w/crlf` count had risen from 54 to 90 instead of falling, because the new
`*.py` rule had been reverted by the very command meant to apply it.

Rule: **commit the `.gitattributes` change first, in its own commit, and
re-check out files in a separate step.** Never mix the two in one session that
also contains a bulk command.

Bulk and per-path are also not equivalent in practice on this machine: a bulk
`git checkout -- .` restored the `.py` files with CRLF even where
`git check-attr` resolved `eol: lf`, while `git checkout -- <path>` run one path
at a time produced LF. Only the per-path form was verified, so prefer it, and
re-run `git check-attr text eol -- <path>` plus `git ls-files --eol -- <path>`
before trusting any "this should now be LF" expectation.

**3. Report bytes are platform-dependent, including the DVC out.** The harness
writes with `Path.write_text`, so on Windows the recorded out contains CRLF (316
CRLF pairs in the 10,618-byte out, md5 `6d0f0da832dfba4a988a0ae36ff3727c`). A
Linux runner writes LF for the same stage, so its out hash differs and
`dvc status` will report the out as modified after the first Linux run. That is
the intended detection, not corruption: the lock records bytes, the bytes
genuinely differ, and the *deps* are the part that must agree. The report also
embeds a run timestamp, so the out is never byte-stable across two runs on one
machine either.

**4. `dvc.lock` carries no DVC version.** Its first line is `schema: '2.0'`; the
file contains no `dvc:` field. So the lock is **not** pinned to 3.66.1 —
nothing in it records its writer. It was produced by DVC **3.66.1 (pip)**,
Python 3.12.10, on Windows 11, and the repository should be treated as tied to
that series. A CI runner whose DVC cannot read `schema: '2.0'` fails loudly at
load; the quieter risk is a *newer* DVC silently rewriting the lock during a
run, because no version is recorded to compare against. Pin DVC in CI
(`dvc==3.66.1`) and regenerate the lock deliberately — never as a side effect of
an unrelated `dvc repro`.

### Local git config (set on this machine, not in the repository)

This clone has `core.autocrlf input` set locally
(`git config --local core.autocrlf input`), overriding the machine-wide
`core.autocrlf=true` that produced the traps above.

It is **defense-in-depth, not the fix.** The fix is the `*.py text eol=lf` rule
(trap 2b): the rule is what makes the working tree match the index. The config
only changes what a future checkout would do in the case where a rule is
missing, which is exactly the case that keeps recurring.

It is `input` and deliberately **not** `false`. `input` still normalises
CRLF→LF on commit for files git considers text, so a CRLF worktree copy cannot
be committed as CRLF. `false` disables normalisation in both directions: a blob
containing CRLF would be stored as-is and would then hash differently on a Linux
checkout, which is trap 1 again with the safety net removed.

The setting lives in `.git/config`, so it is **not captured by any commit** and
a fresh clone elsewhere does not inherit it. The repository must therefore never
depend on it; treat a missing `core.autocrlf=input` as a normal state and rely
on the attribute rules alone.

## Design note: wiring this into CI (not implemented in this step)

The harness is deliberately **not** in `.github/workflows` yet. Doing it
properly needs three things that do not exist today:

1. **Artifact availability.** `checkpoints/` and `data/processed/` are
   gitignored and DVC has no remote, so a clean CI runner has neither the five
   `best.pt` files (~54 MB total) nor `val_windows.pt` (~41 MB). CI must obtain
   them from a cache or artifact store first, and verify them against
   `baseline_pin.json` afterwards — the same `sha256` check the harness already
   performs, so a tampered cache fails loudly.
2. **A separate workflow, `repro.yml`.** It should run on changes to
   `src/models/temporal_fusion_mark3.py`, `scripts/train_mark3_step3_controlled.py`,
   `scripts/evaluate_mark3_step3_final.py`, `emora/`, or `configs/baseline_contract.json`,
   rather than on every push, because it needs a GPU (or a long CPU fallback).
   It must invoke `make repro`, never `scripts/evaluate_mark3_step3_final.py`
   with `--evaluate-test`.
3. **Tolerance selection by runner class.** GPU runners that match the
   reference box (`RTX 4050 Laptop`, `torch 2.14.0+cu130`) use
   `--tolerance-profile same_hardware`. CPU or different-GPU runners use
   `--tolerance-profile shared_hardware_ci` and must record which profile ran;
   the JSON report already carries it. The profile is selected by the workflow,
   never by editing the numbers in the contract.

Once DVC has a real remote, the natural shape is: `dvc pull` the two
artifacts, `python scripts/pin_baseline_manifest.py --check`, then `make repro`,
then `make guard-test`. The pin check and the guard test are independent of the
reproduction result and should run even when `make repro` fails.

### CI first-run checklist

The line-ending trap is now fixed at the source (trap 2a), but a fix that is only
asserted locally is not proven. These checks confirm the fix on the first Linux
checkout and catch any dependency the rules missed:

- [ ] **Unconditionally, before every commit and in CI**, run
      `make check-eol` (or its literal command `python scripts/check_eol.py`
      where `make` is not installed). It exits non-zero if any tracked `*.py`
      file in the worktree is `w/crlf` or `w/mixed`, and prints the offending
      paths. This one is **not** dependency-scoped like the item further down:
      a bulk restore can break every `.py` file at once (trap 2c), and the
      failure is invisible to `git diff` because the index bytes never moved
      (trap 2a). Verified in both directions: exit `1` on a CRLF worktree copy
      of `api/config.py` (blob unchanged), exit `0` after a per-path restore.
- [ ] Pin DVC to `3.66.1` (the series that wrote the lock — it records no
      version itself).
- [ ] On the **first Linux checkout**, run `dvc status` and require
      `Data and pipelines are up to date.` — **this is the verification of the
      fix, not a search for a bug.** The four normalised deps must produce the
      same md5s there as they do here; a "modified" dependency means the fix did
      not hold and the trap is still live.
- [ ] If a *dependency* is flagged modified, compare `git status` / `git diff`.
      Clean tree + "modified" dependency means line endings (trap 1), not data
      drift.
- [ ] If only the out `reports/repro/mark3_baseline_repro.json` is flagged,
      confirm it is the CRLF/timestamp artifact (trap 3) by comparing hashes,
      then regenerate the lock deliberately.
- [ ] **Before a new file becomes a DVC dependency**, run
      `git ls-files --eol -- <path>` and require `w/lf` *before* the first
      `dvc repro` / `dvc commit`. A `w/crlf` here means the working-tree bytes
      differ from what a Linux runner will hash, and the lock will be
      platform-dependent again (trap 1, trap 2b).
- [ ] Record which tolerance profile the runner used in the workflow log; the
      JSON report carries it too.

## Not verified in this environment

See the Step 2 and Step 3 reports. Not exercised on this machine:

- **`make` itself** — still not installed, and no WSL or Docker. The Makefile
  has therefore never been executed *by make*; every recipe was run as its
  literal shell command instead. **Resolution chosen: (b)
  `scripts/run_make_targets.py`**, which parses the Makefile and runs the recipe
  lines, expanding only `$(ROOT)` and `$(PYTHON)` and refusing any other
  `$(...)` rather than guessing an expansion. Verified against `check-eol`
  (exit `0`) and it lists all six targets, so the file parses and the recipe is
  the documented command. It is **not** equivalent to make: no pattern rules, no
  prerequisites, no rebuild logic — none of which this Makefile uses. The
  alternative, **(a) install make and re-run one cheap target**, is still open
  and remains the better long-term fix.
- **CI execution** — no `act`, no hosted CI logs.
- **Docker / `compose.yaml`** — no `docker`. The `./configs:/configs:ro` mount
  and the `EMORA_MARK3_REPORT_PATH=/configs/mark3_serving_thresholds.json`
  default are *configured, unverified (Docker unavailable)*.
- **DVC remote end-to-end** — no remote configured at all.
- **The `shared_hardware_ci` tolerance profile** — never run; see above.
- **`.gitattributes` on a real Linux checkout** — neither Docker nor WSL is
  available, so **fix applied locally; not verified on a Linux checkout.** All
  94 tracked `.py` files now read `w/lf` here (trap 2b) and the four normalised
  deps' `dvc.lock` md5s were recorded from LF bytes, which makes the lock
  platform-stable by construction — but the first Linux `dvc status` is still
  the proof, and it has not run.
- **Real Evidently drift on real data** — `scripts/evidently_real_drift.py` is
  delivered but has not been executed against the cached window artifacts.
- **Raw-media inference** — `data/raw/` is empty; see
  `docs/mark4/raw_media_feature_space_note.md` and the blocking gate in
  `docs/mark4/feature_extractor_equivalence_plan.md`.
