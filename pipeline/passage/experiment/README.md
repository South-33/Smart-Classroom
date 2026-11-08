# Passage research: current handoff

**As of 2026-11-08:** **P065 remains deployed.** No new candidate is approved.
The original goal is **precision >=99% and recall >=95% on qualifying fresh,
prediction-blind human-reviewed real school video**. Synthetic scores, training
folds, and camera-health reports do not establish this goal. Do not mark it
complete without the independent real-footage evidence.

## Start here on the Windows development laptop

```powershell
git status --short --branch
.\dev.ps1 passage-job
.\dev.ps1 jetson health
.\dev.ps1 jetson passage-review status
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_cohort --verify
```

Use `./dev.ps1` equivalents from the repository root, on `main`. Train only
on Windows and run **one heavy job at a time**. Do not stop, retune, or replace
P065 to test unqualified research. The pre-existing edits to
`jetson/jetson.md` and `pipeline/passage/passage.md` belong to other work;
preserve them.

## Current decision and next useful work

**The bottleneck is person-correct crossing evidence, not a better threshold.**
The last training set included 719 candidate pairs and 23 supposedly strict
positive event labels. An unchanged P065 replay proved that **7 of those 23
positive events credited the wrong physical person**. Only 16 were correctly
credited, across **8 distinct physical worlds**. See the
[actor-credit audit](../benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json).
Three close-double-exit positives were correctly credited. Do not fit another
classifier to the consumed 719 rows or tune against their internal folds.

The next model trial should:

1. **Freeze a new synthetic *training* population** with sufficient independent,
   actor-correct close exits, multi-person crossings, negative passages, and
   harmful as well as TP-helping fragments. Freeze source hashes, seeds,
   label method, minimum coverage, and model selection rules **before generating
   data**. Do not mix new training with consumed validation or independent data.
2. **Qualify labels before training** using
   [`harness/person_credit_gate.py`](harness/person_credit_gate.py). It checks
   the credited truth actor, deduplicates physical worlds across clean/ghost
   arms, and rejects missing credit or inadequate positive/negative coverage.
   Synthetic actor IDs are offline labels only; **never model inputs**.
3. Test a **person-instance-aware event allocator**, not track-ID ownership or
   timestamp-only suppression. P065 may reuse a track/edge across two genuine
   crossings. Protect both close-double exits and strict zero-new-FP behavior.
   Test only on newly frozen validation after passing training feasibility;
   reserve independent and real reviews until their respective gates.

The detailed gate contract, CLI, and targeted replay workflow are in
[`harness/README.md`](harness/README.md). On the **existing consumed training
worlds only**, [`harness/selected_pair_worlds.py`](harness/selected_pair_worlds.py)
rebuilds selected cases without regenerating the entire census. The
[parity benchmark](../benchmark/receipts/passage-harness-selected-replay-v1-20261108.json)
measured **3.419 s instead of 330.886 s (96.77x)** for three cases versus the
historical 298-case full build, with identical tapes, synthetic labels, neural
features, and P065 logits. That is a *targeted-replay* gain, **not** a full
training speedup.

## Why the previous approaches were rejected

The evidence is retained in the immutable receipts and Git history. Trial
populations differ; do **not** compare or sum their TP/FP counts as if they
were from one evaluation set.

| Failure mechanism | Grounded finding | Representative evidence |
| --- | --- | --- |
| Uniform echo attenuation | Suppressed genuine close exits even with count support preserved | [Neural mediation](../benchmark/receipts/source-preserving-neural-mediation-v1-result-20261108.json) |
| Edge-motion rescue | Added a true exit on new validation but also two false/duplicate events | [Moving-edge rescue](../benchmark/receipts/moving-edge-second-exit-v1-result-20261108.json) |
| Endpoint or 750 ms trajectory classifiers | Selected false exits and missed protected close-double exits | [Trajectory test](../benchmark/receipts/person-pair-trajectory-v1-result-20261108.json) |
| Person match + conditional utility | Recovered some close exits, but also 11-13 false pairs per grouped seed | [Dual task](../benchmark/receipts/person-pair-dual-task-v1-result-20261108.json) |
| P065 edge/track ownership veto | Suppressed genuine second exits: 3/24 (edge), 11/24 (track), on repeated fold selections | [Ownership rejection](../benchmark/receipts/person-pair-event-ownership-v1-gate-audit-20261108.json) |
| Anonymous event-utility credit | 7/23 positive training labels matched another person's crossing | [Actor-credit result](../benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json) |

The original actor-credit **v1** freeze never produced a result because of an
import error. The **v2** freeze and result are the valid audit. Do not rewrite
either freeze or historical experimental code; their hashes establish the
original evidence. Formerly promising training-fold labels and published
rejections must not be reclassified as model success.

## Real-footage path: November 10-13, 2026

The selection of **1,440 local clock-minute cells** (08:00-11:00 and
14:00-17:00 on four weekdays) was frozen **before capture**. Missing,
unusable, and unevaluated intervals remain in scope. Audit opportunities are
not person/no-crossing truth. The last reported Jetson health passed, but
inside-camera exposure was degraded; recheck current state rather than
assuming unchanged health.

On a **local copy** of the recorder's opportunity ledger, use the read-only
coverage tool:

```powershell
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities <local-jsonl-path> --output <local-report-path>
```

An opportunity marked `recording_started` does **not** prove paired media,
actual >=10 FPS, sufficient image quality, school attendance, or blind truth.
Verify recordings and establish physical crossing labels **without reading
model predictions**. Evaluate the frozen P065 baseline and any qualified
candidate only after the real cohort and review gates pass. Required real
evidence includes >=200 crossings, >=102 reviewed hard-negative minute spans,
>=3 attended school days, and the 99%/95% precision/recall goals.

## Owners and end-of-work checks

| Task | Canonical owner |
| --- | --- |
| Runtime event settlement, deployed P065 | [`../scene_crossing.py`](../scene_crossing.py) |
| Synthetic training and physical event scoring | [`../training/`](../training/) |
| Model and evidence qualification helpers | [`harness/README.md`](harness/README.md) |
| Retired, source-bound pair experiments | [`person_pair_utility/`](person_pair_utility/) |
| Frozen cohort and read-only opportunity coverage | [`../benchmark/`](../benchmark/) |
| Source-bound result receipts (do not rewrite) | [`../benchmark/receipts/`](../benchmark/receipts/) |
| Real recording review and operating contract | [`../passage.md`](../passage.md) |

```powershell
.\dev.ps1 test pipeline/passage/experiment/harness/test pipeline/passage/experiment/person_pair_utility/test -q
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_cohort --verify
.\dev.ps1 passage-job
git status --short --branch
```

Commit and push *new* protocol freezes before new runs, then their results
afterward. Preserve the live P065, blind evaluation boundaries, original
source-binding evidence, and all unrelated user changes. Frozen experiments
may contain repeated internal builders; do not refactor bound source files
merely to deduplicate old code. New reusable logic belongs in the owner
(`harness/` or `training/`), not in a new copy of a retired runner.
