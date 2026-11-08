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

**The remaining model bottleneck is jointly assigning people and events, not
simply classifying source/destination pairs.** The original 719-row training
set had 23 apparent positive event labels, but seven credited the wrong person.
Do not reuse or retune that consumed population.

**New, qualified training supervision (November 8):** The separately frozen
[actor-credit v4](../benchmark/receipts/person-pair-actor-credit-v4-train-result-20261108.json)
cohort has **3,373 causal pairs in 401 independent synthetic training worlds**.
Only **69 of 166** canonical positives credited the correct physical actor;
97 wrong-person credits were excluded. The verified positives span **37 worlds,
including 15 close-double-exit worlds**, with 169 multi-person hard-negative
worlds. All preregistered person-credit coverage gates passed. The preceding
[v3 attempt](../benchmark/receipts/person-pair-actor-credit-v3-train-result-20261108.json)
was rejected because a misnamed physical scenario selected no close doubles;
its frozen receipt is retained. This is qualified *training evidence only*;
there is no newly approved model or real accuracy claim.

**Model screening result:** On the same qualified v4 training worlds, the
[two-head endpoint model](../benchmark/receipts/person-pair-actor-credit-ranker-v1-result-20261108.json)
recovered 3–6 actor-correct exits per grouped seed but selected **9–14 false or
unresolved pairs**. A separately frozen
[causal-history/pose model](../benchmark/receipts/person-pair-actor-credit-trajectory-v1-result-20261108.json)
used the *same folds, seeds, optimizer and zero-FP gate*; it recovered 1–3
correct exits and selected **5–7 false or unresolved pairs**. Both failed
**all three seeds**, so no checkpoint, fresh validation or independent set was
opened. Neither should be promoted or tuned on these consumed internal folds.

**Event-level assignment has also failed the safety gate.** A frozen
[causal graph and exact-one-person-event trial](../benchmark/receipts/person-pair-event-allocator-v1-result-20261108.json)
found that the 69 verified pairs represented only **49 unique person-events
across individual synthetic scene arms** (39 after pairing clean/ghost physical
worlds). Seventeen event groups had multiple alternative positive pairs.
Exact bipartite matching avoided selecting any duplicate person-events, but
the model still selected **5, 11 and 12 false pairs** while recovering **8,
3 and 5** distinct person-events across three fixed grouped training seeds.
All seeds failed. The matching result used the whole scene, which is not yet a
deployable causal online algorithm. No fresh validation or checkpoint exists.

**P065 event support does not prove the event's physical actor.** A separately
frozen [source/arrival event audit](../benchmark/receipts/p065-event-person-credit-v1-result-20261108.json)
replayed 40 preselected v4 synthetic training scenes. P065 emitted 91 events;
the canonical *anonymous direction/time* matcher called 85 true. Among those
91 events, **22** had both supporting tracks physically consistent with the
canonically credited actor, **24** credited a different person despite
same-person supports, **20** contained tracks from different people, **19**
lacked unambiguous support attribution, and **6** were unmatched by the
anonymous scorer. These categories are exclusive. **This is not a new
real-world precision result or 69 counting errors**: P065 counts anonymous
crossings, and support tracks can provide scene corroboration without proving
identity. It does invalidate treating the support pair or anonymous time
match as a ground-truth person-instance event owner.

**Next research bet:** Reframe the remaining Passage problem as **scene-level
crossing cardinality and direction** with explicit competing physical tracks
and an unmatched/no-event option. Avoid training a rescue head against
supposed P065 person ownership from anonymous time matches. First establish
which independently reviewed *real* missed crossings and duplicates are
visible in paired native-rate footage, then freeze a mechanism and new
validation; protect close doubles and hard negatives. Independent blind real
review and the 99%/95% bar remain required for any production change.
Synthetic actor IDs are offline labels only, never runtime inputs.

The v4 actor-credit dataset and trajectory vectors are **locally archived**
under `person_pair_utility/data/` (ignored, checksums in receipts) as well as
their original `output/` paths. Restore missing output files from `data/` after
verifying the recorded SHA-256 before any reproducibility work. Do not delete
the actor-credit manifest or run cleanup over those durable inputs.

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
| Corrected-label endpoint model | 3–6 correct exits but 9–14 false/unresolved pairs per seed | [v4 endpoint](../benchmark/receipts/person-pair-actor-credit-ranker-v1-result-20261108.json) |
| Corrected-label causal history model | 1–3 correct exits but 5–7 false/unresolved pairs per seed | [v4 trajectory](../benchmark/receipts/person-pair-actor-credit-trajectory-v1-result-20261108.json) |
| Exactly-one scene graph | 3–8 distinct events but 5–12 false selections, zero passing seeds | [Event allocator](../benchmark/receipts/person-pair-event-allocator-v1-result-20261108.json) |
| P065 event support as person-owner label | Only 22/91 emitted events had supports matching the canonically credited person on a fixed synthetic sample | [P065 ownership audit](../benchmark/receipts/p065-event-person-credit-v1-result-20261108.json) |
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
