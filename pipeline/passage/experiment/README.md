# Passage model research: current handoff

**State as of 2026-11-08:** P065 is the deployed model. No challenger has passed
the required independent recall and fresh blind-reviewed real-footage gates.
The goal remains **at least 99% precision and 95% recall**, measured on real
school footage with prediction-independent physical truth. Synthetic scores are
research evidence, not a production qualification.

## First commands on the Windows development laptop

```powershell
git status --short --branch
.\dev.ps1 passage-job
.\dev.ps1 jetson health
.\dev.ps1 jetson passage-review status
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_cohort --verify
```

`passage-job` reports the **latest committed research result** by default, not
an unrelated tooling receipt. It also shows any live heavy-job lock and the
candidate's independent TP/FP/FN and duplicate-count deltas. Supply an
experiment action to inspect a specific result. The laptop is the only allowed
training host. Run **one heavy job at a time**. Do not deploy or restart P065
to exercise an unqualified candidate.

The two already-modified files `jetson/jetson.md` and
`pipeline/passage/passage.md` belong to other work. Leave them untouched.

## Where the live work is

| Need | Location |
| --- | --- |
| Deployed neural/scoring and settlement logic | [`../scene_crossing.py`](../scene_crossing.py) |
| Frozen P065 source checkpoint | [`../scene_crossing_p065_frozen_direction_heads.pt`](../scene_crossing_p065_frozen_direction_heads.pt) |
| Shared training/evaluation, feature reconstruction | [`../training/scene_crossing.py`](../training/scene_crossing.py) |
| Causal synthetic observation replay | [`../training/runtime_tape.py`](../training/runtime_tape.py) |
| Latest event-impact training and helper code | [`event_impact_birth/run.py`](event_impact_birth/run.py) |
| Latest helpful-echo protection experiment | [`helpful_echo_guard/run.py`](helpful_echo_guard/run.py) |
| Hard-case validation coverage and fast checks | [`harness/README.md`](harness/README.md) |
| Frozen split selection for November 10–13 | [`../benchmark/fresh_clock_cohort.py`](../benchmark/fresh_clock_cohort.py) |
| Immutable experiment protocols, outcomes and audits | [`../benchmark/receipts/`](../benchmark/receipts/) |
| Full system-level Passage reference | [`../passage.md`](../passage.md) |

Older experiment directories are **research history, not competing active
implementations**. They are retained because freeze receipts bind source hashes
and because each covers a distinct failure mechanism. Do not deduplicate or
delete them merely because two runners have similar code: doing so can break
historical reproduction. New shared utilities belong in `harness/` or the
relevant `training/` module, not in another copied runner.

## Recent echo challengers and causal test

The following totals are **from different frozen synthetic cohorts**; never
combine them or compare one cohort's TP count with another's:

| Trial and evidence | P065 TP / FP | Candidate TP / FP | Decision |
| --- | --- | --- | --- |
| [Event-impact birth v1](../benchmark/receipts/event-impact-birth-v1-result-20261108.json) | 295 / 35 | 294 / 15 | Rejected: lost 1 true crossing |
| [Helpful-echo guard v2](../benchmark/receipts/helpful-echo-guard-v2-result-20261108.json) | 301 / 35 | 297 / 14 | Rejected: lost 4 true crossings |

**New score-only mediation test (2026-11-08):**
[`source-preserving-mediation`](source_preserving_mediation/run.py) held the
original P065 count-support stream unchanged while blending the causal neural
scores with a second echo-filtered stream. On already consumed training worlds,
the fixed `alpha=0.4` reduced FP from 31 to 13 at 382 TP unchanged. It was
frozen before fresh validation and evaluated on a **hard-case-qualified** new
population, including one helpful double-exit source echo in each of the
exact and jittered arms. Validation changed from 521 TP / 35 FP to **519 TP /
26 FP**. It lost two genuinely detected exits and failed recall safeguards;
**independent remained unopened**. Full evidence:
[`result`](../benchmark/receipts/source-preserving-neural-mediation-v1-result-20261108.json)
and [selection artifact](../benchmark/receipts/source-preserving-neural-mediation-v1-selection-20261108.json).

This rules out losing count support as the *only* recall failure. The network
actually needs some of the suspect fragment's neural evidence to find a true
exit. Another uniform attenuation or hard tracklet veto is unlikely to solve
the bottleneck. Develop person-level causal crossing evidence that can recover
real close exits before suppressing duplicate pulses.

**New physical exit-rescue experiments (2026-11-08):**
[`person-backed-exit-rescue-v1`](support_pair_rescue/run.py) tried adding
delayed exits from unused TrackTrack-backed departures and destination births,
without touching P065's neural predictions. The train-only grid recovered
3 true exits but added 21 false events, so fresh validation was not opened.
An explicit [consumed-train geometry diagnostic](../benchmark/receipts/person-backed-rescue-geometry-finding-20261108.json)
showed all three recoveries moved outward quickly near the image edge, while
the 21 false pairings had slower and less peripheral source motion. A single
frozen [moving-edge second-exit rule](moving_edge_second_exit/run.py) then
recovered three train TPs with zero train FP gain. On its qualified **new
synthetic validation**, however, P065's **359 TP / 43 FP** became **360 TP /
45 FP**, with two extra duplicates in multi-person crossings. It was
[rejected before independent](../benchmark/receipts/moving-edge-second-exit-v1-result-20261108.json).
This closes fast-edge geometry as a general-purpose safe rescue rule.

**Training-only physical pair supervision audit (2026-11-08):** A frozen
[`person-pair-utility` census](person_pair_utility/probe.py) observed the actual
add-only source/destination pair path on a new training-only population with
close double exits, pass-bys, 64 multi-crossing controls, dense crowds and
continuous activity. Only **37** proposals survived existing support rules:
**6** had the same synthetic physical actor and a matching exit, while **31**
paired unrelated actors. Only **8** multi-person negative proposals were
collected, across **6 distinct worlds**. A separate
[arm-deduplication audit](../benchmark/receipts/person-pair-utility-census-v1-coverage-audit-20261108.json)
confirmed **6 distinct positive physical worlds**, far below the preregistered
20-positive and 20-hard-negative minimums. No classifier was trained, and no
validation or independent set was generated. Physical correspondence is also
not event utility: a same-person pair can still duplicate an earlier P065
crossing. The next useful source is *all* causal, person-backed pair hypotheses
including P065-owned and ambiguous pairs, labelled offline by synthetic actor
and event utility, rather than training from sparse rescue emissions or trying
another fixed geometry rule.

**All-pair hypothesis census (2026-11-08):** The separately frozen
[`all_pairs.py`](person_pair_utility/all_pairs.py) reuses only the above consumed
training worlds, observes **1,420** person-backed hypotheses before singleton
and consumption vetoes, and labels them offline: **475** physically valid
same-actor exits (108 distinct worlds), **942** unrelated pairs, and **196**
P065-supported pairs. The event matcher alone calls 163 proposals useful across
16 worlds, but a [strict person-ownership audit](../benchmark/receipts/person-pair-all-hypotheses-v1-strict-audit-20261108.json)
shows **108 of those 163 would be credited to the wrong physical person**.
Requiring actual matching synthetic actor, a real exit, and no consumed P065
endpoint leaves **23 conservative extra-exit proposals in 10 independent
physical worlds**. That meets the *minimal training-only feasibility threshold*,
not any precision/recall or promotion gate. The next justified effort is a
small, physically world-grouped utility classifier trained on these causally
available observations. Every candidate must still prove strict zero-FP,
zero-duplicate event-level improvements on newly frozen validation and then
independent real, prediction-blind review before deployment.

**World-grouped utility fit (2026-11-08):** The frozen
[`fit.py`](person_pair_utility/fit.py) then tested a linear model and an 8-unit
MLP on **719** first-available, unconsumed, person-backed pairs (23 strict
additional-true-exit labels), using three grouped internal training folds
and three fixed seeds per model. Thresholds were set *only* above the maximum
negative score in each training fold, with no fresh validation used. In all
three seeds, linear recovered **0** additional exits and selected **1** false
positive. The MLP recovered **8–9** strict extra exits, but selected **5–6**
false positives and **7–12** near-time competing-pair conflicts; neither
model recovered a protected local close-double exit. Both are **rejected
before fresh validation**. This confirms the causal pair *proposal* bottleneck
can be widened without losing P065, but simple source/destination endpoint
geometry does not yet generalize to safe person-level additional exits.
Do not tune thresholds on these consumed internal heldouts; next work needs
more informative person/trajectory observations, rich close-double-exit
physical supervision, and event-level joint assignment/ledger constraints.

**Causal 750 ms trajectory continuation (2026-11-08):** A frozen
[`trajectory.py`](person_pair_utility/trajectory.py) trial replayed the same
719 eligible consumed-training pairs. It included 1.5 seconds of source-track
history, up to 750 ms of destination-track continuation, anonymous pose
proportions, and a one-to-one source/destination selection. History became
available for **678/719** destination tracks. In three fixed world-grouped
training-fold seeds, the 16-unit model selected **2–4** strict extra exits
but also **3–5** false person pairings, and **zero** protected close-double
exit recoveries. All three seeds **failed** the preregistered zero-FP and
close-double-exit gates. No fresh validation or independent set was opened,
no model was saved for deployment, and P065 was not changed. Do not adjust
the 750 ms window or model thresholds based on these consumed internal folds.
The next credible advance requires more independently identified close-exit
persons, not another small endpoint/trajectory classifier on these worlds.

**Person correspondence versus event ownership (2026-11-08):** A frozen
[`dual_task.py`](person_pair_utility/dual_task.py) test used the same 719
consumed training-only trajectory pairs. The shared 32/16-unit model learned
135 positive same-person pairs separately from 23 strict additional-exit
events. It recovered 7–9 genuine extra exits, including 1–3 local double
exits, across three grouped seeds, but selected 11–13 false event pairs and
2–4 near-time conflicts; **rejected before fresh validation**. A fixed-seed
[posthoc error audit](../benchmark/receipts/person-pair-dual-task-v1-false-pair-audit-20261108.json)
reproduced all nine original heldout folds: of 36 selected false proposals,
10 linked different people, while **26 represented already matched/owned or
otherwise non-additional same-person evidence**. The main obstacle is now
explicit **person-aware event ownership**, not just cross-camera correspondence.

**Causal P065 ownership falsification (2026-11-08):** Frozen
[`event_owner_probe.py`](person_pair_utility/event_owner_probe.py) replayed all
146 consumed training worlds with 719 candidate pairs and the unchanged P065
event ledger. Only emitted P065 exits at the actual candidate decision time
can own a candidate. In the 60 fixed, repeated dual-task selections, rejecting
matching **support edges** removed 17/36 false proposals but also **3/24
genuine extra exits**; rejecting matching **camera-local tracks** removed
33/36 false proposals but also **11/24 genuine exits, including all five
protected close-double-exit selections**. The separate
[rejection audit](../benchmark/receipts/person-pair-event-ownership-v1-gate-audit-20261108.json)
records the exact recall-versus-FP tradeoff. Some genuine extra crossings
share P065 support/track IDs; P065 event ownership by edge or track is **not
physical person ownership**. Do not add either veto or tune these consumed
training-fold predictions. The next useful architecture must assign *distinct
person instances* and existing event credit jointly, with supervised close
crossings, before trying any extra event emission.

**Actor-credit label integrity (2026-11-08):** The original canonical scorer
matches events by direction and time, not by the *person who crossed*. A
physically valid source/destination pair can therefore be labeled useful by
accidentally matching a missed crossing by someone else. The [frozen v2 actor
audit](../benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json)
replayed the 23 formerly "strict" training-positive pairs and checked the
actual person matched to each newly added event using simulator IDs **only
after** scoring. **Seven of 23 positive labels credited the wrong person**;
16 credited the correct person across just **eight independent physical
worlds**. All three local double-exit positives survived. This fails the
earlier ten-distinct-world positive-supervision gate, independently of the
rejected model's false events. The original actor-audit v1 freeze is an
invalid, no-result attempt (matcher import error); v2 corrected it before
replay without changing P065 or the original data. Do not retrain on the
719-row consumed set, alter historical labels, or promote any of its models.
Build a new, separately frozen synthetic training population with enough
*actor-credited* extra crossings, and make this person-credit check a
pre-training gate. Synthetic actor IDs must never become runtime features.

The v2 model passed synthetic validation while **zero helpful echoes** were
present. Its frozen independent cohort contained four, and it suppressed all
four. This was a validation **coverage defect** as well as a model recall
failure. The new evidence gate would have stopped that trial before independent
data were opened. It does not retroactively change the trial's outcome:

```powershell
.\dev.ps1 validate passage-evidence --receipt pipeline/passage/benchmark/receipts/helpful-echo-guard-v2-result-20261108.json
```

Expect exit status 2 (`underpowered_or_invalid_do_not_open_independent`).
For a new trial, preregister a hard-case coverage requirement with fixed seeds
and call `require_pre_independent_qualification` before opening independent.
If coverage fails, **freeze a new experiment**. Do not add cases to the
consumed validation split or tune its model against independent results.

## What to do next

The real blocker is not classifying injected false tracklets. Removing them
can erase evidence that P065 used to recognize genuine close double exits.
The stronger next model needs **person-level temporal crossing evidence**
that can detect true close crossings independently of a false fragment.
Include *both* harmful and TP-helping fragment cases in validation, plus
real dense, multi-person and negative controls. Keep separate train,
validation, and independent populations.

The next real-data milestone is the already-frozen **November 10–13, 2026**
school-clock cohort. Its entire scheduled opportunity ledger must be
accounted for, including missing and unusable footage. Recording continuity
must qualify, and physical truth must be reviewed independently of model
predictions before scoring. Jetson health was last reported PASS, but camera A
exposure was degraded. Do not claim real accuracy until the qualifying review
and independent gates pass.

The read-only
[`fresh_clock_opportunities.py`](../benchmark/fresh_clock_opportunities.py)
can audit a **local copy** of the recorder's durable
`validation_audit_opportunities.jsonl` against *all 1,440 already frozen clock
minutes*. For example:

```powershell
.\.venv\Scripts\python.exe -m pipeline.passage.benchmark.fresh_clock_opportunities --opportunities <local-jsonl-path> --output <local-report-path>
```

It combines the initial opportunity and later `recording_started` outcome by
immutable opportunity ID and derives the scheduled local time from the first
UTC observation and saved lateness. A missing outcome, failed start, unavailable
source, future time, and absent opportunity stay distinct. Even a reported
`recording_started` **does not certify** paired media, minimum 10 FPS, visual
quality, school attendance, blind truth, or a no-crossing interval. Those
requirements remain separate hard gates before any model scoring; the audit
never reads model predictions or changes Jetson services.

## End-of-work checkpoint

Run relevant scoped tests
(`.\dev.ps1 test pipeline/passage/experiment/harness/test -q`), the frozen-clock
integrity check, `passage-job`,
and `git status`. Commit/push protocol freezes **before** running synthetic
generation; commit/push result receipts after completion. Preserve source
hashes, rejected trial evidence, the active production P065, and unrelated
dirty files. Report validation and independent outcomes separately, with
which gates failed.
