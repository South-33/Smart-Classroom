# Automatic half enrollment: prove the simple loop

## Product contract

| Person state | Meaning | Automatic capture behavior |
| --- | --- | --- |
| Not enrolled | No accepted person profile exists yet. | Capture useful evidence. Create at most one provisional half-enrolled profile when one tracker epoch supplies enough internally consistent identity evidence. |
| Half enrolled | An anonymous provisional profile exists, but it has not yet earned independent return evidence. | Reuse it only on a clear match, improve useful views conservatively, and keep ambiguous returns unresolved instead of creating a nearby duplicate. |
| Half enrolled locked | The anonymous identity has been confirmed by separate encounter evidence with clear separation from competing profiles. This state is not itself proof of a distinct physical return visit. | Treat the identity as stable for automatic reuse. Continue replacing only genuinely better reference views; image quality alone cannot create or lock identity certainty. |
| Fully enrolled | Web enrollment or an admin naming a half-enrolled identity has established a human-facing identity binding. | Preserve the same automatic identity continuity and reference-quality rules. Naming is metadata/authority, not evidence that two faces are the same person. |

The web enrollment flow is outside this work. Its existing face references are
inputs to identity matching. Naming a half-enrolled profile completes the
human-facing enrollment action through the existing admin flow; it must preserve
person continuity. Automatic identity maturity and a person's display name are
separate concepts.

The user scenario is a morning class of about 30 unenrolled students and an
afternoon class of about six students, five already enrolled. Guests use the
same loop. These approximate counts describe the scenario, not labels or a
clustering target. A morning student should produce one useful card for an admin
to check and name. Afternoon known students should reuse their full enrollments.
Routine splitting, joining, moving or deleting faces means the product failed.

## Smallest useful design

Capture faces from an observed tracker epoch, check their quality and internal
consistency, compare the resulting evidence with existing full and half-enrolled
profiles, then update one clear match or create one provisional half-enrolled
person only when the evidence is clearly novel. A useful new view improves a
small bounded image set; a poor or redundant frame earns no replacement. A
tracker ID nominates continuity within a scene and is not a permanent person ID.
Tracker continuity can collect correlated samples for one encounter, but cannot
by itself promote a profile to locked. Compare competing identities; keep
ambiguity unresolved and do not let a wrong admission recruit more people.
Use one identity competition across full and half references; state determines
the action. Replacing an image must not change the person's identity or silently
reassign earlier observations.
Prefer a clear, well-lit, roughly frontal face for creation and identity matching.
Side views are optional supporting evidence with less influence, not mandatory
cards or equally reliable identity votes. Calibrate gates against useful coverage.
Face-image quality and identity certainty are separate. A high-quality lookalike
can still be the wrong person, while a lower-quality crop may still support an
already stable identity. Uncertain observations are evidence, not an automatic
new person card for every tracker epoch.

The current research hypothesis is deliberately small:

1. one tracker epoch may create a provisional half profile from a small set of
   mutually consistent useful crops;
2. a later clear match may confirm that same anonymous identity and move it to
   half enrolled locked;
3. a return that is too close to an existing profile to prove either sameness or
   novelty stays unresolved instead of creating a duplicate ID;
4. profile images are replaced only by measurably more useful views after the
   encounter has already passed the identity gate; replacement never decides
   identity;
5. admin naming changes the external identity binding, not the automatic
   confidence calculation.

This state model is now implemented as durable frozen-v5 anonymous lifecycle
state plus the existing named enrollment registry. It remains conservative:
ambiguous evidence stays unresolved, review labels never route identities, and
anonymous state does not become attendance. The evidence history below explains
why those boundaries exist.

Reuse the current detector, tracker, quality measurements, AdaFace vectors,
recording reader and identity stores first. Choose the simplest reference/match
rule that the reviewed data supports. The current immutable two-image seed rule
is an implementation under test, not a product requirement. Another model, layer,
flag or store needs a demonstrated failure that the simpler route cannot solve.

## Development loop and decision

1. Freeze source evidence once: exact face crop, source camera/frame, YOLO person
   box, wider person/scene pixels and video where available. Keep evidence of
   missing or unusable captures visible; selected saved faces alone cannot show
   collection recall.
2. Give the human reviewer chronological source batches, not predicted identities.
   The reviewer assigns stable person codes within and across batches, marks
   uncertainty, checks face-to-body association and rates whether saved crops are
   useful. Scene/body/motion evidence supports the judgment. Model scores nominate
   checks only after independent labels; the reviewer does not repair the product.
3. Replay capture, quality selection and person matching in source order with a
   gallery seeded only by full enrollments available before the sample. Human labels score the
   decisions and never route them. Distinguish the saved-crop matching test from
   video capture replay; video cannot restore absent native detail. Report wrong
   joins, duplicate profiles, missed people/captures, useful views and changes
   caused by reference updates, including drift after an intentionally wrong join.
4. Compare the current rule with one simple capture-rate-match-update rule on the
   same development inputs. Inspect same/different-person scores and quality
   failures. Freeze the accepted candidate, then use a later untouched sample and
   a loaded Jetson check. Do not keep collecting days or adding review rounds
   without a specific unresolved question.
5. Decide go, one justified acquisition/model change, or stop. If useful same-person
   and different-person evidence cannot be separated at the required tradeoff,
   report that limit instead of building more machinery around it.

The first decision is feasibility, not a population accuracy certificate.
Physical-visit labels are needed for physical-return metrics, but are not a
prerequisite for measuring saved-crop grouping, image quality or known-person
routing. Ask the reviewer only for missing evidence that changes a decision.

## Current state

Frozen v5 now persists stable anonymous half identities, competes them with full
enrollments in one identity space, protects state-defining evidence from
retention, and supports source-exact admin naming into the existing full-enrollment
owner. A registry change invalidates and rebuilds anonymous state, so the named
full identity supersedes its old half profile. Half IDs are not written to
attendance or projected onto live tracks as a second recognition result; tracker
continuity remains tracker-local while v5 identity remains encounter-evidence
derived. Engineering acceptance remains complete for persistence, source-exact
naming, supersession, recovery boundaries and loaded-system integration, but the
November 5 native review invalidates the earlier >=90% clear-return conclusion.
Using conservative person-day grouping instead of the review harness's advisory
30-minute nominations, November 5 scores 11/16 clear return person-days and the
cumulative reviewed result is now 23/29 = 79.3%. Five clear same-person person-days
remain unresolved with no wrong automatic target; each sampled failure encounter
contains only one retained crop, so the frozen two-crop consensus rescue cannot
fire. Do not lower broad similarity, PAD or capture-quality thresholds to recover
those misses. The immediate engineering priority is acquisition depth and evidence:
the useful-face recording trigger now latches the last queued candidate source so
a later rejection or tracker retirement cannot hide the 15 FPS review window.

The safety audit now covers 292 reviewed automatic half-return admissions with
zero observed wrong-person assignments. The one-sided 95% zero-error upper bound
is about 1.021%, still not the <=0.1% population target, and repeated visits remain
correlated. Later accepted-face and crossing rows **do** exist under the old
promotion label. Its source session is no longer in the current registry. That
confirms later system output, not independently verified same-person continuity.
Fresh reviewed traffic is still needed for reuse, third visits and purity. Do not
substitute replay, synthetic visitors or pair-count inflation for that evidence.
The current receipts are `jetson/receipts/half-enrollment-20261104.json`,
`jetson/receipts/half-enrollment-20261105.json`, and the Dec 9 acquisition/v5
upgrade receipt `jetson/receipts/half-enrollment-v5-20261209.json`. The
[Dec 12 snapshot](jetson/receipts/half-enrollment-snapshot-20261212.json)
confirmed active v5 on 1,449 retained crops. The 165 anonymous profiles are not
a head count: 70 have a single tracker epoch. Visual review found one likely
split, not a complete estimate of duplicates or wrong joins.

**Development only.** The [acquisition audit](jetson/receipts/half-enrollment-acquisition-20261212.json)
found a legacy off-body crop was the sole vote for a locked-profile return.
The v7 replay defers that epoch and keeps v6's deferral of the likely split.
The other 711 decisions, surviving references and all 66 locks are unchanged.
Keep v5 active pending independent review on untouched traffic.

Of 56 thin unresolved outside epochs, 49 showed quality failures and 32 had
ambiguous PAD (overlapping counts). Only one singleton showed a second image
blocked just by spacing; its embedding norm was not recorded. Keep the gates.

The [Dec 14 read-only check](jetson/receipts/half-enrollment-native-20261214.json)
confirmed the second-crop queue fixes on the running v5 build. Of 39 retained
outside epochs, 24 had at least two saves and 22 had two usable images. Both
v5 and v7 made 13 reuse decisions, created 9 cards and deferred 17 epochs.
No independent labels yet. No inside crops were saved; all 10 sampled inside
quality decisions after live PAD were too bright and clipped.

The [Dec 24 read-only check](jetson/receipts/half-enrollment-20261224.json) froze
29 native encounters (`81` captures: `55` inside, `26` outside; `0` boundary
exclusions) on the running v5 build. Usable pair yield reached `18/19` (`94.74%`)
inside and `9/10` (`90.0%`) outside with `0` `no_usable_crop`. On the full
1,500-capture gallery replay, `v5` and `v7` made identical decisions on Dec 24
(`0` window differences; `v7` differed only on 1 pre-Dec-24 epoch). An
independent blind helper visual audit (`Gemini Helium`) rated `10` good, `16`
usable partial, `3` poor blur/clipped, and `0` off-body crops, with `0`
confirmed wrong joins on Dec 24 and `16/16` cross-camera return encounters
matching single locked profiles; keep `v5` active.

All 17 source gaps across 38 high-rate clips overlapped slow gallery writes
despite zero reported writer drops. Reusing unchanged rankings cut median
routing CPU from 457 to 88 ms in 50 paired offline replays with identical
traces. The cache keeps scores for one replay in memory; it never reuses a
routing decision. A changed gallery row invalidates the naming snapshot even
when the row count and final ID are unchanged. Verify continuity under matched
load; the overlap is not proof of cause and replay timing is not camera throughput.

Retention must preserve earlier reference upgrades, not only final views. Replaying
the first 1,501 distinct crops from the Nov 3 0708-0800 and 0917-1015 backups
at the 1,500 cap, cleanup changed three unresolved epochs into locked matches.
Protecting 15 additional update epochs kept all survivor decisions, references
and 42 locks stable, with the same 1,350 crops remaining. This is a local
counterfactual, not proof that those matches were wrong or that a live run changed.

Run `python -m pipeline.recognition.staged_half_eval --gallery <snapshot> --registry <registry> --aggregate-only`
for counts without identifiers. Add `--candidate pipeline/recognition/staged_half_candidate_v7.json`
for the development comparison.

### Reuse existing recordings first

Replay the [six archived cases](jetson/receipts/half-enrollment-recorded-pairs-20261212.json)
with `python -m pipeline.recognition.recorded_pairs <freeze-dir> <recordings-root> --reference jetson/receipts/half-enrollment-recorded-pairs-20261212.json`.
Omit `--reference` to scan matching runs and nominate cases. The six include
up to 18 simultaneous track boxes, 1,900 sampled decisions and 200 paired choices.
Both changes toward a due, usable image were inside; neither proves another
identity-grade save. Use original crops and vectors for matching. On 69 exact
source frames, video reconstruction alone failed sharpness on eight native passes.
The case list verifies existing files; it neither copies nor pins recordings.

### Next authorized window

1. Run `python -m pipeline.recognition.capture_yield <freeze-dir>` on the sealed
   [freeze packet](pipeline/pipeline.md#candidate-review-and-promotion). It checks
   the full backup digest, excludes epochs crossing either boundary, and counts
   two distinct frames and PNG digests eligible for automatic naming. Dec 10–12:
   outside 58/132 usable pairs (66 raw), inside 39/56 (43 raw). These denominators
   require a retained crop. Compare like-for-like windows, never pool overlaps.
2. Independently label clear physical visits before scoring. Use the full gallery
   and the same pre-window registry for both candidates. In
   `python -m pipeline.recognition.half_lifecycle_review` with both review
   bounds and `--review-partition`,
   put `root:<founding encounter ID>` in `physical_return_visits[].accepted_targets`
   for half profiles. Replay ordinals shifted on 77 unchanged returns between
   v5 and v7. For a witnessed clear return with no save, supply the visit ID,
   accepted targets, `encounter_ids: []`, `no_retained_capture: true` and an
   offset-aware `observed_at` in the window. Misses and new fragments fail reuse;
   uncertain labels stay separate. Do not infer missed visits from absent rows.
   For purity, supply exact `audited_return_encounter_ids` and an explicit
   `wrong_return_encounter_ids` list (empty only after review). Use a separate
   output directory per score. The binomial bound assumes independent trials;
   repeated admissions to one profile do not certify population accuracy.
3. Check the [loaded report](jetson/jetson.md) separately: compare completed
   frames per camera, written vs target recording FPS, drops and unsealed sessions
   under matched load. Verify the actual high-rate review windows on native traffic.

### Evidence & receipts

Full chronological trial logs remain in Git history; reusable measurements are preserved in:

- Daily native reviews: `jetson/receipts/half-enrollment-20261104.json`, `jetson/receipts/half-enrollment-20261105.json`, `jetson/receipts/recording-useful-face-evidence-20261105.json`.
- Lifecycle & safety audits (v2-v4): `jetson/receipts/half-enrollment-full-history-lock-guard-20261103.json`, `jetson/receipts/half-enrollment-v2-lock-risk-audit-20261103.json`, `jetson/receipts/half-enrollment-v3-locked-consensus-20261103.json`, `jetson/receipts/half-enrollment-v3-return-purity-20261103.json`, `jetson/receipts/half-enrollment-v4-provisional-consensus-20261103.json`, `jetson/receipts/half-enrollment-archive-return-purity-20261103.json`, `jetson/receipts/half-enrollment-reviewed-return-purity-20261103.json`, `jetson/receipts/half-enrollment-return-evidence-integrity-20261103.json`.
- Native traffic, convergence & capacity checks: `jetson/receipts/half-enrollment-afternoon-native-20261103.json`, `jetson/receipts/half-enrollment-natural-native-20261103.json`, `jetson/receipts/half-enrollment-incremental-native-20261103-1606.json`, `jetson/receipts/half-enrollment-physical-return-reuse-20261103.json`, `jetson/receipts/half-enrollment-third-visit-convergence-20261103.json`, `jetson/receipts/half-enrollment-retention-continuity-20261103.json`, `jetson/receipts/half-enrollment-context-review-20261103.json`, `jetson/receipts/half-enrollment-controlled-collector-load-20261103.json`, `jetson/receipts/half-enrollment-postchange-capacity-20261103.json`.
- Tracked shadow rule contracts: `pipeline/recognition/staged_half_candidate_v5.json` (active; `v1`–`v4` preserved for provenance).

## Production acceptance after feasibility

- Admin work is check and name; routine group repair fails the goal.
- At least 90% of clear return visits reuse the correct profile; at least 90% of
  people have one pure useful profile by the third clear visit. Count extra
  fragments and missed people. Useful means distinct usable face evidence, not
  three mandatory pose cards or perfect angles.
- Target wrong-person admissions at most 0.1%, with sufficient independent evidence
  and an uncertainty estimate. A small reviewed sample cannot establish that rate.
- Preserve source integrity, bounded retention, recovery, naming continuity and
  loaded camera/recording throughput. Those engineering constraints are currently
  implemented and verified; pseudonymous naming is exercised on the live path.
  Population-level identity accuracy and the later held-out-return acceptance
  remain open until new native evidence exists.

[Pipeline](pipeline/pipeline.md#candidate-review-and-promotion) owns implementation
and the review tools. Historical private evidence stays under its existing
recognition output owner; Git owns retired code and old decision prose.
