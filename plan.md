# Passive enrollment: prove it works or stop

## Goal

Prepare one pure, useful profile per person from normal visits, including people
already enrolled. The admin opens a group, checks its sightings, enters a name
and enrolls it. Routine sorting, joining, moving or deleting faces means failure.
There is no second labeling job in the product.

John visiting on four days should still have one profile. A clearer or useful
new view improves it; a poorer repeat earns no stored image. Ambiguous evidence
must not contaminate another person or spread through a similarity chain.

Use the simplest method that meets this goal. More images, filled view cards,
passing tests, fewer cards or high similarity alone are not success. If practical
capture and matching cannot meet the bar, recommend against production use.

## Current verdict: not production ready

Three reviewed packets contain **870 images**, with 850 person labels,
20 uncertain crops and 90 combined person codes. These inspected packets are
development evidence, not a clean final holdout. Earlier people counts and
conflict reports superseded by human corrections must not drive decisions.

The older 677-source subset gives 319 current profiles or 289 fixed-mean trial
profiles, with no conflicting labels in either. Its crop-pair recall is only
20.54%/21.30%; neither trial earns adoption. October 26 alone gives 97 profiles,
188 labeled crops, five uncertain crops and no conflicting labels, but 23 of its
58 reviewed people span profiles. Its same-label crop-pair recall is 51.84%.
The frozen combined 870-source grouping gives **405 profiles and five profiles
with conflicting submitted person codes**. Exact source values and earlier
capture order are preserved. These require visual reconciliation before they
can be called false merges or label errors; single-day purity does not establish
cross-day purity. `oct26-cross-packet-recheck` under the baseline output owns
the five comparisons (29 crops), work answers and two visit-boundary checks.

The October 27 trace finds 188 encounters with insufficient distinct sources,
89 blocked by fixed-pair similarity and 28 blocked by competition. In 23 of those
28, both leading roots carry the same human identity code. Diagnose acquisition
and fixed-reference coverage before adding another clustering layer. These
counts do not authorize ignoring rivals or forcing uncertain faces into groups.
`pipeline/recognition/output/baseline-20261027` preserves a fresh 1,244-crop snapshot and
520 later crops. October 26's 193 crops (112 encounters) were selected without
labels or similarity scores and are now reviewed; 327 remain outside tuning.
Its 110 source-bound visit rows describe 108 submitted physical visits. Conditional
on those boundaries, grouping joins 24 of 104 same-person return pairs (23.08%).
Two different-visit assignments are only 5–7 source seconds apart across cameras;
the gap nominates a visual check, not an automatic correction. Missing boundaries
remain unresolved. Retained observations do not measure missed visitors or prove
third-visit completion.

The separate historical 1,286-image snapshot has 429 eligible images and 220
usable provisional groups under the corrected policy. Its original audit found
142 of 253 eligible encounters had only one distinct usable source. Report
snapshot and policy scope with counts; never substitute them for live inventory.

Verified progress:

- Confirmed enrollment now tests the same numerical admission function as live
  grouping. Six people and 42 distinct guided source images yield 1,240 eligible
  held-out pair cases: 1,200 correct admissions, 40 abstentions and zero wrong
  admissions. Withholding the query person's reference produces zero false
  admissions in those cases. Ten incoherent query pairs are excluded. The cases
  reuse the same images; they are not independent visits or a production error
  bound. Seven legacy sources without source hashes cannot enter this test.
- Every source must independently favor the same fixed root with the existing
  competitor margin. A reproduced flaw let query-wide minimum scores hide a
  source that favored another root. This correction limits an unsafe admission;
  it does not establish real identity accuracy or solve duplicate fragmentation.
- Each queued crop retains its own PAD verdict and score. Another frame cannot
  lend or revoke approval. Live-approved ready crops win over ambiguous crops.
- Native detail uses observed eyes, not reconstructed alignment eyes. A small
  color-noise check rejects two visibly corrupted previously eligible crops,
  leaving the other 429. Derived measurements refresh from verified saved PNGs;
  source pixels, vectors and clocks remain unchanged.
- Shared-head geometry defers ambiguous sampling before crop, PAD and embedding.
  It does not establish identity or fix body tracking.
- Live and recorded replay share collection and its initial capture schedule.
  Repeats over 690 and 390 unchanged recorded pairs each retained four images;
  no capture-rate gain is claimed. Video is 960x540 at 2/15 FPS, not native detail.
- A broader five-landmark refinement probe found faces in 401 of 431 pre-color-
  check eligible crops. On that identical subset, groups changed 199 to 198,
  clear reference matches stayed at 16, and within-track pairs above 0.5 fell
  from 246 to 235. Another alignment model was not selected.
- The existing private comparison now reuses exact source hashes from ordinary
  reviewed-candidate naming. The separate HTML labeling form was removed.
- Successful naming retains confirmation receipts for the exact reviewed source
  snapshot, beyond the five enrollment representatives. The receipts and release
  are separate: the reviewed snapshot is saved in the existing gallery database
  before cloud publication can outlive the request. Failed publication intents
  remain unknown. Receipts contain no copied names
  or extra embeddings; evaluation resolves the canonical publication session.
  Later unseen images, ordinary deletions and missing canonical bindings cannot
  create identity truth. This improves future evidence; real confirmations remain
  zero until an admin names captured sources through the normal flow.
- The same naming action can confirm an already-enrolled person using an explicit
  source snapshot, without replacing their vectors or uploading another enrollment.
  This lets ordinary review supply labels for known visitors and separate cards;
  entering a duplicate name without the source snapshot still cannot overwrite it.
- Recorded tracks can now carry the collector's own source frame/time, epoch,
  PAD result, measured quality decision and save/skip reason. The existing runtime
  audit deduplicates cached results across sessions in the same engine run.
  Old or unrecorded decisions stay unknown; queued does not prove durable saving.
- The external quality review covers all 499 exact-source crops: 232 usable,
  266 rejected and one uncertain. Independent validation reproduces its report
  and verifies every source PNG and sheet hash. Its 245 gate disagreements are
  244 accepted crops judged rejected and one rejected crop judged usable.
  These calibrated rater judgments support gate diagnosis; they do not verify
  identities, group purity or recognition failures. A temporal sensitivity check
  of existing measurements does not support a blanket sharpness increase:
  40 to 60 removes 89 reviewer-rejected crops and 84 reviewer-usable crops.
  No live cutoff changed. All 57 crops flagged for occlusion pass existing gates;
  those gates do not establish that needed face regions are unobstructed.

Duplicate fragmentation remains unresolved. Removing the overlap veto alone did
not change fixed-pair grouping. Tracker epochs explain only 13 extra historical
eligible encounters, so neither is the established main cause. Recorded native
observations show later usable geometry for 39 historical singleton encounters;
geometry alone does not prove useful pixels, successful PAD or another saved face.
A retry-clock trial requested initial faces once the last saved source's interval
elapsed, rather than letting each rejected recognition reset that wait. Over the
same 390 recorded pairs per variant it retained
four images in both cases. The close-face clip added 12 PAD/quality rejections;
the ordinary clip was unchanged. Its second source arrived 467 ms earlier, with
a stronger pair cosine but a slightly lower best image-selection rank. Keep
that tradeoff visible: no additional encounter became usable in these windows,
and no native recall/capacity gain was established. Do not deploy that scheduling
change from this evidence; no live schedule was changed.
Human labels now establish fragmentation within the reviewed sample. An
optimistic diagnostic supplying reviewed person groups and allowing five selected
reference images correctly matches 112 of 181 multi-source encounters, chooses
a different label for nine and abstains on 60. It excludes each query encounter
from its references but can use later observations; it is not physical-return
validation. Independently reviewed usable crops also leave substantial errors
and abstentions. Reference expansion alone has not earned a runtime change.

## Keep the design small

Reuse YOLO, observed pose, TrackTrack and AdaFace first. Track continuity nominates
a person within a visit; fresh face evidence checks returns and possible swaps.
A tracker ID is not a permanent identity across days. Named enrollment and
attendance remain outside automatic anonymous grouping.

Keep identity admission separate from image retention. Protect references from
one lucky wrong match; added encounters must not grow a transitive reference
chain. Do not weaken matching or raise storage limits merely to shrink the UI.
No mandatory frontal seed or angle hierarchy is selected. Three coarse observed
views summarize coverage; hidden-eye 90-degree profiles are outside the current
alignment contract, and rare poses must not block naming.

Today storage permits five sources per encounter and promotion selects at most
five. **Profile-wide replacement/completion across visits is not implemented.**
Promotion releases confirmed candidate copies; later known-person collection can
create fresh unnamed cards. That pilot behavior is not a finished person lifecycle.
Missing identity labels block reliability claims, not all implementation work.
The next lifecycle decision is how to preserve stable admission evidence while
keeping a bounded set of the best images across visits. A tested shortcut that
used group view scores to skip extras was rejected: it saved 29 of 429 images
but changed seven encounters' memberships and roughly doubled laptop flush time.
Do not trade hidden grouping changes for a smaller gallery.

## Production bar

- Admin work is check and name; routine group repair fails the product goal.
- At least 90% of clear return visits join the correct profile. At least 90% of
  people have one pure, useful partial profile by the third clear visit. Useful
  requires two distinct eligible sources. Count extra fragments and missed visits.
- Target wrong-person admissions at most 0.1%, with adequate independent evidence
  and an uncertainty estimate. Resolve confirmed mixed groups and wrong locked
  identities before promotion. These are acceptance targets, not runtime knobs
  or measured results already achieved.
- Preserve image integrity, bounded storage, recovery, source-backed naming and
  loaded capture/recording together. The historical 40-write/s synthetic overload
  still misses recording cadence; quiet health is not loaded capacity.

## Next decisions and evidence limits

1. Preserve automatic results before naming or repairs. Keep human crop labels
   separate from normal naming confirmations; both bind exact source hashes.
   Partial confirmations remain unknown, and conflicting names do not become
   truth. The cross-packet and source-continuity tasks are complete; neither
   established a wrong-person group in the old subset. October 26 is reviewed;
   reconcile the five cross-day label conflicts and two visit-boundary nominations
   using the prepared targeted packet, keeping the later reserve outside tuning.
   Capture epochs do not supply physical visit boundaries.
   Evaluation is agent-owned. Do not add a human-labeling workflow unless
   explicitly requested. Existing trusted encounter/visit labels
   must bind every reviewed source hash; missing hashes or later source changes
   reject the audit rather than extending truth to unseen pixels.
   The user requested human-supplied label entry. `label_audit` prepares exact
   PNG review packets, imports attested decisions and scores source-bound group
   and crop-pair errors. All three canonical packets have no pending crops; only
   targeted reconciliation work copies are pending. Identity judgments
   remain human-owned, and crop labels do not supply physical visit boundaries.
2. Score confirmed mixed groups and duplicate fragments, then diagnose return
   failures on the same frozen inputs. Existing trusted visit-label JSONL can
   score chronological returns, but source naming alone does not supply physical
   visit labels or missed-visitor coverage. Do not turn zero labels into zero errors.
3. Integrate only changes that improve the capture/matching tradeoff. Use existing
   sources first. New data must answer a stated gap; more unlabelled days alone
   cannot establish reliability. Keep capture, save/replace, return grouping and
   post-naming behavior as explicit unfinished work. Evaluate the smallest
   separation of admission evidence and image retention before adding a new
   store or lifecycle layer. If the minimal method cannot earn the bar, report
   that limit; do not call the feature complete or imply that only waiting remains.

Agents own code, numerical comparison, replay, quality inspection and reports.
An LLM cannot supply facial same-person/different-person identity labels by visual
inspection; another vision agent does not remove that limit. Recognizer agreement
with its own references is a diagnostic proxy, not independent truth. Do not
invent labels or claim production accuracy from self-agreement.

[Pipeline](pipeline/pipeline.md#candidate-review-and-promotion) owns implementation,
[the receipt](jetson/receipts/face-capture-quality-20261016.json) owns measured
checks, and private snapshots/results stay in the recognition owner's `output/`.
