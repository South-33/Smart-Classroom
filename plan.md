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

This state model is now implemented as durable frozen-v4 anonymous lifecycle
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

Frozen v4 now persists stable anonymous half identities, competes them with full
enrollments in one identity space, protects state-defining evidence from
retention, and supports source-exact admin naming into the existing full-enrollment
owner. A registry change invalidates and rebuilds anonymous state, so the named
full identity supersedes its old half profile. Half IDs are not written to
attendance or projected onto live tracks as a second recognition result; tracker
continuity remains tracker-local while v4 identity remains encounter-evidence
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
correlated. The pseudonymous `ID002` promotion still has no later ordinary known
recognition or attendance event, so held-out full-enrollment continuity remains
open. Future native traffic is still required for both held-out continuity and a
population error bound, but return-reuse acceptance is also open again until a
safe acquisition change is justified and verified on new native evidence. Do not
substitute replay, synthetic visitors or pair-count inflation for that evidence.
The current daily receipts are `jetson/receipts/half-enrollment-20261104.json` and
`jetson/receipts/half-enrollment-20261105.json`. The investigation history below
is chronological; earlier pilot and shadow descriptions are retained as historical
evidence, not current behavior.

Before lifecycle integration, the pilot collected anonymous evidence even for
known people, grouped encounters against fixed original references, and did not
maintain cross-visit automatic identity state. Naming could release candidate
evidence and a later known-person capture could create another anonymous card.
That behavior did not satisfy the required lifecycle.

After the disk loss, the original 252 native crops, batch order and enrollment
registry were reconstructed from hash-verified surviving sources. Exported reviewer
scripts recovered the initial 252-crop answers byte for byte against their recorded
SHA-256. Applying the recorded corrections restored the final decisions below;
the 98 completed comparison relations also reproduce their historical outcomes.
`restoration.json`, `recovered-answer-corrections.json` and
`current-visual-assessment.json` under
`pipeline/recognition/output/half-enrollment-20261028` record the recovery.
The current assessment is regenerated, not the original report bytes; reports for
the retired trial variants remain missing. Regenerated context covers 190 crops,
with 62 missing source recordings. It has no new review attestation. Preserve the
original response and correction provenance rather than requesting another full review.

The restored 252-crop audit has 240 resolved person rows, 12 unknown identities
and 64 person codes. Quality remains 195 usable, 45 reject and 12 uncertain.
Direct user identification corrected the earlier R01 reference assignments:
14 of 19 currently labeled enrolled-person crops route to the correct full
identity, five create half-enrolled duplicates, and none route to a wrong full
identity in that set. The previous wrong-full-routing conclusion was a label
error and is superseded. Counts are not a population-accuracy certificate.

The user confirms R04 as different people, which the frozen candidate joins.
The user leans different for R05 after wider context; the matcher separates
those crops. Its earlier same-person split finding is superseded. Keep the
explicit pair decision while leaving the second crop's full-gallery identity
unknown. Other global identity labels remain provisional. Preserve original
responses and apply only supported crop corrections; similarity cannot replace
human truth. `current-visual-assessment.json` under
`pipeline/recognition/output/half-enrollment-20261028` owns the current result.

The offline chronological candidate still competes full and bounded half
references together, using the existing 0.50 cosine floor, 0.06 margin, five
half representatives and provisional norm floor 20. Full templates stay fixed.
Do not deploy it: R04 is a supported wrong-person admission. The earlier
five-point and alternative-descriptor probes were targeted diagnostics, not
production model selection; their conclusions must follow the corrected labels.

The simple replay probes remain unaccepted. Averaging three photos or fixing
the creation reference still joins R04. Frontal-weighted matching with a frontal
seed and raised quality floors keeps 84 of 195 usable sources and excludes 43
of 45 rejected sources, but still joins R04. A 0.80 half-match floor defers 102
usable sources. Private receipts `admission-rule-comparison.json` and
`simple-loop-comparison.json` preserve the diagnostics; they are not calibrated
settings or native capture-recall measurements. Trial code was removed.

The six focused comparisons are complete. Seven crop labels were corrected;
whole person codes and crop-quality verdicts were not merged or replaced. C06
confirms another wrong-person join. `recovered-answer-corrections.json` owns
the restored source-specific changes; `reconstructed-pair-replay.json` reproduces
the baseline and candidate comparison outcomes. Other trial numbers below remain
recorded history. Do not request another full
review to replace these decisions.

A user-authorized model-assisted recheck has now reviewed all 252 historical
crops again as complete identity clusters, chronological encounters, uncertain
sources, the highest cross-label similarities and the lowest same-label
similarities. It found three clear duplicate person codes: P071 is P017, P052 is
P042, and P055 is P004. No clear mixed-person label was found. The resulting
development truth has 240 person crops across 61 person codes and keeps all 12
uncertain identities unresolved. The original human response remains unchanged;
`model-full-review/model-assisted-corrected-answers.json` records only these
three model-assisted merges and is not independent human attestation.

A new frontal-first probe uses a fixed initial frontal reference and stricter
side admission. It avoids wrong joins in the reviewed relations but accepts only
75 of 195 usable sources and represents 36 of 64 provisional codes. Raising its
quality floors reduces that to 45 usable sources. This is not an accepted match
policy. The pair diagnosis supports frontal preference, but its small correlated
sample cannot establish calibrated accuracy. `frontal-anchor-comparison.json`
and `adjudicated-score-separability.json` preserve the limits.

The acquisition follow-up is now available. A frozen November 2, 14:00-16:00
sample under `pipeline/recognition/output/half-enrollment-20261102-1400-1600`
contains 42 final native captures from 25 tracker encounters, with 18 from camera
A and 24 from camera B. All 42 retain same-exposure scene context. Live telemetry
covering the full window kept both camera signals usable in all 720 samples and
about 30 processed FPS per camera. The collector accepted 44 captures and made
two replacements, with no capacity drops. Its 452 quality rejections and 995 PAD
rejections are repeated opportunities, not people, so person-level capture recall
remains unknown.

An assistant model-assisted visual diagnostic on that frozen packet, explicitly
not human-attested ground truth, resolves 16 visual identities. It rates 41 crops
usable and one uncertain. Ten of the 16 people have at least one center-view crop;
six are side-only. The frontal-priority queue change therefore leaves useful
native evidence, but this sample does not support mandatory frontal creation.
Rejecting side-only people would discard too much observed coverage.

On the same diagnostic labels, the current automatic anonymous grouping has no
visually mixed profile but fragments five visual identities. The existing simple
full-plus-half chronological replay also has no visually mixed group or visually
wrong full-identity route in this sample, reduces the fragmented identities to
one, and routes 10 of 13 crops belonging to three visually matched full identities
to the correct full profile. The other three P005 crops stay unresolved rather
than creating a duplicate. These are useful diagnostics, not an accuracy claim.
They do not supersede the supported R04 and C06 wrong-person joins in the restored
human evidence, so the replay remains disqualified for deployment.

The historical failures also rule out another threshold sweep as the next step.
R04 different-person center-to-side cosine scores reach about 0.75-0.78, while
C06 different-person side-to-side scores are about 0.53-0.56. A side threshold
high enough to block R04 reproduces the previously measured coverage collapse.
Do not tune another AdaFace threshold against the new model-assisted sample.

One alternative embedding representation was then tested on the exact same
saved 112x112 aligned crops, without redetection or realignment. The offline
InsightFace `buffalo_l` ArcFace R50 representation lowers C06 different-person
similarities from about 0.53-0.56 to about 0.40 and R04 different-person
similarities from about 0.65-0.78 to about 0.60-0.71 while keeping the within-R04
same-person pairs around 0.86-0.91. A fixed reuse-first replay uses one state
rule: new half identities require three mutually consistent captures; once a
profile exists, one clear crop may reuse it; ambiguous evidence stays unresolved.
At its zero-wrong historical operating point it establishes 17 of 60 reviewed
people, reuses the correct profile on 27 of 31 later reviewed encounters, creates
no duplicate return IDs and makes no wrong-person join. Applied unchanged to the
November 2 diagnostic sample, it establishes 4 of 16 visual identities and reuses
the one later eligible return correctly, again without a wrong join or duplicate.
This is useful feasibility evidence, not an accepted model or accuracy claim.

The low establishment coverage exposed a simpler acquisition defect. The live
collector allowed up to five captures and already stopped when center, left and
right useful views were complete, but its request policy stopped asking after
only two eligible captures. In the frozen historical data only 27 of 139 tracker
encounters contain three selected captures; in the November 2 sample only four
of 25 do. The collector now keeps requesting at the existing bounded cadence
until useful center/left/right coverage is complete or the per-encounter cap is
reached. Quality, PAD, tracker association, the first-two-face consistency guard,
and the stored 112x112 crop contract are unchanged. This directly supports a
small multi-capture creation bundle without adding another matcher rule.

The four-state lifecycle has now been tested as a research model without adding
production state. The replay starts with the six real full enrollments and mirrors
the production matcher by using only each current enrollment's four derived
templates. Tracker continuity may supply one encounter's correlated evidence,
but cannot lock an identity. The simplest clean candidate is:

- retain low-quality or ambiguous crops as review evidence, but use only AdaFace
  observations with embedding norm at least 20 as permanent identity evidence;
- require at least two internally consistent identity-grade crops to create one
  provisional half profile;
- reuse an existing full or half profile only on a strong, well-separated match;
- create a new half profile only when the best existing identity score is clearly
  low; the region between clear match and clear novelty stays unresolved;
- lock a provisional half profile only after a later independent clear match;
- keep the provisional identity references frozen during feasibility. Quality
  based replacement has not produced a meaningful accuracy gain yet.

This design is supported by failure analysis rather than a single tuned point.
P021 is visually the same person across four reviewed encounters, but its last
two close oblique crops have AdaFace norms about 13.2 and 15.6 and score only
about 0.08-0.11 against earlier visits. ArcFace also collapses on those crops.
Earlier useful P021 sources have norms around 21-23. A norm-20 identity-evidence
gate removes that duplicate without inventing a pose penalty. The gate does not
delete the images or declare them different people.

There is no single safe score that means "new person." In the historical full
gallery, one true enrolled person's first usable multi-crop encounter scores only
about 0.315 against the correct full identity, while a genuinely unknown person
can score about 0.399 against a full identity. In the November 2 packet, a true
full return can score about 0.357 while an unknown reaches about 0.335. Max,
centroid, median-support and top-two template aggregation did not create a robust
global boundary. Open-set novelty therefore stays a separate conservative gate
instead of being inferred by inverting the ordinary match threshold.

A nearby-grid robustness check used exact production full templates, the norm-20
identity gate, two-crop provisional creation and later-encounter locking. Seventy
two of 150 nearby match/novelty/margin/reference-update combinations produced no
reviewed mixed profile, wrong-person return or duplicate person on both the
historical development set and the November 2 diagnostic set. A representative
middle setting (match 0.64, novelty ceiling 0.28, margin 0.06, frozen provisional
references) establishes about 39% of reviewed unknown people in each frozen set.
It reuses about 66-67% of established-person returns and leaves the remaining
returns unresolved; it produces no reviewed wrong join or duplicate in either
set. These percentages are small correlated research samples, not calibrated
population rates or accepted production thresholds.

The dominant limit at that safe point is evidence supply. Twenty one of 56
historical unknown people never have two norm-qualified crops in any retained
encounter; seven of 13 November 2 unknown people have the same limitation.
Historical unresolved decisions are dominated by insufficient creation evidence
(49), then identity gray-zone cases (25), internal inconsistency (6) and no
identity-grade crop (4). November 2 has nine insufficient-creation cases, three
no-crop cases and two gray-zone cases. This is why the capture-request change is
the next measurement rather than another matcher threshold or another embedding
model.

Requiring two or three identity-grade crops on the later locking encounter fixes
no reviewed error in these sets and sharply lowers lock coverage. One later
identity-grade crop is therefore the smaller research hypothesis for locking,
provided it is a strong, well-separated match to an already established profile.
Do not persist the locked state until a later occupied sample validates that
behavior.

The stronger result is asymmetric rather than another global threshold. If one
historical encounter already owns at least three useful AdaFace captures with
embedding norm at least 20, later visits separate much better from other people.
After replaying the collector's first-two-seed consistency rule at a 0.60
within-encounter floor, 25 of 26 historical three-strong reference encounters
remain available. Against those references, a frozen 0.40 cosine check on a
later independent visit accepts 38 of 42 reviewed same-person returns with at
least one identity-grade crop and 15 of 15 with at least two, while admitting
none of 1,796 or 787 reviewed different-person comparisons respectively. The
November 2 packet has only four such reference encounters; its one available
same-person return scores about 0.72 and all 50 different-person comparisons
stay below 0.40. This is promising feasibility evidence, not calibration:
38/42 has a 95% exact binomial interval of roughly 77%-97%, and 15/15 still has
a lower 95% bound of only about 78%.

This three-strong-reference regime favors the current AdaFace representation
over the offline ArcFace comparison. On the historical set, AdaFace preserves
all 18 same-person comparisons where both a three-strong reference and at least
two later strong query crops exist while separating all 834 different-person
comparisons. The equivalent ArcFace test retains fewer same-person returns at a
zero-observed-false-join operating point. Do not replace AdaFace from the
current evidence.

The reference-count comparison clarifies what the third strong capture is doing.
Across the full historical population, one- and two-strong reference encounters
still contain hard impostor comparisons at the fixed 0.40 return threshold;
two-strong references admit 8 of 4,354 reviewed different-person comparisons
when the later query has at least one strong crop. Three-strong reference
encounters admit zero of 1,796. But if the population is held fixed to the same
25 encounters that already have three strong captures, scoring with only the
first reference crop, the first two, or all three gives the same 38 of 42
same-person accepts and zero different-person accepts. The extra references
raise same-person similarity margins but do not change the fixed-threshold
decisions in this sample. Treat "three strong" primarily as evidence that the
encounter produced a mature reference opportunity, not as a requirement for a
three-vector voting rule. Four-strong evidence is too sparse here to justify a
four-crop requirement. `reference-count-comparison.json` and
`three-strong-reference-contribution.json` freeze these checks.

No simple two-crop shortcut recovers that maturity signal. The five historical
two-strong references that produce at least one different-person score above
0.40 are not visibly weak by runtime metrics: their first-two cosine agreement is
about 0.70-0.89, their minimum AdaFace norm is about 21.2-25.5, and their minimum
capture-quality score is about 0.77-0.85. Three of the five are the intuitive
center-plus-left pair; the others are same-side pairs, and the same view
combinations are common among safe references. Their source-time separation is
about 0.37-0.67 seconds, also inside the ordinary safe range. Pair similarity,
embedding norm, image quality, view diversity and timing therefore do not provide
a clean two-crop maturity certificate in this evidence. Do not replace the third
strong-capture condition with a tuned composite quality score. The per-reference
receipt is `two-strong-reference-risk.json`.

A staged two-crop provisional profile is a useful fallback hypothesis, but not a
replacement for richer acquisition. Under the same 0.60 chronological
contamination guard, norm-20 evidence floor, 0.64 provisional match and 0.40
mature-profile return threshold, allowing two strong captures to create a
provisional card establishes 24 reviewed historical people versus 11 when
creation waits for three. When every retained crop is routed before truth is
applied, the two-crop rule creates 25 automatic historical half profiles: 24
carry reviewed person evidence and one remains unreviewed. Both variants have no
reviewed mixed or duplicate profiles in this replay. Return reuse is similar:
37/54 (68.5%) for staged creation versus 29/41
(70.7%) for three-only creation. Across the two November 2 diagnostic windows,
the staged rule establishes 6 profiles versus 4 and reuses 9/13 returns versus
8/11. Critically, the staged rule produces the same number of locked profiles as
the three-only rule in both samples: 8 historical and 1 on November 2. Two-crop
creation therefore improves early card availability, but does not solve the
automatic locked-identity coverage limit. A two-crop provisional profile stays
on the strict threshold; it may enter the relaxed regime only after a later
strictly matched encounter itself supplies a clean three-strong reference bundle,
or after an already mature three-strong profile receives an independent clear
return. Keep this as research until native post-change evidence tests the 0.60
guard and the new request policy. `staged-lifecycle-comparison.json` freezes the
original comparison. Its truth-filtered automatic-profile count is superseded by
`model-full-review/frozen-staged-candidate-v1-routing-correction.json`; the
reviewed return metrics are unchanged.

The proposed 0.60 within-encounter value has a narrower role. The production
collector currently uses the 0.50 profile floor for both anonymous grouping and
track-epoch contamination checks. Replaying only the latter check at 0.60
rejects the known mixed P009/P027 tracker encounter, keeps at least two sources
in 65 of 68 reviewed pure historical multi-capture encounters, preserves 25 of
26 historical three-strong references, and rejects none of the 11 multi-capture
encounters in the November 2 packet. It is not proof of identity: 15
cross-encounter strong-crop pairs from reviewed different people still exceed
0.60, including the R04 hard negative. Treat 0.60 only as a candidate
same-track identity-evidence guard. It does not need to replace the deployed
0.50 capture-admission floor: retain the source evidence first, then let profile
formation ignore a crop that does not meet the stricter identity-evidence
consistency check. In the staged replay, applying that separation reduces
historical provisional establishment only from 25 to 24 while removing the two
mixed-profile outcomes seen when all stored strong crops are trusted. This keeps
capture recall and identity purity as separate responsibilities. Do not use
three correlated crops from one tracker epoch alone to enter the locked state;
locking still requires a later independent visit.

The old November 2 collector also had concrete retry opportunities after the
second saved capture. All seven encounters that stopped with exactly two retained
captures stayed tracked for at least about 1.47 seconds afterward, leaving at
least four nominal 0.35-second retry intervals. Six of the seven already held
two norm-20 AdaFace crops. More importantly, six of seven sidecar histories show
a distinct later source face that was PAD-live and image-quality eligible but
was rejected by the normal rate gate; the seventh shows a later PAD-live source
rejected for brightness. After those immediate results, face-check counts stop
or nearly stop while the same tracks remain observable. This is the expected
signature of the old stop-after-two request policy suppressing later retry work.
`post-second-retry-evidence.json` in the November 2 packet freezes the per-track
receipt. It still does not prove that a later retry would produce a third
identity-grade crop because the sidecars do not retain the future native aligned
face or embedding. It does make native post-change acquisition measurement more
valuable than another matcher or representation sweep.

The separate November 2 16:00-17:10 packet shows a different limit and prevents
over-attributing the evidence gap to the stop-after-two request bug. Its three
two-capture encounters all already contain two norm-20 crops whose own PAD live
scores exceed 0.95, and all three tracks continue to receive face work after the
second saved capture. Across seven distinct later source attempts, however, PAD
classifies every attempt as ambiguous. Three later attempts have live scores at
or above 0.92 but below the production 0.95 live floor; several others are
clearly weak and very blurred. `post-second-pad-evidence.json` in that packet
freezes the attempt-local PAD scores and source bindings. This means request
continuation is necessary but may not be sufficient to produce a third strong
reference on every visit.

Do not treat camera exposure or the current image-quality floors as the next
identity bottleneck from these packets. In the 14:00-16:00 frozen sample, 23 of
24 retained camera-B crops and 15 of 18 retained camera-A crops are already
quality-eligible AdaFace norm-20 evidence; all 18 retained crops in the later
16:00-17:10 packet are norm-20. Camera B has many cumulative rejected attempts,
including blur, low light, small faces and clipped lighting, but the retained
identity evidence itself is usually strong. That pattern supports more retry
opportunities rather than looser image-quality gates or an exposure change.
Revisit camera tuning only if the post-request-change native sample still fails
to accumulate strong crops and its rejection evidence points to a specific
camera failure.

Do not relax PAD inside half enrollment to recover those attempts. The candidate
gallery has required an explicitly `live` PAD result since its original
reviewable-face implementation. Ordinary recognition is less strict: an
ambiguous MiniFAS result is non-spoof and may still proceed to AdaFace, while the
candidate gallery refuses to persist that crop as long-lived identity evidence.
Keep that stricter evidence rule for now.

The PAD threshold provenance does not justify retuning it from ordinary campus
traffic. The original MiniFAS production work required exact-camera attack
evidence before enforcement. Enforcement was later promoted after 208
exact-camera *live* shadow checks produced zero suspicious/spoof outcomes; the
highest observed attack-class score was 0.994 against the 0.995 spoof threshold.
The promotion note explicitly said this supported false-reject safety on the
observed live traffic but did not establish phone-replay coverage. The earlier
labeled local fixture manifest contained only 20 examples, 13 live and 7 spoof,
with 18 captured by a laptop webcam; its strong threshold-sweep results were
documented as in-sample ceilings that could overfit. The current half-enrollment
packets contain real-person traffic but no independent presentation-attack
truth. Therefore neither 0.95 nor a lower value is currently a held-out
exact-camera attack calibration. Do not lower the 0.95 live threshold, inherit
liveness from earlier crops, or add an enrollment-only bypass. If the native
post-request-change sample still shows PAD ambiguity as a dominant cause of
missing identity evidence, open a separate current-camera live/spoof calibration
experiment. `half-enrollment-20261102-1600-1710/pad-threshold-provenance.json`
freezes this history without restoring the old private fixture media.

Before the next occupied sample, the existing `face_capture` sidecar was extended
with diagnostic-only `seed_reference_count` and `seed_similarity_min`. The
value compares every already-embedded observation, including a PAD-ambiguous
one, with the exact first two immutable encounter seeds already owned by the
candidate store. It does not alter capture admission, persist rejected pixels or
vectors, or relax PAD. This lets the next native sample distinguish a PAD
false-reject candidate that still agrees with both live seeds from unrelated or
unstable face evidence without adding a second behavior change.
The instrumentation is deployed engine-only at commit `0e442249`. Full local
verification passes, including 298 recognition and 197 recording tests. Jetson
payload alignment is 654/654 and the post-warmup health probe passes at 30
processed FPS on both cameras with the recorder in background mode. The first
health probe during restart was intentionally not accepted because telemetry
still reported `engine_state=starting`.
The existing read-only `pilot_gallery_eval runtime` report now consumes these
fields directly. It deduplicates recorded source attempts and reports seed-count
distribution, minimum seed-similarity quantiles and the PAD-rejected/two-seed
subset. Missing diagnostics in pre-deployment sidecars remain missing rather than
being reconstructed, and no candidate label is exposed.

Do not turn three strong captures into three mandatory pose cards. Only three
of the 25 historical three-strong reference encounters contain center, left and
right views, while eight contain a single view class. At the same frozen 0.40
later-visit check, single-view references accept 7 of 8 reviewed same-person
comparisons with zero of 588 different-person admissions; multi-view references
accept 31 of 34 with zero of 1,208 different-person admissions. The sample is
too small to rank pose strategies, but it does reject mandatory three-view
completion as an identity requirement. Prefer useful view diversity for
reference replacement without blocking a strong same-view template.

The weak full-enrollment cases are also not fixed by exposing more of the
guided enrollment references. Production intentionally matches the four derived
pose/global templates while retaining the raw guided sources for audit. A
source-only and source-plus-template replay leaves the same P003 failure and
slightly raises some unknown-person scores. Direct visual recheck confirms that
the recovered P003 enrollment portrait and its weak passive encounters are the
same pseudonymous person, so this is a real representation/domain failure rather
than a binding error. Keep the current derived-template matcher.

Do not lower the full-enrollment match floor to bootstrap those weak returns.
At cosine 0.30 with the existing 0.06 rival margin, 10 of 125 historical
unknown-person encounters and 4 of 17 November 2 unknown-person encounters
would be accepted as one of the full identities. Raising that floor to 0.40
removes those observed impostor admissions but still misses the weak P003/P005
returns. This confirms that "did not match a full identity" cannot safely mean
"new person." The unresolved region is necessary.

Keep the deployed 0.50 within-encounter floor unchanged until the first native
post-request-change sample is frozen. That preserves one-variable attribution
for the acquisition experiment.

A later representation check deliberately stopped after two targeted alternatives.
The plain CVLFace AdaFace ViT-base WebFace4M checkpoint was run on the exact saved
112x112 crops with its published RGB normalization and no redetection or
realignment. A broad all-ViT lifecycle sweep performed poorly because it also
changed within-track consistency, profile creation and return matching together;
it is not a clean basis for choosing the representation.

A source-equivalent follow-up therefore holds all AdaFace evidence selection
fixed and changes only the cross-encounter identity score. The same 25 historical
three-strong reference encounters then give the ViT representation 42 of 42
reviewed same-person returns above a frozen development threshold of 0.50, with
zero of 1,796 reviewed different-person comparisons above that threshold. The
current AdaFace check at 0.40 accepts 38 of 42 with zero of 1,796 different-person
admissions. This is a real historical representation gain, but all four recovered
ViT cases have only one later identity-grade crop. When the later encounter has
at least two strong crops, AdaFace is already 15 of 15 with zero of 787 reviewed
different-person admissions, and ViT is also 15 of 15.

The later diagnostic packets do not show incremental ViT value. In the November
2 14:00-16:00 packet, both AdaFace 0.40 and the frozen ViT 0.50 check accept the
one available same-person return and no different-person comparison. Using only
those earlier three-strong references against the separate 16:00-17:10 packet,
both representations make two correct return decisions, no wrong-person
admission and leave the same 11 unrelated or unsupported encounters unresolved.
The model is about 115 million parameters and would add another production
representation for no observed holdout recovery. Do not add it now. The result
instead strengthens the acquisition hypothesis: extra native identity-grade
query crops are higher leverage than a second encoder. The research-only receipt
is `model-full-review/cvlface-vit-targeted-comparison.json`.

The stronger CVLFace KPRPE model is not a valid frozen-data comparison. It expects
five keypoints in the coordinate system of the model input. The candidate gallery
stores an already aligned 112x112 face while retaining source-frame pose
landmarks. Passing source-frame coordinates to the aligned image would be wrong;
transforming them into the aligned crop would make them nearly canonical and
remove the pose information KPRPE is intended to use. Do not fabricate this
experiment from mismatched coordinates.

Tracker association diagnostics expose a useful but currently under-supported
safety hypothesis. In the one reviewed mixed tracker encounter, the first accepted
person crop has association margin about 0.97 while the second-person crop that
reuses the same track ID is admitted around 0.49. A hypothetical 0.50 association
margin gate rejects that bad admission. Admission-time diagnostics could be
recovered for 120 of 240 historical reviewed person crops; the same gate would
also reject three pure crops in that covered subset. Only 18 of 42 November 2
admissions could be reconstructed exactly and those fresh records do not retain
usable numeric margins. This is not enough evidence to add another live gate.
Recheck association margin on the first native post-request-change sample instead.

Recorded-video replay cannot substitute for that native acquisition measurement.
An eight-session November 2 replay covering 996 paired recorded frames restored
services correctly but retained zero candidate faces because the archive is
960x540 at 2/15 FPS rather than the original 1080p 30-FPS sensor input. Preserve
that negative result: the recording archive can locate activity and diagnose
runtime behavior, but it cannot prove the changed native face collector would
capture more identity-grade evidence.

Do not change the deployed 0.50 capture-admission floor before the next native
sample. The next replay may apply the already-declared 0.60 chronological
same-track check only when selecting retained crops as identity evidence. Keep
that value named and measured separately from every cross-profile match threshold.

Capture now retains one same-exposure scene overview shared by faces from a
source frame. It reuses the prepared detector image, copies it once when faces
enter the bounded queue, and JPEG-encodes it on the existing gallery writer.
Scene bytes are stored once per camera/run/frame and released with the last
retained capture. Exact native face pixels are unchanged. Review preparation
extracts the person view from that saved scene and freezes source bindings.
Recorded video adds motion/context without replacing exact capture evidence;
nearby exposures and body boxes remain explicit hints. Older crops still depend
on whatever recordings survive; missing original frames cannot be reconstructed.

The capture-request change is deployed engine-only. Focused recognition tests
pass 86/86; the Jetson engine-only deploy compiled the changed source, preserved
the recorder process, and full health recovered at 30 processed FPS per camera
with the recorder at background 2 FPS. The immediate post-deploy commit-alignment
check is intentionally one file short because the source change is not yet in a
checkpoint commit. Quiet health does not establish loaded capacity.

The capture-request change is checkpointed at commit `09168937`. Deployment
alignment now passes at that commit with 654/654 payload files and live health
still passes at 30 processed FPS per camera. The retained gallery still has no
post-change accepted capture: its newest retained capture is from 17:08 local,
before the later policy deployment. Do not infer an acquisition gain from the
existing gallery.

A later audit of saved recording metadata found one short post-deployment person
visit that the retained gallery alone hid. Across 190 background sessions from
the 20:17 engine-run transition onward, only `20261102_212312_49c8cc43` contains
a person track. The saved outside-camera frame visibly confirms a real person,
and four 2 FPS metadata samples follow the same track while `face_checks` rises
4 -> 9 -> 15 -> 21. The observed capture attempts alternate between PAD
ambiguity (live scores about 0.91 and 0.82) and PAD-live quality rejection for
low light / uncertain landmarks, with color noise in one sample. A maintained
`freeze_half_sample` window for 21:23:00-21:24:30 contains zero captures, zero
encounters and zero candidate scene frames. The durable receipt is
`half-enrollment-20261102-2123-2124/post-change-acquisition-evidence.json`.
This proves occupied post-change face work occurred and that retries continued,
but it does not test the specific continue-after-two-good-captures change because
the visit produced no accepted capture at all. Do not lower PAD or quality gates
from this single nighttime visit. The same four outside samples record firmware
low-light readbacks at gain 16000 / shutter 180 throughout while face luma falls
from about 83 to 29. Current recording telemetry uses firmware readbacks in this
mode, and the camera owner already rejected longer shutter as a general moving-face
quality fix. Do not reopen exposure cadence or shutter limits from this visit.

Two standard full-device runs on the exact same post-change source/scenario now
bound the broad capacity question. They measure 29.11/22.96 and 28.78/23.47
busy/overload FPS per camera; the October 30 baseline is 28.85/23.22. Both runs
complete all 176 enrollment images with zero recording drops. This is enough to
stop treating general appliance capacity as the next half-enrollment blocker.
The repeat still retained zero candidate captures, so it does not answer the
native accepted-evidence or return-reuse question. See
`jetson/receipts/half-enrollment-postchange-capacity-20261103.json`.

A controlled full-device collector qualification now closes the narrower
mechanics question too. It keeps real MiniFAS, AdaFace, scheduling, quality,
persistence, enrollment and recording work, while replacing only synthetic PAD
and identity meaning so the benchmark faces can enter the unchanged collector.
The isolated gallery retained 194 captures across 134 encounters; 23 encounters
accepted a third source after the first two immutable seeds. All 176 enrollment
images still completed with zero recording drops. This proves that the deployed
collector can continue after two accepted sources and persist that work under
load. It does not prove natural capture coverage or identity accuracy because
the stress faces and semantic labels are synthetic. See
`jetson/receipts/half-enrollment-controlled-collector-load-20261103.json`.

An off-path Jetson video replay over eight frozen November 2 windows was also
run against the new collector. It retained zero candidate faces. This is not a
negative result for the live policy: the replay source is recorded 960x540 video
at 2 or 15 FPS, not the original 30 FPS native camera input, and therefore cannot
reconstruct the native face detail required by the passive capture gates. Its
own benchmark receipt records that limitation. Keep this replay only as evidence
that downsampled/low-rate recording cannot answer the capture-coverage question;
do not use it to tune or reject the live collector.

The predeclared native test now has a useful natural sample. The maintained
freeze for 09:55-12:16 on November 3 contains 49 accepted native crops across
23 encounters, with 10 encounters reaching three or four saved sources. After
the frozen quality, norm-20 and 0.60 chronological consistency checks, 14
encounters retain at least two identity-evidence crops and 9 retain at least
three; 10 of the 12 saved sources after an encounter's first two crops remain
strong evidence. The older November 2 16:00-17:10 packet had only 3 of 13
encounters reach two strong crops and 1 reach three. The windows are not a
controlled rate comparison, but natural traffic now demonstrates the exact
post-second acquisition behavior that had been missing.

The full-history v2 replay through that window routes all 1,405 retained
captures before any review. Twelve of the 23 morning encounters clearly reuse
six pre-existing half profiles whose frozen references come from October 20,
October 21 or October 31; eleven routes target locked profiles and one targets a
provisional profile. Two encounters create new provisional profiles and nine
remain unresolved. All six full enrollments still compete in the same identity
space; two morning observations land in the full-identity gray zone and remain
unresolved instead of creating novelty.

A post-routing model-assisted visual audit of the six reused profiles finds all
12 resolved cross-day returns visually consistent and no obvious wrong-person
join. One additional apparent return to `half:0032` is left unresolved at about
0.598 versus the v2 locked threshold of 0.64; later same-morning evidence for
that person clears the locked threshold. On this small audited subset that is
12 resolved correct apparent returns out of 13 (92.3%). The only high-similarity
unjoined strong encounter pair is this same near miss; after it, the highest
unjoined pair is about 0.275, below the 0.28 novelty ceiling. Do not lower the
locked threshold to recover one miss: unresolved evidence is the intended safe
failure mode, and the sample is too small and non-human-attested to justify
threshold tuning. See
`jetson/receipts/half-enrollment-natural-native-20261103.json`.

A second independent natural window from 12:16-14:21 on November 3 adds 23
accepted crops across 14 encounters. Four encounters retain at least two strong
consistent crops and two retain at least three. Replaying the full 1,428-capture
history keeps all six full identities in competition and produces 88 half
profiles, 37 locked. In the new window, three encounters clearly reuse existing
half profiles, one creates a new mature three-crop profile, and ten stay
unresolved. Source-bound assistant review finds all three resolved reuses
visually consistent and no observed wrong join. Two additional observations are
high-confidence same-person returns to locked `half:0013` but remain unresolved
at about 0.626 and 0.481; a later observation in the same sequence clears the
locked threshold at about 0.796. The remaining gray-zone cases stay uncertain.
This is the desired purity-first failure mode, not evidence to lower 0.64:
reviewed different-person profile pairs elsewhere reach about 0.633. See
`jetson/receipts/half-enrollment-afternoon-native-20261103.json`.

The weakest v2 lock boundary has also been stress-checked across the retained
history instead of only the morning returns. Every one of the 14 lock events
below 0.70 was inspected after routing using the exact frozen references and a
native representative from every admitted encounter. No obvious mixed-person
profile was found, including the lowest 0.462 mature-profile confirmation and
the audited profiles that later accumulated 12 or 20 encounters. This is useful
falsification evidence for the one-time 0.40 mature confirmation path, not
independent identity truth. Keep the v2 thresholds unchanged and do not use this
model-assisted audit to claim the <=0.1% wrong-admission target. See
`jetson/receipts/half-enrollment-v2-lock-risk-audit-20261103.json`.

The bounded candidate store also had a separate continuity failure near its
1,500-capture cap. Its storage cleanup still used the older 0.50 suggestion
groups, so a simulated next cleanup on the 1,405-capture freeze would delete
the October 20 reference encounter for locked `half:0017` even though v2 reused
that profile three times on November 3. Deleting single-crop encounters first
is not safe either: 14 of the 37 locked v2 profiles use a one-strong-crop
independent confirmation encounter. Retention now shares the staged evidence
rules only to protect a conservative superset of mature/locked state evidence;
it still does not publish an identity, use reviewer truth or replace full/half
routing. On the deployed 1,407-capture store, all 74 encounters required to
reconstruct the 37 locked profiles are protected. A temporary-copy cleanup
removes 151 captures, restores 1,256 rows and removes none of those 74
encounters. The selector costs about 0.41 s median on the Jetson and runs only
when the cap is exceeded; existing 10% cleanup headroom amortizes that work.
Ordinary provisional evidence may still age out. See
`jetson/receipts/half-enrollment-retention-continuity-20261103.json`.

The evaluation contract for this first useful native test remains:

1. Freeze the native candidate store, runtime status and matching telemetry before
   review. Keep exact face/source bindings and scene evidence. Do not route any
   decision from a reviewer label. Use the maintained
   `pipeline.recognition.freeze_half_sample` command rather than a date-specific
   scratch script. It reproduces the existing November 2 16:00-17:10 packet's 18
   logical capture rows, 13 encounters, slot counts, scene count, capture
   histogram and first/last capture times exactly.
2. Measure acquisition first: retained captures per tracker encounter, useful
   quality-eligible captures, norm-20 identity-grade captures, and the number of
   encounters reaching at least two and at least three identity-evidence crops
   after the post-hoc 0.60 chronological consistency check. Report retry, PAD,
   quality, rate, completion and capacity outcomes. This is the direct test of
   the deployed request-policy change.
3. Keep AdaFace as the only production-relevant representation. Full identities
   use the existing derived templates, 0.64 clear-match threshold and 0.06 rival
   margin. If no full match exists but the best full score is above 0.28, leave
   the observation unresolved rather than declaring novelty.
4. The primary half-profile candidate may create one provisional card from at
   least two norm-20 crops that survive the 0.60 identity-evidence check. A
   provisional profile remains on the strict 0.64 match threshold. A profile is
   reference-mature only when one clean encounter itself supplies at least three
   such crops. A mature profile may use the frozen 0.40 return threshold, but it
   enters `half enrolled locked` only after a later independent clear match. Once
   locked, automatic returns use the strict 0.64 threshold on the ordinary path;
   the lower 0.40 threshold is only the one-time mature-profile confirmation
   path. The v3 shadow candidate adds one reviewed rescue after that ordinary
   locked route declines: an already-locked top profile needs at least two strong
   crops, peak >=0.60, every strong crop >=0.54, the unchanged 0.06 rival margin
   and a clear full-identity gray zone. If a
   two-crop provisional profile receives a strict clear return whose new encounter
   itself supplies three strong crops, that later three-crop bundle becomes the
   mature reference and the independent return may lock the profile. The 0.06
   rival margin remains unchanged.
5. Keep identity references frozen during this first native test. Do not use
   quality replacement, ArcFace, ViT, KPRPE, body ReID or an association-margin
   gate to repair the result. Score the conservative three-strong-only creation
   rule as a named comparator, not as another tuning branch.
6. Any reviewed wrong-person admission, mixed automatic profile or duplicate
   profile is a purity failure. Unresolved evidence is allowed and must remain in
   the denominator for return coverage. Report both provisional establishment
   and locked-profile coverage; do not present early card creation as automatic
   identity success.

Natural acquisition is no longer the immediate blocker. Source-bound assistant
visual review remains evaluation truth with explicit provenance; it is not
independent human attestation and never feeds runtime routing. Person-level
third-clear-visit convergence is 38/41 (92.7%) on the adjudicated cohort, clearing
the >=90% target there; six additional identity groups remain unresolved/excluded
rather than forced. The November 4 ordinary window added 40 captures across 27
encounters. Seven automatic half-return admissions are source-bound visually
consistent with their targets and add no observed wrong-person admission. At the
physical-visit level, five clear cross-day returns score 4/5: four reuse the
correct profile and one clear `half:0009` visitor remains unresolved. Combined
with the prior 8/8 physical-return review, the adjudicated cohort is now 12/13
(92.3%), still above the >=90% reuse target. Five other possible-return relations
remain uncertain and excluded rather than forced. The cumulative reviewed
automatic half-return sample is now 279 admissions with zero observed wrong-person
admissions; its simple one-sided 95% zero-error upper bound is about 1.068%, so
the <=0.1% population target is still not statistically established. The new
`half:0009` miss has one good retained crop at similarity 0.634; reviewed
different-person pairs already reach about 0.633, so lowering the broad admission
threshold would erase the demonstrated safety margin. The live gallery is near
its 1,500-capture cap, but a read-only retention dry run finds 441 reclaimable
captures and can recover the intended 150-capture headroom. Continue collecting
ordinary future traffic instead of tuning another representation or threshold
against the reviewed archive. See
`jetson/receipts/half-enrollment-20261104.json` (`native_review`).

The naming boundary no longer blocks engineering acceptance. With explicit user
authorization to use a stable pseudonym rather than infer a legal name, the live
locked profile `half:bd4faeff0fa87a88` was promoted through the production
`face_gallery.promote` path as `ID002`. The exact lifecycle snapshot contained 22
encounters and 52 eligible source faces; five representatives became full
enrollment sources and all 52 candidate copies were released after publication.
The persisted lifecycle refreshed immediately: half profiles moved 90->89,
locked halves 38->37, full profiles 6->7, and the old half ID disappeared. A
read-only retrospective probe against the pre-promotion gallery then matched all
47 non-source eligible faces across 21 probe encounters clearly to `ID002` under
the production full matcher. This establishes source-exact publication,
supersession and retrospective full-reference continuity, but it is not the
required future held-out visit because every probe predates the naming action.
See `jetson/receipts/half-enrollment-20261104.json`
(`pseudonymous_promotion`).

The November 4 review workflow was also simplified around the actual acceptance
decision. The prior incremental packet visually omitted three encounters with no
identity-grade candidate and discarded the chronological event list, forcing
extra database queries for encounter times and profile ages before physical-visit
grouping. The review owner now keeps all 27 window encounters in chronological
order, puts campus time and target/candidate age on the coarse sheets, and renders
no-candidate unresolved encounters with their query/context evidence. On the same
frozen window the old packet took 2.22 s and produced 31 files / 3.82 MB; the new
packet took 1.91 s and produced 34 files / 4.05 MB while keeping the same six
overview pages and covering 27/27 encounters. The timing difference is not a
performance claim because filesystem cache differs; the decision is based on
complete evidence and fewer interpretation steps at effectively unchanged cost.
See `jetson/receipts/half-enrollment-20261104.json` (`review_workflow`).

Capacity was rechecked against the real post-promotion gallery rather than a
small synthetic-only fixture. A read-only 1,441-capture copy was pushed across
the 1,500-capture cap with 80 novel synthetic encounters through the production
`CandidateFaceStore`. Retention reduced it to 1,350 captures, restoring exactly
150 captures of headroom while preserving all 37 locked half profiles, all 7
loaded full profiles and the same total of 89 half profiles. A second 20-capture
batch reached 1,370 without another eviction and preserved every row that
survived the first cleanup. The cap-crossing flush took 1.26 s on the laptop and
the follow-up flush 0.56 s; these are writer-path wall times, not Jetson capacity
claims. The current bounded-retention design therefore remains selected. See
`jetson/receipts/half-enrollment-20261104.json` (`retention_capacity_bench`).

Full-enrollment continuity was also exercised through the real recorded-video
recognition stack, not only against saved embeddings. The immutable
`jetson/benchmark/data/half-id002-retrospective-20261104.json` selection contains
three retained recording windows whose source-bound candidate provenance places
the later-promoted `ID002` identity in the pixels without using any of its five
published enrollment-source faces. Jetson replay completed all 115 pairs and
restored services. The two usable windows accepted `ID002` on one track each;
the 15 FPS window produced 47 candidate frames and 43 accepted frames. The other
2 FPS window still ranked `ID002` on seven frames at 0.801-0.873 but accumulated
only two strong face checks, so the production three-sample rule correctly kept
the track on hold. No selected window accepted a different enrolled label. This
validates detector -> tracker -> pose -> PAD -> full matcher integration after
promotion and argues against weakening the evidence gate for sparse replay.
Because every selected pixel predates promotion, it remains retrospective
integration evidence and does not satisfy the required later held-out visit.
See `jetson/receipts/half-enrollment-20261104.json`
(`retrospective_video_replay`).

Future review evidence is denser without changing identity or Passage routing.
The automatic recorder already acquires paired source frames at up to 15 FPS
into a three-second retrospective buffer even while ordinary background is
encoded at 2 FPS. It now keeps one +/-3-second 15 FPS background window when a
tracker epoch produces a PAD-live, capture-quality-eligible face. The segment
remains `background` unless the existing paired-bottom Passage trigger later
links it as context. Archive review rejected broader alternatives: recent data
contained 819 one-side-contact background sessions and 1,640 face-work tracker
epochs, versus only 88 useful-face epochs. The useful-face windows merge to
about 8.56 minutes across the reviewed multi-day archive, so the selected rule
adds targeted identity review detail without converting ordinary occupancy into
event recording. See
`jetson/receipts/recording-useful-face-evidence-20261105.json`.

Incremental half-lifecycle review now consumes that recording metadata directly.
For each window event it records the exact retained source-frame location when
available, otherwise only a same-run/same-camera frame within 3.0 seconds on the
shared source monotonic clock, with both source-time and frame deltas explicit.
The Nov 4 historical packet had no exact representative frames because those
sessions predate the useful-face dense-retention rule, but all 27 review events
resolve to nearby saved video context; the largest frozen fallback is about
2.10 seconds. Each resolved case also carries a portable dashboard target for
the existing exact recording viewer. The optimized lookup scans 56 candidate
sessions instead of 715 and adds only a small fraction of a second to the packet
build. Review context remains downstream of routing and has no identity or
attendance authority.

The incremental coarse pass is now organized around physical-visit review rather
than forcing the reviewer to reconstruct visits across separate return,
unresolved and creation pages. The manifest creates advisory `Vnn` nominations
from the already-visible half target/nearest profile and splits only after a
30-minute gap. Nominations explicitly do not assert same person and never feed
the scorer; no-profile encounters remain unassigned and visible. On the frozen
Nov 4 window, 16 nominations cover 24 encounters while 3 no-profile encounters
remain unassigned, reducing the coarse pass from six category pages to four
decision pages. All 5/5 clear and 5/5 unresolved reviewed Nov 4 physical-return
groups remain intact. A second Nov 3 window retains 5/5 clear and 1/1 unresolved
groups while intentionally over-grouping one known different-person hard
negative, confirming that nominations are inspection aids rather than truth.

Frozen v4 now owns durable anonymous lifecycle state. The candidate-store writer
persists stable `half:<root-encounter-id>` profiles to
`data/runtime/half_lifecycle_state.json`, validates the sidecar against the exact
candidate-gallery revision, enrollment-registry SHA-256 and v4 SHA-256, and
protects root/reference/lock evidence from retention. A stale sidecar is derived
fresh for read-only display with `persisted=false` until the writer refreshes it.
Full and half identities still compete in one automatic identity space, and a
registry change invalidates/rebuilds the lifecycle so full enrollment supersedes
anonymous state without review labels. The dashboard now names a current persisted
automatic profile from its exact encounter/capture snapshot and stable half ID;
the backend revalidates that source before reusing the existing source-backed
enrollment path. Review groups remain a separate operator correction surface and
never feed automatic lifecycle routing. Attendance remains named-only. V3/v2/v1
stay frozen for provenance and explicit historical replay.

The review path is source-bound as well. Run
`python -m pipeline.recognition.half_lifecycle_review` on a frozen gallery and
registry to derive the default staged candidate first, then inspect exact references, deterministic
encounter representatives, same-exposure person context where the frozen scene
exists, every profile's nearest rival and physically impossible overlapping
profile pairs. This broader review corrected several face-only false duplicate
calls while also finding convincing split-profile candidates at AdaFace
similarities far below any safe threshold. Reference refresh, AdaFace
flip/CLAHE augmentation, SFace, AuraFace-v1 and simple HOG/DCT/landmark
consolidation all fail to separate the reviewed same/different cases safely.
Those representation/consolidation branches remain rejected. A later native
visit review instead justified the narrower v3 locked multi-crop rescue; v2
stays unchanged for provenance. See
`jetson/receipts/half-enrollment-context-review-20261103.json`.

The review owner can now consume an explicit downstream person partition and
score the original third-clear-visit convergence target from frozen encounter
chronology. On the same 1,405-capture history, 39 adjudicated people have at
least three clear identity-evidence encounters; 36 remain on one automatic
profile through visit three, or 92.3%. Three reviewed people fragment by visit
three. Six additional >=3-visit identity clusters remain unresolved and are
excluded from the denominator, so this is not a full-population estimate. See
`jetson/receipts/half-enrollment-third-visit-convergence-20261103.json`.

The same source-bound audit reviewed 229 automatic return admissions across 43
adjudicated half profiles and found zero visible wrong-person admissions. That
is encouraging purity evidence, but it does not establish the <=0.1% target:
the exact one-sided 95% zero-error upper bound is about 1.30%, and repeated
visits from the same people are not guaranteed independent. The full frozen
history contains only 273 automatic half return admissions; even a hypothetical
273/273 zero-error review would still bound the rate only to about 1.09% at 95%
confidence. About 2,995 independent zero-error admissions are needed to put the
same bound below 0.1%. Stop spending effort on exhaustive review of the remaining
44 returns in this frozen history; accumulate new ordinary native return evidence
instead. See
`jetson/receipts/half-enrollment-reviewed-return-purity-20261103.json`.

The next ordinary native window, 12:16-16:06 local on November 3, adds 47
captures across 24 encounters without changing the frozen v2 rules. Full-history
routing grows to 1,452 captures, 88 half profiles and the same 37 locked half
profiles. Four automatic half returns are all source-bound visually correct,
raising the cumulative reviewed half-return sample to 233/277 with zero observed
wrong-person admissions; the one-sided 95% zero-error upper bound is still about
1.28%, so the <=0.1% target remains unestablished. Six half gray-zone encounters
remain unresolved: four are visually clear same-person misses and two remain
uncertain. Three lower-similarity strong encounters are visibly different from
their nearest half profiles, so conservative non-creation is correct. The one
new mature profile is not an obvious duplicate of its inspected nearest rivals.
Physical-return reuse is not scored from this window because the project contract
requires physical-visit labels rather than raw tracker encounters. The review
tool now accepts offset-aware `--review-start`/`--review-end` bounds so later
windows route full history but render only incremental review evidence. See
`jetson/receipts/half-enrollment-incremental-native-20261103-1606.json`.

Source-bound physical-visit review of that same afternoon window identifies five
clear half-identity return visits and leaves one cap-wearing identity relation
explicitly unresolved. V2 reuses the correct profile in four of those five clear
visits; the `half:0023` visit remains gray-zone unresolved. The v3 candidate
keeps the ordinary 0.64 locked path but adds one multi-crop rescue only after
that path declines: at least two strong crops, peak >=0.60, every strong crop
>=0.54, the unchanged 0.06 rival margin and a clear full-identity gray zone. On
the 1,452-capture history this changes exactly six decisions, all from unresolved
to source-bound visually correct locked-profile returns; every previously
resolved decision, all 88 profile IDs and all 37 lock states remain unchanged.
The fresh five-visit cohort becomes 5/5 correct reuse, while October and November
reviewed truth metrics remain exactly 36/54 and 9/13 with no reviewed mixed or
duplicate profiles. The full recognition suite passed 331 tests and the v2/v3
retention-protection sets were identical at 411 encounters. At that stage this
was enough to make v3 the default read-only shadow candidate, not to claim a
population error rate or enable persistent automatic identity state. See
`jetson/receipts/half-enrollment-v3-locked-consensus-20261103.json`.

That physical-visit result is now executable rather than hand-counted. The
existing review owner accepts explicit physical visit groups inside the review
partition, requires disjoint source encounters, excludes unresolved visits and
fails a visit if any wrong automatic identity target appears during it. The
frozen afternoon partition reproduces v2 at 4/5 and v3 at 5/5 exactly. See
`jetson/receipts/half-enrollment-physical-return-reuse-20261103.json`.

A follow-up harness audit found one evidence-accounting trap: reusing the old
43-profile purity partition against the newer 1,452-capture history would count
231 reviewed returns instead of the 229 that were actually reviewed in that
frozen source. The two extra admissions arrived later on already-audited
profiles. Future growing-history purity reviews therefore bind to exact return
encounter IDs; profile-wide scope remains supported only for immutable frozen
audits. The four afternoon returns reproduce as exactly four reviewed events in
the new mode. See
`jetson/receipts/half-enrollment-return-evidence-integrity-20261103.json`.

V3 adds six source-bound reviewed locked-consensus returns that v2 left
unresolved. Combining those six exact return IDs with the four exact afternoon
returns and the immutable 229-return frozen audit yields 239 reviewed v3 return
admissions out of 283 total, with zero observed wrong-person admissions. The
one-sided 95% zero-error bound improves only to about 1.25%, so the <=0.1%
population target remains unestablished. See
`jetson/receipts/half-enrollment-v3-return-purity-20261103.json`.

Broader physical-visit review added three clear half-identity return visits from
the November 2 packets. V3 reuses two of them, so the combined November 2 +
November 3 half-return cohort is only 7/8 = 87.5%, below the >=90% target. The
then-shadow v4 candidate added one reuse-only provisional consensus path after the
ordinary 0.64 route declines: at least two strong crops, peak >=0.60, every
strong crop >=0.58, unchanged 0.06 rival margin and a clear full-identity gray
zone. It never matures/locks the provisional profile and never replaces its
references. On the 1,452-capture history it changes exactly six unresolved
decisions to source-bound visually correct provisional returns; profile count
(88), lock count (37), third-visit convergence (38/41 = 92.7%) and the 411
state-defining retention encounters remain unchanged. October stays 36/54;
combined November 2 improves from 9/13 to 10/13; the combined reviewed physical
half-return cohort becomes 8/8. The cumulative reviewed v4 return set is 245/245
with zero observed wrong joins, but its 95% zero-error upper bound is still about
1.22%, so <=0.1% remains unestablished. See
`jetson/receipts/half-enrollment-v4-provisional-consensus-20261103.json`.

The frozen archive added one more non-overlapping evidence source without changing
the candidate. Deduplicating the November 2 frozen gallery with the current
1,452-capture gallery yields 1,603 unique captures and 937 encounters; 151
captures / 92 encounters exist only in the older snapshot. V4 produces 27
automatic half returns on those archived-only encounters. Source-bound review of
all 27, including expanded all-crop checks for four compact-sheet ambiguities,
finds no visible wrong-person admission. The cumulative reviewed v4 return sample
therefore grew from 245 to 272 with zero observed errors. The one-sided 95%
zero-error upper bound improved only to about 1.10%; at that evidence checkpoint,
the <=0.1% target was still far from statistically established and authoritative
persistence remained deferred pending the later integration decision.
See `jetson/receipts/half-enrollment-archive-return-purity-20261103.json`.

The primary question was whether extra native identity-grade captures raise pure
profile establishment and resolved-return coverage under those frozen rules.
`model-full-review/frozen-staged-candidate-v1.json` remains the immutable v1
receipt and can still be replayed explicitly. A full-history audit exposed one
additional failure that the smaller frozen windows could not show: routing all
1,394 retained native captures before scoring the two November review packets
joined P019 and P026 into one already-locked profile. The P026 admission was a
single-crop 0.406 match. Historical and November person-code namespaces are not
combined for this audit; only the two November packets share review codes.

The active v2 candidate therefore makes one structural change: a mature profile
may still use 0.40 once to obtain independent confirmation, but a locked profile
returns to 0.64. On the full-history November audit this removes the mixed profile
and wrong first admission with no duplicate reviewed profiles. The primary
historical create-2 replay moves from 37/54 to 36/54 correct returns, with the
extra event left unresolved; the two-window November create-2 replay remains
9/13 with four unresolved. The three-strong creation comparator loses much more
historical coverage under the stricter locked rule (29 to 17 correct returns), so
it remains a comparator rather than the primary lifecycle. These are
model-assisted development labels, not a production accuracy claim. See
`jetson/receipts/half-enrollment-full-history-lock-guard-20261103.json`.
The frozen candidate has also been replayed from scratch before the next sample:
all six frozen gallery/truth hashes still match, and historical create-2/create-3
plus the combined November create-2/create-3 reviewed return metrics reproduce
unchanged. A later audit found that the scratch evaluator used for that first
reproduction removed uncertain/unreviewed captures before routing. That violates
the rule that truth is evaluation-only and made the historical create-2 automatic
profile count 24 instead of 25. The maintained
`pipeline.recognition.staged_half_eval` now routes all 252 historical captures
before joining the 240 person-labelled crops for scoring. It reports one
unreviewed extra profile, one mixed reviewed tracker encounter, zero mixed
identity-evidence profiles, zero reviewed duplicate profiles and no wrong first
admissions. Historical create-3 and both November runs are unchanged. The
original v1 and reproduction receipts remain immutable evidence of the earlier
method; `model-full-review/frozen-staged-candidate-v1-routing-correction.json`
supersedes them for routing-population counts and pins the maintained evaluator
hash. The two November packet registry snapshots remain byte-identical. This
closes truth-selection leakage without turning model-assisted review into an
accuracy claim.
One further audit removed the reviewer binding from the routing path itself.
`pipeline.recognition.staged_half_eval` now loads every enabled identity from the
compatible backend in the frozen enrollment registry and assigns it an opaque
registry-index route ID. The optional binding only maps some of those already
routed full identities to reviewer person codes afterward for scoring. Historical
and November reviewed metrics are unchanged because their bindings happened to
cover all six compatible full identities. The November 14:00-16:00 sample also
produces the exact same routing trace with and without the binding, loading all
six full identities and creating five anonymous half profiles in either case.
`model-full-review/frozen-staged-candidate-v1-registry-routing.json` freezes that
correction. Future registry additions therefore compete automatically even when
review metadata has not yet been prepared.
At that stage, the active rule contract was mirrored into the tracked,
non-personal `pipeline/recognition/staged_half_candidate_v3.json` so shadow replay
did not depend on an ignored research packet being present. The evaluator used
v3 by default; explicit v2 and v1 candidates preserved the earlier strict locked
and legacy 0.40-locked behaviors for provenance. Shadow output reported each
anonymous half profile's state, encounter IDs and exact reference capture IDs.
This was read-only research state before the later v4 persistence integration.
ArcFace remains useful offline comparison evidence, but its supplied pretrained
weights are research/non-commercial by default and the original source pixels for
all full-enrollment references were not restored, so it is not a source-equivalent
production candidate here. Do not add another grouping layer or embedding model
before the acquisition question is answered.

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
