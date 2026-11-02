# Automatic half enrollment: prove the simple loop

## Product contract

| Person state | Meaning | Automatic capture behavior |
| --- | --- | --- |
| Not enrolled | No accepted person profile exists yet. | Capture useful evidence and create one half-enrolled profile when identity evidence is sufficient. |
| Half enrolled | The system has collected an anonymous person profile. | Reuse that profile on returns; improve its useful face views without duplicate cards or mixed people. |
| Fully enrolled | Web enrollment or an admin naming a reviewed half-enrolled profile has established the identity. | Recognize and reuse that identity; avoid creating another half-enrolled card. |

The web enrollment flow is outside this work. Its existing face references are
inputs to identity matching. Naming a half-enrolled profile completes enrollment
through the existing admin flow; it must preserve person continuity.

The user scenario is a morning class of about 30 unenrolled students and an
afternoon class of about six students, five already enrolled. Guests use the
same loop. These approximate counts describe the scenario, not labels or a
clustering target. A morning student should produce one useful card for an admin
to check and name. Afternoon known students should reuse their full enrollments.
Routine splitting, joining, moving or deleting faces means the product failed.

## Smallest useful design

Capture a face from an observed person, check its quality, compare it with existing
full and half-enrolled profiles, then update the matching person or create a new
half-enrolled person. A useful new view improves a small bounded image set; a
poor or redundant frame earns no replacement. A tracker ID nominates continuity
within a scene and is not a permanent person ID. Compare competing identities;
keep ambiguity unresolved and do not let a wrong admission recruit more people.
Use one identity competition across full and half references; state determines
the action. Replacing an image must not change the person's identity or silently
reassign earlier observations.
Prefer a clear, well-lit, roughly frontal face for creation and identity matching.
Side views are optional supporting evidence with less influence, not mandatory
cards or equally reliable identity votes. Calibrate gates against useful coverage.
Uncertain observations are evidence, not a fourth person state or an automatic
new person card for every tracker epoch.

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

The pilot collects anonymous evidence even for known people, groups encounters
against fixed original references, and does not maintain profile-wide replacement
across visits. Naming can release candidate evidence and a later known-person
capture can create another anonymous card. This is not the required lifecycle.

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
Acquisition is now good enough to expose the identity problem; embedding
separation is the smaller unresolved technical question.

Capture now retains one same-exposure scene overview shared by faces from a
source frame. It reuses the prepared detector image, copies it once when faces
enter the bounded queue, and JPEG-encodes it on the existing gallery writer.
Scene bytes are stored once per camera/run/frame and released with the last
retained capture. Exact native face pixels are unchanged. Review preparation
extracts the person view from that saved scene and freezes source bindings.
Recorded video adds motion/context without replacing exact capture evidence;
nearby exposures and body boxes remain explicit hints. Older crops still depend
on whatever recordings survive; missing original frames cannot be reconstructed.

The engine change is deployed; full local verification and the isolated Jetson
scene-persistence smoke pass, and health recovered after synchronizing a partial
interface rollout. The November 2 read-only check also matched deployed commit
bytes and healthy services. Quiet health does not establish loaded capacity.
Keep the corrected human benchmark authoritative, preserve the November 2 frozen
packet as diagnostic evidence, and do not promote the current matcher. If model
work continues, compare one justified alternative embedding representation
against the same source-bound historical decisions before adding another policy
layer. Review must inspect face, person and scene evidence and retain uncertainty.

## Production acceptance after feasibility

- Admin work is check and name; routine group repair fails the goal.
- At least 90% of clear return visits reuse the correct profile; at least 90% of
  people have one pure useful profile by the third clear visit. Count extra
  fragments and missed people. Useful means distinct usable face evidence, not
  three mandatory pose cards or perfect angles.
- Target wrong-person admissions at most 0.1%, with sufficient independent evidence
  and an uncertainty estimate. A small reviewed sample cannot establish that rate.
- Preserve source integrity, bounded retention, recovery, naming continuity and
  loaded camera/recording throughput. These are acceptance targets, not current
  measured achievements.

[Pipeline](pipeline/pipeline.md#candidate-review-and-promotion) owns implementation
and the review tools. Historical private evidence stays under its existing
recognition output owner; Git owns retired code and old decision prose.
