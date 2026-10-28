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

The combined visual re-audit covers 252 crops in 147 source batches: 242 person
labels, ten unknowns and 69 reviewed identities. Quality is 195 usable, 45 reject
and 12 uncertain. Visual-only review is submitter-attested and its source,
context and response bindings validate. This reuses previously exposed sources;
it is a feasibility audit, not a pristine untouched holdout. Older model-assisted
submissions remain diagnostic history.

A simple chronological candidate in `pilot_gallery_eval.replay_half_enrollment`
competes existing full templates and bounded half references together. The
existing 0.50 cosine floor and 0.06 margin stay unchanged; half references use
at most five quality/view representatives. Ambiguity and a contradictory later
face in the same tracker epoch are deferred. Full matching templates stay fixed;
the replay can select new photos without modifying official enrollment.

Its provisional feature-norm floor is 20. Against the new visual labels, the
frozen candidate fails: 12 profiles mix reviewed identities (13 conflicts when
official full seeds count), 11 people span multiple accepted profiles, and only
six of 15 reviewed known-person crops route to the correct full enrollment.
Five create duplicate half-enrolled evidence and four route to another full
identity. It retains 13 reviewer-rejected crops. The older frozen grouping also
fails, with two mixed profiles and 27 fragmented reviewed people.

Keep the candidate and predictions frozen; do not deploy or tune away these
errors before resolving the decision-relevant contradictions. Numerical receipts
remain in `pipeline/recognition/output/half-enrollment-20261028`, with
`frozen-visual-assessment.json` owning this result. The replay uses
193 development crops followed by all 147 October 27 crops. Of the next-day
inputs, 59 have complete contextual review and 88 do not. Report that coverage
and unknown profile members rather than claiming whole-gallery purity.

All 340 frozen predictions and retained selections reproduce exactly. Eleven
selected native crops re-embed with cosine above 0.9999 to their stored vectors;
portrait files also match the indexed registry labels. These checks rule out a
simple lookup or pixel/vector mismatch in the tested cases, not human mistakes
or inconsistent enrollment material.

The next human input is six targeted adjudications in
`visual-audit/decision-checks.json`: 25 crops and three official reference
anchors, with no scores or passive assignments shown. They test reference
conflicts, joined different-label crops and separated same-label crops. Use the
existing images and context; preserve canonical labels until decisions return.
Then reconcile only supported corrections and rescore the same frozen replay.
If the conflicts stand, reject this candidate and use the confirmed failure to
choose one acquisition or matching change. Do not call source-batch consistency
cross-batch identity accuracy or claim that a failed candidate proves all face
recognition technology unsuitable.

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
