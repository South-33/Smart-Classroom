# Passive enrollment: prove it works or stop

## Goal

Automatically prepare one useful, pure face profile per person from normal
visits, including people already enrolled. The admin's routine work is to
open a group, check its sightings, enter a name and enroll it. No routine
sorting, joining, moving or deleting faces, and no separate labeling workflow.

John visiting on four days should still have one profile. A clearer or useful
new view improves that profile; a poorer repeat adds no stored image. Ambiguous
identity evidence must not contaminate another person or cause a merge chain.
Do not promise that arbitrary images can always establish identity.

Use the simplest method that meets this goal. More saved images, filled view
cards, passing tests, a clean gallery or a high similarity score are not success.
If practical capture and matching cannot meet the bar on the installed system,
report that limit and recommend against production use of this feature.

## Current verdict: not production ready

The pipeline captures, embeds, suggests groups and publishes reviewed enrollment.
It does not yet demonstrate one profile per returning person. The reported
duplicate cards and crops containing multiple faces are open failures.

The preserved October 19 pre-cleanup snapshot contains 1,286 captures:

| Evidence | Result | Meaning |
| --- | --- | --- |
| Eligible images | 432 | Numeric quality floors passed; identity and visibility are not certified. |
| Encounters with eligible images | 253 | These are track epochs, not distinct people or necessarily distinct visits. |
| Only one distinct eligible image | 142 / 253 | The current two-source rule cannot automatically join these encounters. |
| Automatic groups with eligible images | 220 | Not a count of people; includes unresolved fragments. |
| Groups spanning encounters | 16 | Grouping sometimes works; correctness is unmeasured. |
| Groups ready for naming | 78 | Two usable source images, not verified identity purity. |

The latest user report is 233 dashboard profiles with repeated appearances and
multi-face crops. That is a different live state; do not present the frozen
snapshot counts as today's dashboard count. Current reference comparison also
finds three enrolled-reference sets spread across 5, 2 and 3 automatic profiles.
These are duplicate warnings from the matcher, not independent identity truth.

## Shape to test

- Reuse the installed YOLO, pose, TrackTrack and AdaFace pipeline first. Track
  continuity nominates the same person within a visit; fresh face evidence
  checks a return or a possible tracker swap. Do not run an identity model on
  every frame or trust a tracker ID as a permanent identity across days.
- Separate identity admission from image retention. A return can belong to a
  person without earning another saved image.
- Keep a small, useful set per person. Three dashboard cards summarize coarse
  observed views; they are not three lifetime embedding slots. Today storage
  permits five images **per encounter**, promotion selects at most five, and
  profile-wide completion and replacement are not implemented.
- Select clear, sufficiently large, correctly associated faces. Diagnose the
  actual source frame and landmarks when a saved crop contains another face,
  no useful face, blur, occlusion or clipping. Do not add speculative gates.
- Keep identity references protected from one lucky wrong match. Test the fixed
  pair, fixed average and other small changes against the same replay before
  choosing one. No growing similarity chain or pose hierarchy by assumption.
- Preserve independent background collection for known people during evaluation.
  Decide how a named person's later sightings appear in production: current
  promotion releases candidate copies, and later collection can create fresh
  unnamed cards. This pilot behavior is not proof of a finished person lifecycle.

## Work order

Latest measured decisions: the reported eight cards were located in the saved
gallery. Five grouping-rule ablations did not resolve them; weaker matching is
not selected. A same-frame source-association failure was reproduced and a
geometry-only sampling check was deployed. Replay over 406 recordings deferred
ambiguous heads in 3,922 of 157,066 camera frames; this is not identity accuracy.
The live pre-cleanup snapshot had 473 images and exactly 233 profiles. Two
unreviewed profiles containing the reproduced conflict were removed after backup
(five images); this is source hygiene, not a grouping-success result.

The full video replay now uses the same candidate collector and initial capture
schedule as live inference. Five windows (710 frame pairs) retained four images
in two track encounters. Crowd and seated windows yielded no usable pose crops;
the other windows also rejected small, soft or PAD-ambiguous samples. These
960x540, 2/15 FPS recordings cannot establish native-camera capture recall.
The four accepted images still include obstruction, soft detail and a background
face. Passing numeric quality floors is not enough to certify a useful face.

Two-eye, three-point least-squares and a dedicated five-landmark detector were
tested on the same four source frames. Gains were mixed; no alternative was
deployed. Five-point alignment changed within-track similarities from 0.741 to
0.749 and 0.638 to 0.616. Those are two separate track sequences, not a claim
that all pictured faces belong to one person or proof of track purity.

Removing the overlap veto alone did not change the fixed-pair grouping result.
It is not the established main cause of the duplicate cards. Tracker epochs
explain only 13 extra eligible encounters (253 across 240 tracker numbers).
Do not weaken matching, rewrite tracking or raise source limits just to reduce
the card count. The remaining work is capture selection and return matching,
then profile-wide replacement; none is certified by this small replay.

1. **Diagnose existing failures.** Preserve source evidence, reproduce the reported
   crop cases, and inspect saved recordings around capture attempts. Count why
   encounters get only one usable source: opportunity, crop/quality/PAD rejection,
   queue delay, tracker epoch, consistency rule or retention. Distinguish measured
   causes from missing evidence. Do not require more days of collection first.
2. **Replay the existing evidence.** Freeze inputs and compare when to capture,
   save, replace, stop and join. Include crowded/multi-face scenes, repeat visits,
   known reference disagreements and imposed wrong admissions. Test the full
   source-to-group path where recordings retain enough detail; saved aligned
   crops alone cannot test a new cropper or recover discarded frames.
3. **Integrate only useful changes.** Reduce duplicate fragments without hiding
   conflicting evidence. Add a behavior regression for each confirmed cause;
   remove rejected trials. Rejected gallery material may be removed after its
   source evidence is preserved. A cleaned gallery is not an improved score.
4. **Score before manual repairs.** Report capture coverage, wrong joins,
   duplicate fragments, useful profiles by visit, storage and loaded device cost.
   Verify naming and later recognition end to end. Keep this plan's verdict and
   next action current; do not replace progress with “tests pass.”

## Production bar

- Admin work is check and name; routine group repair means the feature fails.
- At least 90% of clear return visits join the right profile, and at least 90%
  of people have one pure, useful partial profile by the third clear visit.
  Useful means at least two distinct eligible source images; rare poses must
  not block naming. Measure extra fragments, not just the best successful group.
- Target wrong-person admissions at most 0.1%, with adequate evidence and an
  explicit uncertainty estimate. Any confirmed mixed group or wrong locked
  identity must be resolved before promotion. These targets are acceptance
  decisions, not runtime settings or results already achieved.
- Image integrity, bounded storage, recovery, source-backed publication and
  representative loaded capture/recording must hold together. The measured
  40-write/s synthetic overload still misses recording cadence.

## Evidence limits and human work

Agents own code, numerical comparison, replay, quality inspection, tests and
reports. The normal admin check-and-name action can confirm the included sources;
reuse that evidence without a second routine task. Preserve the automatic result
before confirmation so manual corrections cannot inflate the score.

Matching an embedding against the same recognizer's enrolled reference is a
useful diagnostic, not independent proof that a join is correct. Ordinary naming
also does not reveal all missed visitors or duplicates outside the checked group.
Where identity truth is absent, report proxy results and unknown rates honestly.
An LLM cannot supply same-person/different-person face identity labels by visual
inspection. Another vision agent does not remove that limitation. Do not invent
labels, claim production accuracy from self-agreement, or make manual review of
all candidate cards part of the product.

Use existing captures, recordings, trusted records and normal naming evidence
first. Collect new data only for a specific gap that existing sources cannot
answer, with a stated question. Waiting alone is not the plan.

Implementation contracts remain in [Pipeline](pipeline/pipeline.md#candidate-review-and-promotion).
Private source snapshots, numerical reports and replay evidence stay under
`pipeline/recognition/output/`; [Jetson](jetson/jetson.md) owns device operations.
