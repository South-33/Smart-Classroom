# Face Identity Candidate Capture

## Goal

SmartCampus should partially enroll a naturally observed unknown person without forcing an immediate guided capture.

The product loop is simple:

1. A clear live unknown face appears in the normal production pipeline.
2. Keep a few exact native face crops together with the AdaFace embeddings produced from those same pixels.
3. On later visits, use embedding similarity only to retrieve likely previous encounters.
4. An LLM review agent compares the saved face images and records Same person, Different people, or Indeterminate.
5. Same-person encounters form one anonymous reviewed candidate profile.
6. When a real name is supplied, promote that profile through the existing authoritative enrollment owner.

This is assisted enrollment, not autonomous identity clustering.

## Accepted design

The existing live path remains authoritative:

camera -> person/pose -> aligned face -> PAD -> AdaFace -> official recognition

Candidate capture attaches after that work is complete.

There is no second detector, second AdaFace invocation, vector database, background clustering service, extra camera reader, or automatic profile merge.

## What is retained

For a qualifying unknown observation the engine retains:

- the exact 112x112 aligned face image available at the AdaFace call site;
- the native AdaFace embedding associated with that image;
- engine run, camera, track and track-epoch provenance;
- source frame/time;
- PAD live score;
- face and track bounding boxes;
- existing quality metadata.

The candidate database intentionally stores face pixels because visual identity review cannot be reconstructed reliably from a numeric embedding or downscaled recorder video.

It does not store a real identity name.

## Capture policy

A face is retained only when:

- PAD status is live;
- official recognition status is unknown;
- tracker/face association is not ambiguous;
- nearest enrolled score remains below the existing hold threshold;
- the encounter is below its capture budget;
- the per-encounter sampling interval has elapsed.

Current policy:

- mode: capture
- minimum interval: 1.5 seconds
- maximum exact faces per encounter: 3
- total candidate cap: 1,500

The cap bounds both biometric storage and pending in-memory evidence.

PNG encoding and SQLite persistence happen during the existing off-camera status flush. The live camera path only copies a small aligned crop and embedding when an observation qualifies.

## One candidate store

Runtime database:

data/runtime/candidate_faces.sqlite3

It owns:

1. captures - exact face PNG, embedding and provenance;
2. review_actions - explicit relationship decisions;
3. deleted_encounters - tombstones.

On POSIX the database and SQLite side files are owner-only.

Normal retention removes the oldest unreviewed evidence first. Any encounter referenced by an explicit review action is protected from ordinary pruning. If reviewed evidence consumes the configured cap, new captures are dropped rather than exceeding the privacy/storage bound.

## Review model

Similarity is retrieval only.

For a selected encounter, the server compares encounter embedding centroids and returns likely previous encounter IDs. Similarity scores and embedding vectors are not sent to the review UI.

The Enrollment page displays the exact saved face images.

Review outcomes:

- Same person -> link
- Different people -> cannot_link
- Indeterminate -> record nothing and leave separate

Maintenance actions:

- split - remove one encounter from a linked profile
- allow_link - clear a previous different-person constraint
- delete - remove pixels and embedding and tombstone the encounter

A cannot-link edge blocks a later profile merge until explicitly cleared.

False split is preferred to false merge.

There is no production unknown-to-unknown merge threshold to learn. Embeddings find what to inspect; saved images and explicit review decide identity relationships.

## LLM review contract

There is no separate human reviewer assumed by this feature.

The reviewing agent should:

- compare the exact stored faces, not recognizer labels;
- treat recognition output as capture/retrieval metadata, not truth;
- use Indeterminate whenever the images are insufficient;
- persist only source evidence and explicit actions;
- never persist hidden chain-of-thought as authority.

## Promotion to real enrollment

Promotion is deliberately separate from visual linking.

Requirements:

- select one reviewed profile;
- the profile contains at least two encounters explicitly linked as the same person;
- provide the real enrollment label;
- candidate backend matches the active enrollment backend.

Promotion reuses the existing hosted enrollment and source-media infrastructure:

1. Export a bounded set of reviewed captures from the linked profile.
2. Create a normal enrollment source-media session.
3. Upload the exact candidate PNG bytes to the existing enrollment object store.
4. Verify every object and obtain the source-media manifest hash.
5. Build source-backed EnrollmentSample records using the already-computed AdaFace embeddings.
6. Publish through identitySync:replaceForWorker.
7. Mark the enrollment session completed.
8. Commit the same source-backed identity into the local enrollment registry.
9. Save a local profile thumbnail when possible.
10. Delete and tombstone the now-redundant candidate profile.

Promotion does not rerun detection, pose estimation or AdaFace and does not create another enrollment registry.

After promotion, the normal enrollment source-media session is the durable source of truth.

## Recorder role

The normal recorder remains useful for scene/context debugging, but it is not the primary identity-review source.

Historical experiments showed:

- downscaled sampled MP4 frames often fail the current pose-face gate;
- live AdaFace results cannot be reliably reproduced from retained MP4 pixels;
- some known same-person archive replays score very low despite visual agreement.

Therefore:

- do not reconstruct candidate faces from recorder MP4s;
- do not raise recorder resolution for this feature;
- do not calibrate identity thresholds from archive replay;
- do not create a gallery-specific video archive.

The exact candidate face is captured when it exists in the live pipeline.

## Historical research retained

Read-only historical tools remain only where they answer useful questions:

- pilot_gallery_eval.py inventory - recording coverage
- pilot_gallery_eval.py review - promising historical moments
- pilot_gallery_eval.py crossday - Passage-reviewed cross-day search candidates
- pilot_gallery_eval.py known-visits - pseudonymous multi-day known evidence
- pilot_gallery_eval.py runtime - production score/tracker-risk diagnostics
- pilot_gallery_eval.py registry - guided enrollment separation diagnostics
- experiment/archive_review_face_pairs.py - retained-video capture-quality research
- experiment/gallery_growth_stress.py - synthetic gallery-size stress

The retired automatic-threshold simulator, frozen-anchor provisional engine, embedding-only shadow inbox, recorder-link reconstruction, and separate provisional review database are intentionally removed.

## Rejected designs

| Design | Decision | Reason |
| --- | --- | --- |
| Embedding-only unknown gallery | Rejected | Cannot independently visually verify identity |
| Reconstruct faces from recorder MP4 | Rejected | Retained video is lossy and sampled |
| Automatic unknown clustering | Rejected | Unnecessary and increases false-merge risk |
| Learn a merge threshold | Rejected | Similarity is retrieval, not authority |
| Store every face frame | Rejected | Redundant biometric retention |
| New vector DB/service | Rejected | Bounded local SQLite is sufficient |
| Second enrollment registry | Rejected | Existing enrollment owner already converges cloud/local state |
| Re-embed during promotion | Rejected | The native embedding already belongs to the retained face |

## Privacy and deletion

Candidate data is biometric data.

- owner-only local SQLite
- hard capture cap
- no real names in candidate storage
- authenticated face-image endpoint
- private no-store HTTP caching
- explicit deletion removes pixels and embedding
- tombstones prevent current run/epoch rehydration
- successful promotion removes the candidate copy after verified enrollment publication

Git ignore is not access control.

## Operational invariants

The candidate system must never:

- alter official recognition decisions;
- alter attendance;
- alter tracker identity;
- automatically assign a real name;
- automatically link persistent candidate profiles;
- expose raw embedding vectors to the dashboard;
- exceed the configured candidate cap;
- keep a promoted candidate as a duplicate biometric owner.

The existing enrollment system remains the only confirmed identity owner.

## Verification checklist

The implementation has dedicated coverage for:

- exact image pixel round-trip;
- PAD, unknown, ambiguity and near-enrolled capture gates;
- three-capture encounter limit and 1.5 second spacing;
- retrieval-only ranking;
- explicit reversible same/different/split/delete state;
- pixel deletion;
- remote image serving behind the existing Tailscale/dashboard access boundary;
- source-backed promotion using existing embeddings;
- cloud-before-local enrollment commit ordering;
- production runtime failure isolation.

Deployment verification must confirm:

- engine and remote services healthy;
- cameras remain at normal FPS;
- recorder cadence unchanged;
- candidate_faces.sqlite3 is owner-only;
- status reports candidate capture counters;
- exact face endpoint serves future real candidates;
- the retired empty shadow database is absent after rollout.

## Next real evidence

Once normal traffic produces candidates:

1. Inspect exact stored faces.
2. Mark obvious returns Same person.
3. Mark obvious different people Different people.
4. Leave unclear cases Indeterminate.
5. When a linked profile has an authorized real name, Promote to enrollment.
6. Confirm later visits use the normal enrolled recognition path.

That is the complete product loop. No threshold-learning project is required.
