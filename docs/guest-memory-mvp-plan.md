# Guest Memory MVP Plan

**Status (July 2026): implemented baseline; retained as design rationale and validation backlog.**

The baseline described here now exists in `src/smartcampus/guest_memory.py` and is integrated into both batched and single-step identity paths in `src/smartcampus/pipeline.py`. It shares the accepted FaceQuality/PAD/AdaFace observation, persists through `SmartCampusRuntime`, resolves matching guest fragments when an enrolled identity is later accepted, and is covered by `tests/test_guest_memory.py` plus pipeline/runtime tests. `tools/rate_identity_profiles.py` provides the offline profile report.

Sections phrased as proposals below record the design that led to the implementation. The remaining work is field calibration: repeated-visitor replay, false-merge measurement, retention policy, and privacy review. They are not evidence that the feature is production-validated.

## Goal

When an unknown person appears, SmartCampus should assign a temporary unknown label, collect only useful live face embeddings, promote the person into short-term guest memory after repeated clean evidence, and later recover the same pseudonymous guest label when the person returns.

The system should still treat student enrollment as the primary identity source:

```text
person track
-> SCRFD face detection
-> FaceQualityGate
-> PAD / liveness
-> AdaFace embedding
-> student match
-> guest match only if student match is unknown/hold
-> candidate guest collection/update
```

Do not call this "confidence." Use:

- sample usefulness: whether one observed face crop is worth embedding/storing
- match score: cosine similarity between an embedding and saved templates
- profile strength: whether a guest profile has enough clean, diverse, consistent samples to be trusted for short-term return matching

## Existing Pieces To Reuse

- `FaceQualityGate` already rejects bad face crops before PAD/AdaFace and exposes `quality_score`, rejection reasons, and metrics.
- `DoorwayPipeline` already stores per-track face evidence in `IdentityState`, including last embedding, face quality, pose, liveness, and match status.
- Batched AdaFace exists through `embed_detections_batch()`, so guest embedding should ride the same scheduled face-check cadence instead of adding a second GPU path.
- Student matching already uses cosine similarity plus top-two labels through `EnrollmentStore.match()`.
- Enrollment curation already has useful concepts: sample FPS limiting, minimum sample gap, duplicate rejection, outlier pruning, quality-weighted centroid templates.
- Recent guest reuse already handles very short tracker gaps with bbox/IoU heuristics, but only for a few frames. Guest memory should handle minutes or hours using embeddings.

## MVP Architecture

Add a separate guest-memory layer, not another student enrollment store.

Proposed modules:

- `src/smartcampus/guest_memory.py`: guest records, candidate samples, matching, profile strength, retention cleanup.
- `GuestMemoryStore`: load/save JSON, backend-specific like enrollment stores, but with retention metadata and profile states.
- `GuestMemoryManager`: track-level rolling candidate buffers and promotion/update policy.
- `GuestSample`: one accepted embedding plus quality/liveness/pose/time metadata.
- `src/smartcampus/profile_quality.py`: offline profile-quality report for sample ratings, duplicate/outlier detection, pose coverage, separation risk, and recommended curated sample indices.
- `tools/rate_identity_profiles.py`: command-line reviewer for stored guest memory and enrollment templates.

Keep raw face crops out of the MVP store by default. For debugging, allow an explicit local-only export mode that writes crops under `output/` or another ignored folder.

## Storage Shape

Suggested JSON payload:

```json
{
  "embedding_backend": "adaface",
  "next_guest_number": 9,
  "retention_hours": 24,
  "profiles": [
    {
      "guest_id": "Guest-0008",
      "display_name": null,
      "state": "usable",
      "first_seen_ms": 123000.0,
      "last_seen_ms": 321000.0,
      "strength": 74.2,
      "samples": [
        {
          "embedding": [0.01, 0.02],
          "quality_score": 0.82,
          "embedding_norm": 28.4,
          "liveness_status": "live",
          "liveness_score": 0.91,
          "pose_bucket": "frontal",
          "face_size": 96,
          "frame_index": 1204,
          "timestamp_ms": 40133.3,
          "source_track_id": 42
        }
      ],
      "templates": [
        {
          "kind": "centroid",
          "embedding": [0.01, 0.02],
          "sample_count": 4
        }
      ]
    }
  ]
}
```

For renamed guests, keep the profile in guest memory but set `display_name`. Do not silently merge it into student enrollment unless the operator explicitly enrolls that person through the normal enrollment flow or a dedicated "promote guest to enrollment" action.

## Sample Usefulness

The answer to "can we tell if this crop is good for face ID?" is yes, but it is a heuristic, not a model-certified truth.

For MVP, compute sample usefulness after a face passes the existing pipeline:

```text
sample_usefulness =
  0.35 * face_quality_score
+ 0.15 * detection_score_norm
+ 0.15 * face_size_score
+ 0.10 * pose_score
+ 0.15 * liveness_score
+ 0.10 * exposure_texture_score
```

Where:

- `face_quality_score` comes from `FaceQualityGate`.
- `detection_score_norm`, face size, blur, brightness, contrast, and entropy are already available or cheap from current metrics.
- `pose_score` should prefer frontal/near-frontal first, then add limited side-pose diversity only after a profile exists.
- `liveness_score` should be high only for live PAD/variance results. PAD uncertain should not strengthen guest memory.
- `exposure_texture_score` can reuse FaceQualityGate brightness/contrast/entropy metrics.

Initial MVP gates:

- reject if `quality.usable_for_face_id` is false
- reject if liveness status is spoof or uncertain
- reject if face is too close to a known student above the hold threshold
- only consider samples from scheduled face checks, not every frame
- require `sample_usefulness >= 0.65` for guest profile creation
- require `sample_usefulness >= 0.72` for updating a stable profile
- after a track is already linked to a guest profile, slow rechecks with `guest_memory.recheck_interval_frames` so the app does not keep embedding the same face at the normal face-check cadence

These numbers are placeholders for local calibration, not final thresholds.

AdaFace feature norm is a promising extra signal because the AdaFace paper uses feature magnitude as a quality proxy. `AdaFaceEmbedder` now exposes the returned pre-normalization norm on `FaceObservation.embedding_norm`, and guest samples persist it when available. Older stored profiles may have `embedding_norm=null`; profile rating must degrade gracefully and use local real-camera data before treating norm values as calibrated thresholds.

## Rolling Selection From 30 FPS

Do not collect every frame. The current face-check cadence already reduces compute. Add a per-track candidate window on top:

1. Keep a rolling buffer per track for 1-3 seconds.
2. Add only frames that pass FaceQualityGate, liveness, and student-separation checks.
3. Score each candidate with `sample_usefulness`.
4. Reject near-duplicates inside the window using embedding cosine similarity, starting around `>= 0.985`.
5. Once per window, keep the best candidate per pose bucket:
   - one frontal or near-frontal candidate
   - optionally one useful side/vertical candidate if it is not a duplicate and the profile needs diversity
6. Promote only a small number of samples, usually 1 per second and never more than 2-3 per person per short visit.

This keeps the runtime behavior simple: live FPS stays governed by the existing face-check interval and AdaFace batch path, while guest memory decides which already-computed embeddings are worth remembering.

## Guest Matching Policy

Student matching should happen first. Guest matching only runs when:

- student match is `no_enrollment`, `below_threshold`, or `hold`
- no accepted student label is locked
- the current sample passed quality and liveness

Guest match should be stricter than student display matching because a wrong guest update can poison memory.

Proposed acceptance:

```text
best_guest_score >= guest_match_threshold
and guest_score_margin >= guest_match_margin
and best_student_score < student_guard_threshold
and profile.state in {"usable", "stable"}
```

Use separate thresholds for:

- candidate association: lower, used only to collect more evidence for a not-yet-usable guest
- usable display: higher, allowed to show `Returning Guest-0008?`
- stable lock/update: highest, allowed to update an existing stable profile

The UI should show weaker guest matches as tentative, for example `Guest-0008?`, until repeated evidence locks the label for that track.

## Profile Update Policy

Never append blindly.

For each candidate sample:

1. Check liveness and quality.
2. Check separation from students.
3. Check separation from other guests.
4. If matching an existing guest, check consistency with the guest centroid.
5. Reject near-duplicates unless the new sample is clearly higher quality and can replace a weaker sample.
6. Cap stored samples per guest, for example 8-12 plus one centroid template.
7. For stable profiles, replace weak samples instead of growing the profile.

Useful update cases:

- better frontal sample than the current weakest frontal sample
- new pose bucket that improves diversity without lowering consistency
- higher-quality sample collected after a long time gap

Bad update cases:

- low-quality crop that happens to match
- many almost-identical frames from one second
- sample close to two guest profiles
- sample close to a student identity
- PAD uncertain/spoof

## Profile Strength

Profile strength should explain whether the guest profile is useful, not whether the system knows the person.

MVP formula:

```text
profile_strength =
  35 * quality_component
+ 20 * useful_count_component
+ 15 * diversity_component
+ 15 * consistency_component
+ 10 * separation_component
+  5 * freshness_component
```

Component meanings:

- quality: average/top accepted sample usefulness
- useful count: saturates after about 5-8 useful non-duplicate samples
- diversity: frontal coverage first, then useful pose/lighting/time variation
- consistency: accepted samples cluster around centroid and have low outlier spread
- separation: centroid is clearly separated from students and other guests
- freshness: recent sightings within retention window

Suggested states:

- `temporary`: track-local only, no saved profile
- `candidate`: saved briefly, but not trusted for strong return labels
- `usable`: can be matched as a returning guest with strict margin
- `stable`: strong enough to update only with clearly better/diverse samples
- `expired`: ignored for matching and ready for cleanup

Promotion starting point:

- `candidate`: at least 2 clean samples across at least 1 second, no student conflict
- `usable`: profile strength >= 60 and at least 3 useful non-duplicate samples
- `stable`: profile strength >= 80 and consistent over multiple sightings or time-separated samples

Again, calibrate these on local video.

## Offline Template Quality Report

The profile-quality layer is the first safe step toward self-improving templates because it reads current embeddings without mutating live behavior. Run:

```powershell
python tools\rate_identity_profiles.py --json
```

Useful options:

- `--guest-memory PATH`: rate a specific guest-memory JSON file.
- `--enrollment PATH --include-enrollment`: include enrolled identities and compare guest profiles against them.
- `--label Guest-0001`: inspect one profile.

The report answers:

- profile score out of 10 and status (`candidate`, `usable_but_incomplete`, `strong`, `confusion_risk`)
- best sample indices and recommended curated indices
- duplicate groups and outlier sample indices
- missing capture goals such as `better_frontal`, `side_or_three_quarter`, `clearer_lighting_or_sharper_crop`
- nearest competing identity and separation score

Enrollment metadata:

- New guided/live enrollment saves optional `samples` beside legacy `embeddings` in the enrollment registry.
- Each new sample can carry quality/usefulness, liveness, pose bucket, face size, frame/time, source track, blur/brightness, and AdaFace `embedding_norm`.
- The old `embeddings` list remains the matching source and backward-compatible import/export shape; `samples` is additive metadata for rating and curation.
- Quick track registration now also writes one metadata-rich enrollment sample when the current snapshot has the fields.

Current limitations:

- Pose/lighting coverage depends on stored metadata; older guest samples may only have `pose_bucket="unknown"`.
- AdaFace norm is relative until calibrated on local camera samples.
- Older enrollment JSON/registry entries store embeddings only, so old profiles can assess cohesion/separation but not pose/lighting coverage until they are recaptured or refreshed.

## Pipeline Integration

Likely integration points:

1. `DoorwayPipeline.__init__`: accept optional guest memory store/manager.
2. `_identity_state()`: still assigns track-local `Unknown-N`, but guest memory may later replace it with `Guest-0008`.
3. `finish_batched_identity_resolution()`: after student `EnrollmentStore.match()` and `_update_decision_from_match()`, run guest matching/update only if the student decision remains unknown/hold.
4. `TrackSnapshot`: add optional guest fields later only if the UI needs them. Avoid expanding snapshots until the backend behavior is proven.
5. Runtime/server/desktop: expose list, rename, delete, clear, enable/disable, retention settings.

Do not run a second SCRFD/AdaFace path for guests. The guest layer should consume the same observation already produced for student matching.

## MVP Build Order

Implementation status: the store, scoring, retention, shared-observation pipeline integration, runtime persistence, profile UI, and deterministic tests are present. Candidate-window/update behavior lives directly in `GuestMemoryStore` and the pipeline rather than a separate `GuestMemoryManager` class. A dedicated repeated-visitor replay/evaluation harness and real-camera threshold sweep remain open; `tools/rate_identity_profiles.py` covers only offline profile inspection.

1. Add `GuestMemoryStore` and pure unit tests for serialization, backend compatibility, matching, duplicate checks, and retention cleanup.
2. Add sample usefulness and profile strength functions with deterministic tests.
3. Add `GuestMemoryManager` for rolling per-track candidate windows and profile updates.
4. Integrate guest matching after student matching in the batched identity path only.
5. Mirror the integration in the single-step path if still needed.
6. Add desktop/server controls behind `guest_memory.enabled=false` by default.
7. Add a local evaluation tool that replays video, stores guest-memory events, and reports return-match precision/false merges.

## Validation Plan

Create a harness before enabling the feature by default:

- replay local camera clips with known repeated unknown visitors
- record every accepted/rejected guest sample with reasons
- report false guest merges, missed returns, duplicate inflation, and student-conflict rejections
- sweep thresholds for match score, top-two margin, duplicate similarity, centroid consistency, and sample usefulness
- compare profile strength over time against visual review

Useful outputs:

- `output/guest_memory/events.jsonl`
- `output/guest_memory/profiles.json`
- optional debug crops only when explicitly enabled
- summary CSV with profile state, strength, sample count, duplicate rejects, outlier rejects, and match margins

## Main Open Questions For Deep Research

- Whether AdaFace feature norm can be safely exposed and used as an extra quality signal in this codebase; if used, calibrate the norm on local SmartCampus camera data instead of assuming paper-scale values.
- Whether adding MagFace/SER-FIQ/CR-FIQA/OFIQ gives enough value over current FaceQualityGate plus embedding consistency.
- Better starting thresholds for open-set guest matching with AdaFace cosine similarity.
- Best retention defaults for campus use.
- Whether guest profiles should be room-scoped, camera-scoped, or global.
