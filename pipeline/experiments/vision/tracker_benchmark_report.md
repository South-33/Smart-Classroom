# SmartCampus tracker bake-off

Date: 2026-10-06

This experiment compares motion-only trackers for the SmartCampus physical-person continuity problem. It does not change the production tracker.

## Decision target

Priority order:

1. Avoid attaching an existing physical ID to the wrong person during close walking, crossing, and partial occlusion.
2. Recover cleanly after short detector gaps without unnecessary new IDs.
3. Retain enough detections for Passage/pose/recognition to work.
4. Keep association cost small relative to the existing YOLO + pose + Passage + face workload.

A brief missing track is safer than a confidently wrong physical identity.

## Data and fairness

The stress set is defined in `tracker_benchmark_manifest.json`. It contains 13 windows from six real SmartCampus recorder sessions, including crowded classroom scenes, close doorway walking, sustained overlap, three-person overlap, and a fresh 2026-10-06 recording. Historical Session 4 is also replayed separately.

YOLO26n person detections are cached once at confidence 0.05 and IoU 0.78. Every tracker receives the same detections in the same frame order. The live system is not touched.

The real recordings do not contain complete physical-person MOT ground truth. Aggregate coverage and ID counts therefore screen candidates but do not prove identity correctness. Association disagreements were inspected on the source pixels. A controlled crossing test supplies known identity truth.

## Final tuned candidates

- SFSORT: current production baseline.
- ByteTrack: high 0.25, low 0.05, new 0.30, buffer 90, match 0.80.
- OC-SORT: high 0.25, low 0.05, new 0.30, buffer 90, match 0.80, delta_t 3, inertia 0.2, Byte recovery enabled.
- TrackTrack: high 0.25, low 0.05, new 0.30, buffer 45, match 0.65, TAI 0.55, no GMC, no ReID.

The sweep covered 28 configurations before these were selected.

## Results

On 1,602 real frames with 17,798 cached detections:

| Tracker | Raw detection coverage | Tracker p95, laptop | 30-person synthetic p95 |
| --- | ---: | ---: | ---: |
| SFSORT | 51.25% | 0.40 ms | 0.30 ms |
| ByteTrack | 51.11% | 0.95 ms | 1.45 ms |
| OC-SORT | 51.58% | 1.60 ms | 2.49 ms |
| TrackTrack | 48.58% | 1.39 ms | 2.56 ms |

TrackTrack is more conservative, but the extra association cost remains small on the laptop compared with the neural inference stages.

In the controlled two-person crossing, with zero through three missing frames on one actor, ByteTrack, OC-SORT, and TrackTrack preserved both physical IDs in every tested case. SFSORT swapped both IDs in the clean crossing and all dropout cases.

The most useful real inspection was `door-b-009`: two people stand close together while a third person crosses in front. TrackTrack preserves the two established IDs through the occlusion and declines to confidently attach an existing ID to the foreground occluder. The other finalists show existing IDs being pulled onto the crossing person or re-assigned around that interaction. This is the failure mode SmartCampus considers more harmful than a short missing observation.

TrackTrack also disagrees with the other trackers more often in dense scenes. Manual inspection shows that some of those disagreements are deliberate conservative suppression rather than obvious identity errors, so majority-vote association is not a valid ground truth metric here.

## Recommendation

**Pilot TrackTrack without ReID.**

It best matches the project safety rule for identity continuity: prefer a temporary unknown/missing observation over carrying a known person's identity onto the wrong body.

Keep tuned ByteTrack as the fallback because it is cheaper and retains slightly more detections. OC-SORT is useful as an offline challenger but does not justify its extra cost on the inspected overlap behavior.

Do not add body ReID yet.

## Reproducibility caveat

The laptop currently has Ultralytics 8.4.95 while `pyproject.toml` pins 8.4.87. `tracker_sources.json` records the exact benchmark module hashes. Before TrackTrack is promoted to production, reconcile the dependency/version deliberately, rerun this replay, then perform a short Jetson live capacity and continuity pilot.
