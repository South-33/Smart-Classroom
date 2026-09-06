# Passage detection

This file is the current engineering entry point for SmartCampus doorway passage detection. Historical research reports and frozen candidates are evidence, not alternate production implementations.

## Production path

Production has one passage implementation: frozen **V30**. Root `config.json` controls whether passage is enabled, whether events are shadow-only, the two PersonViT artifact paths, and the installed inside/outside handoff zones. The production config intentionally has no passage mode switch and no live copies of research thresholds. `smartcampus.config` rejects retired passage keys rather than silently selecting an older detector.

The live causal chain is:

```text
1080p A+B camera frames
  -> YOLO26n person detections
  -> camera-local SFSORT raw tracks
  -> sparse PersonViT crops for active tracks
  -> camera-local PersonViT stabilized track IDs
  -> endpoint-envelope + raw-lineage continuity evidence
  -> cross-camera appearance, timing, physical entry/exit, dedup, and ambiguity gates
  -> PassageReconciler
  -> confirmed entry/exit + exact-track identity linkage
```

The frozen semantics live in `v30_profile.py`; `v30.py` contains the reusable V30 primitives; `v30_runtime.py` adds only bounded long-lived state; and `personvit_tensorrt.py` owns production PersonViT inference. `logic.py` still contains shared passage data types, reconciliation, recording geometry, and historical baseline detectors used by replay/validation. `HandoffTransitionDetector` is not selectable production behavior.

## Identity boundaries

Do not collapse these identifiers:

- **Raw SFSORT ID** is camera-local tracker output. It may provide causal lineage timing/geometry, but it is not trusted as durable person identity.
- **V30 stable ID** is a camera-local PersonViT-stabilized track identity used by passage matching.
- **Face identity** is the independent accepted enrolled identity. It may resolve a passage only through the exact saved raw/stable endpoint mapping; nearest-person or nearest-time relabeling is forbidden.

A confirmed handoff may expose a provisional name on the exact opposite-camera track. That is display/attendance linkage, not face recognition and not access authority.

## Bounded live execution

Production remains latest-only at the camera cadence. V30 does not create a frame backlog or wait for a larger batch.

- PersonViT embedding interval: 100 ms per raw track.
- Maximum PersonViT batch: 8 crops.
- PersonViT source appearance history: 10 s.
- Feature observations used by the physical gates are pruned on a short rolling horizon.
- Galleries, raw/stable histories, delayed evidence, and identity mappings are pruned in the long-lived runtime.
- When no people are tracked, V30 performs no PersonViT inference.

The TensorRT wrapper verifies the frozen ONNX SHA, TensorRT major/minor compatibility, engine SHA, engine byte size, input/output contract, and manifest before serving inference. The frozen PersonViT model SHA256 is `2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23`.

## Recorder coverage

Automatic recording stays separate from passage truth. Normal policy is 2 FPS paired background and 15 FPS paired event recording.

High-FPS coverage can start from a **candidate-independent doorway-near person signal on either camera**. The signal uses camera-local person geometry saved by the engine. Inside pose remains a compatibility signal because production inside pose is already doorway-gated. Outside pose by itself is deliberately insufficient because the outside pose path is broad; ordinary distant hallway walk-bys must not become 15 FPS events merely because a person is visible.

Passage pending/confirmed state can still extend an event, but it is no longer the only path to full-rate entry coverage. Recorder health degradation/suspension remains fail-closed and never feeds passage decisions.

## Frozen V30 evidence

Canonical frozen candidate:

- `pipeline/validation/experiments/passage_research/frozen/candidate_v30_ignore_preexisting_active_arrival.json`
- candidate SHA256 `bce6c857e6d68312f77d2bab9e1e5f19bbd2424bde6d19c822a1e9d3d3be29c7`
- candidate ID `passage_personvit_v30_ignore_preexisting_active_arrival_dev`

Touched synthetic development, 120 worlds / 114 truth occurrences:

- 97 / 114 matched, 85.09% recall, 100% precision.
- Entry: 56 / 66 = 84.85% recall.
- Exit: 41 / 48 = 85.42% recall.
- Crowded patterns: 34 / 42 = 80.95% recall.
- 0 false events, 0 wrong-person links, 0 wrong-direction events.
- Aggregate false-event Wilson upper 95%: about 3.81%.

This is development evidence, not installed-camera certification.

Real falsification evidence available before promotion:

- Sep-6 reviewed background holdout: 18 noncrossing sessions, about 1.496 camera-pair hours, 0 V30 false events and 0 wrong-direction events. It contains no positive crossings and therefore says nothing about recall.
- Touched archival batch 2, after a post-replay truth correction: 4 true events, 0 false events, 0 misses. The corrected truth is development-contaminated and must never be called acceptance evidence.
- Independent Market appearance transfer for the physical exit gate: 51 / 51 true exits and 0 / 10 false events. This is sample-limited component transfer, not end-to-end site acceptance.

## Jetson qualification already completed

After production promotion, the live Jetson passed a 120 s idle/quiet-doorway soak with V30 and the updated recorder active:

- pair rate median about 29.97 FPS, 30 FPS target;
- no service PID or restart changes;
- no camera reader restart/reconnect and no ring exhaustion;
- engine RSS growth after stabilization about 55.8 MiB (within the 256 MiB soak gate);
- minimum available memory about 2.06 GiB;
- max temperature 58.6 C;
- max board power 10.18 W;
- recorder healthy at 2 FPS background with zero writer drops;
- no runtime failure logs.

Hot standalone PersonViT TensorRT timings after startup warm-up were about 5.0 ms B1, 5.5 ms B2, 14.0 ms B4, and 17.7 ms B8. The quiet-doorway soak did not exercise sustained person-load PersonViT work, so it does not replace the remaining representative person-load qualification.

Handoff verification: repository Python static analysis passed and the full configured Python test suite completed with **813 passed, 1 skipped** on Sep 7, 2026.

## Remaining certification gate

V30 is deployed, but **fresh representative real positive/crowded acceptance is still missing**. Do not claim that the deployed detector has passed this gate until the physical capture, blind truth freeze, candidate replay, and linkage review are complete.

Current pre-capture plan:

- `pipeline/validation/experiments/passage_research/frozen/sep07_controlled_real_acceptance_v5_promoted_v30.json`
- plan SHA256 `3798985ca65a8f41ec02d8807afc360ed552b1ccdfdd19c70e4c73c20573d80a`
- production config SHA256 bound by the plan: `6bfe54366fd98ec2b045f48ab2aa1c2850a3dec5543de6c7c406abe1c6dae847`
- installed replay-plan SHA256 `5c17cede57399ac22516fe09deb33a74dbc773caf593a93ef0db5e8029d27236`

The plan requires 12 supervised bouts at >=15 FPS across easy entry/exit, close followers, simultaneous opposite directions, pass-bys, approaches/retreats, and doorway-near noncrossings. Capture all bouts regardless of observed outcome. Blind truth may use only `camera_a.mp4`, `camera_b.mp4`, and `timing.jsonl`, must be exhaustively re-reviewed and frozen before V30 scoring, and must bind the controlled capture manifest and media hashes. Wrong-person review happens only after truth freeze. No threshold or rule may be tuned from this capture.

When people are physically ready, use:

```powershell
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 start
# perform all 12 bouts in the frozen v5 plan
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 stop
```

Do not start the helper before the people performing the bouts are ready; starting it intentionally changes recorder state. Do not stop it before all 12 bouts are complete.

After a real acceptance pass, inspect capture-time telemetry and run the remaining representative person-load throughput/latency/memory/power/thermal/recording check. A failed fresh acceptance set becomes development evidence and must not be reused as certification after tuning.

## Maintenance rules

- Root `config.json` is the only production policy. Do not add a second passage config or mode selector.
- Change `v30_profile.py` only by promoting a separately frozen and reviewed candidate; do not tune live production constants in place.
- Preserve causal timing and full camera-cadence observation semantics.
- Truth is independent of model inputs and candidate outputs.
- Score one-to-one by physical actor, occurrence, and direction. Wrong person, wrong direction, duplicates, and invented crossings are false events.
- Keep raw evidence, frozen plans/candidates/truth, capture manifests, and reproducible validation code. Delete disposable one-off probes rather than growing another passage research diary.
