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

## Archive-first blinded benchmark

The installed automatic-recording archive is large enough to support a real development benchmark instead of relying mainly on staged capture. A Sep-7 inventory found about 77.0 camera-pair hours across 9,501 sessions from Aug 17 through Sep 6, 2026.

Use `pipeline/validation/experiments/passage_research/archive_blind_benchmark.py` for candidate-blind archive selection. Before truth freeze it has a strict manifest allowlist (`started_at`, `finished_at`, `duration_seconds`, `target_fps`, `paired_samples`) and uses only those fields, media presence/size/hash, wall-clock coverage, and fixed deterministic stratification. It must not read passage state/output, recorder trigger/link metadata, track metadata, identities, or `samples.jsonl` before truth is frozen.

Current frozen development selection:

- `pipeline/validation/experiments/passage_research/frozen/archive_blind_benchmark_v1.json`
- selection SHA256 `9b922a22f3c3f562dcd8f4f6a8d6fa2e0ae9efdae8ac2c8df118fdce8992cadf`
- 12 candidate-blind 15-minute chronological windows = 3.0 hours of wall-clock coverage.
- All 60 truth-ready high-cadence sessions admitted by the same strict media contract = about 0.224 hours at 15 FPS.
- 107 unique sessions, about 3.278 GiB, with exact SHA256s for every selected manifest, A/B video, and timing file.
- The already reviewed Sep-4 local day, Sep-5 14:00-16:00 local slice, and Sep-6 07:00-08:30 local background holdout were excluded from this selection.

Truth review used only `camera_a.mp4`, `camera_b.mp4`, and `timing.jsonl`. All 321 truth-review files matched the hashes in the frozen selection. Candidate-blind uniform/peak review plus a second pass over every inside-camera motion excursion above a deliberately low pixel-motion threshold found no physical crossings in the independent portion of this selection.

Frozen independent negative truth:

- `pipeline/validation/experiments/passage_research/frozen/archive_blind_independent_negative_truth_v1.json`
- truth SHA256 `2b7125d62112c302e6e1bb12a534b3088bcd7f2572df43aa4b63922bf1d10a83`
- 12 chronological windows = 3.0 hours of candidate-blind negative video.
- 4 additional untouched 15 FPS sessions = 72.507 seconds of negative video.
- 0 truth crossings. This set supports false-event falsification only and provides **no recall evidence**.

The original 60-session high-cadence enrichment must not be treated as an independent set. After truth freeze, provenance review found that **56 / 60 sessions were already present in the Sep-5 development media set**. H001-H056 are therefore development-contaminated. The remaining H057-H060 sessions are independent of those earlier media copies, but their manifests show `retention_class=background`, no trigger reasons, no linked events, no event group, and zero people. Their 15 FPS cadence came from a 15 FPS background-recorder setting, the same override used by `controlled_capture_recorder.ps1`, rather than a passage-triggered event. Describe them as controlled-recorder-override negatives, not normal-policy high-rate passage captures.

After the negative truth was frozen, `archive_blind_v30_negative_audit.py` inspected the still-retained exact tracker metadata and fed zero-track rows through the actual production `V30PassageRuntime`. The reproducible local report is `output/experiments/passage_research/archive_blind_independent_negative_v30_audit_v1.json`, SHA256 `674cb31ee2045ab92e49704cc3ee29f8a5174b9a0834c151eeec16a04d189f2e`. Result: 15 / 16 independent units had replayable metadata, covering 9,597.31 seconds and 19,875 exact saved pairs, with 0 person-track observations and 0 V30 events. W001 remains video-only negative evidence because its raw `manifest.json`/`samples.jsonl` had already aged out of recorder retention before post-truth replay metadata was preserved. Do not turn that missing metadata into an inferred V30 result.

This benchmark materially strengthens quiet-background false-event evidence, but it does not expose a real V30 failure family and does not justify V31 tuning. More importantly, it confirms that the available untouched archive does not close the positive/crowded recall gap: the useful high-rate positive archive material had already been touched during development. Fresh supervised positive/crowded capture remains necessary for independent end-to-end recall certification.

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

Current verification: repository Python static analysis passed and the full configured Python test suite completed with **838 passed, 1 skipped** on Sep 7, 2026.

## Remaining certification gate

V30 is deployed, but **fresh representative real positive/crowded acceptance is still missing**. Do not claim that the deployed detector has passed this gate until the physical capture, blind truth freeze, live-output score, secondary V30 replay, and linkage review are complete.

Current pre-capture plan:

- `pipeline/validation/experiments/passage_research/frozen/sep07_controlled_real_acceptance_v7_powered_live_v30.json`
- plan SHA256 `c8ad980d1d686a27f5b898204f623d520efcaf1336556854ac0453bd97c48457`
- production config SHA256 bound by the plan: `6bfe54366fd98ec2b045f48ab2aa1c2850a3dec5543de6c7c406abe1c6dae847`
- installed replay-plan SHA256 `5c17cede57399ac22516fe09deb33a74dbc773caf593a93ef0db5e8029d27236`

V6 was retired before any capture because 10 planned true crossings were statistically too small for the project's own false-event safety rule: with zero false events, a two-sided 95% Wilson upper bound does not fall to 5% until 73 emitted events. V7 keeps the same frozen production candidate and blind protocol but expands the controlled session to 100 planned true crossings across easy entry/exit, close-following entry/exit, and simultaneous opposite-direction cases, plus 20 crowded noncrossing repetitions. At the 80% recall floor, a zero-false-event run should emit about 80 true events, which clears the 73-event minimum with margin. The evaluator now reports Wilson intervals and rejects an underpowered plan before truth review.

Capture every frozen block and repetition regardless of observed outcome. `controlled_capture_recorder.ps1 start` now freezes the exact acceptance-plan ID and SHA256 into recorder state before changing recorder policy; the final capture manifest carries that binding, plus the exact Jetson hashes for the frozen production config, PersonViT model, V30 sources, engine, and recorder sources; both blind-review preparation and scoring reject a different plan or deployed runtime. Blind truth records exact completed repetition counts for the scripted stress blocks; negative actions are verified through those counts plus exhaustive full-capture review rather than pretending each action is a separate recorder segment. The capture is invalid if the recorder reports writer drops or timing coverage gaps. Blind truth may use only `camera_a.mp4`, `camera_b.mp4`, and `timing.jsonl`, must be exhaustively re-reviewed and frozen before `samples.jsonl` or any production passage output is opened, and must bind the controlled capture manifest and media hashes. Wrong-person review happens only after truth freeze. No threshold or rule may be tuned from this capture.

The actual 30 FPS production V30 output remains the primary acceptance score. The recorder preserves the engine's recent event ring plus a monotonically increasing `event_history_total` in the hash-bound `samples.jsonl`. After blind truth is frozen, the scorer proves that every counter increase is represented by newly observed run-scoped event IDs, rejects ring rollover loss or an engine/candidate/mode change, and scores every confirmed live event in the capture. `controlled_v30_replay.py` still reuses the actual production `V30PassageRuntime` and mirrors its 100 ms PersonViT scheduler, but >=15 FPS saved-track replay remains a secondary consistency check because it cannot recreate unsaved 30 FPS tracker observations.

Before people are physically ready, the read-only preflight may be run without changing recorder policy. It verifies the frozen plan/helper binding, every deployed Jetson dependency, an inactive controlled override, and a clean healthy background recorder state. Then, when the participants are in position, start the controlled capture:

```powershell
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 preflight
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 start
# perform every repetition of all 9 blocks in the frozen v7 plan
pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 stop
```

Do not start the helper before the people performing the bouts are ready; starting it intentionally changes recorder state. Do not stop it before all V7 block repetitions are complete.

After `stop` produces a valid capture manifest, prepare the human-review inputs with `controlled_blind_review.py`. The helper verifies the manifest-bound hashes and copies only `camera_a.mp4`, `camera_b.mp4`, and `timing.jsonl` into an isolated review directory before generating any motion index or contact sheets; the session manifest and recorder samples are never materialized there. Its generated truth file is an unfrozen working template, so the reviewer must still watch the full paired footage, complete both exhaustive passes, and truthfully set the freeze fields before any candidate-output scoring.

After a real acceptance pass, inspect capture-time telemetry and run the remaining representative person-load throughput/latency/memory/power/thermal/recording check. A failed fresh acceptance set becomes development evidence and must not be reused as certification after tuning.

## Maintenance rules

- Root `config.json` is the only production policy. Do not add a second passage config or mode selector.
- Change `v30_profile.py` only by promoting a separately frozen and reviewed candidate; do not tune live production constants in place.
- Preserve causal timing and full camera-cadence observation semantics.
- Truth is independent of model inputs and candidate outputs.
- Score one-to-one by physical actor, occurrence, and direction. Wrong person, wrong direction, duplicates, and invented crossings are false events.
- Keep raw evidence, frozen plans/candidates/truth, capture manifests, and reproducible validation code. Delete disposable one-off probes rather than growing another passage research diary.
