# Engineering notes

Keep only facts here that are expensive to rediscover and easy to undo by mistake. Code structure, command lists, and file descriptions do not belong here.

Passage-specific architecture, evidence, occupancy semantics, and acceptance live in [`docs/passage.md`](passage.md). That file is the sole passage work contract and owns the lessons from retired designs. Keep cross-cutting inference, recognition, recording, and scheduler rules here.

Camera facts live in [`cameras.md`](cameras.md). Jetson operation and hardware limits live in [`../jetson/jetson.md`](../jetson/jetson.md).

## Production rules

### One inference owner

The production engine owns both cameras and all live models. Terminal UI, desktop UI, recorder, remote access, and telemetry use IPC. Running a second camera or model owner on the Orin has caused allocator and contention failures even when each process fits by itself.

Replay and serious validation reuse the production code under `pipeline/src/smartcampus/`. A reference implementation can screen an idea, but it does not prove production behavior.

### Live state has one owner

The engine publishes `status.presence` as the current room snapshot from the usable
inside-camera tracks. It has no history and distinguishes unavailable from an empty
room. Desktop, terminal, Attendance "inside now", and room automation consume that
projection rather than independently merging track, attendance, or passage state.

Attendance SQLite is persisted known-person observation history, not live occupancy.
Recording `samples.jsonl` is the exact-frame evidence source; never reconstruct
recording metadata from the lower-rate status document. Historical recordings and
attendance rows may retain passage linkage for replay compatibility. Production now
runs the anonymous Passage successor in `pilot` mode, so `status.passage` carries its
candidate/runtime evidence, but Passage still owns no occupancy. `status.presence`
remains the independent live room projection. If Passage later becomes the qualified
off-screen occupancy owner, make that ownership transfer explicit in the status
contract rather than merging two live ledgers.

### Fresh camera pairs, no backlog

While both cameras are healthy, production work is a fresh A+B pair. The scheduler keeps only the newest unconsumed frame from each camera. Single-camera work is allowed only after the peer reader is explicitly down.

Do not add FIFO buffering or wait across camera ticks to fill larger model batches. Keep BLAS and OMP at one thread in the engine. Small tracker matrix operations lose throughput when native libraries oversubscribe the Orin CPU.

### Track broadly, run pose on the shared frame

The live human path is:

```text
YOLO26n Detect -> SFSORT -> shared-frame YOLO26n-pose -> face opportunity -> deferred AdaFace
```

That line describes current production execution and the upstream identity boundary. SFSORT owns ordinary camera-local physical association; recognition may attach only a short-lived, face-backed provisional appearance label after association ambiguity. The Passage pilot consumes camera-local SFSORT lifecycle plus the already-produced bbox/pose evidence directly; it does not use a learned body-identity model or make identity a Passage feature. `ContinuityOwner` remains an optional boundary for other experiments rather than a requirement of the pilot. Only face recognition may create or restore a hard enrolled identity.

There is no inside-only distance gate for pose. The active YOLO-pose backend is a shared full-frame model, so once a camera has tracked people it processes that camera frame and associates returned keypoints back to the existing SFSORT boxes. Do not reintroduce a bottom-edge or doorway-specific pose eligibility rule as a passage optimization. Passage may later use bbox scale or pose geometry as a cheap trigger for its own bounded sequence processing, but that must not change whether pose runs.

Before YOLO, the inside stream uses a bounded sparse signal gate with hysteresis. It suppresses detector, tracker, recognition, and passage observations only after three frames are both very dark (p75 luma below `20`) and nearly flat (p95-p5 contrast below `12`). Each sparse luma sample averages four nearby pixels first, so red/chroma sensor speckle does not masquerade as real scene structure. Three frames with either usable light (luma at least `24`) or visible structure (contrast at least `16`) restore inference. Preview, adaptive metering, and the cheap signal check continue every frame; the outside stream remains eligible, and a suppressed frame never advances the inside tracker with synthetic empty evidence. Room power treats the suppressed inside stream as unavailable and pauses rather than starting an empty-room countdown.

Detector side `640` is intentional. `608` lost the rear overlap track.

### Tracking is YOLO-only and fail-closed

SFSORT receives only base YOLO26n class-0 person boxes, their detector confidence, and its own prior track state. Pose keypoints, face recognition, identity labels, PAD, camera exposure state, and preview settings never enter association. Camera exposure can affect tracking only indirectly by changing the pixels YOLO sees. The tracker advances only on frames that actually went through YOLO; a slower detector does not create synthetic empty tracker updates.

Production uses two detector tiers for people. `track_high_thresh=0.30` and `new_track_thresh=0.30` govern normal association/new IDs. `track_low_thresh=0.05` is recovery evidence for an existing ID only: a `0.05-0.30` person box may rescue a track but may not start one. The root `person_confidence=0.18` still governs ordinary/auxiliary evidence; the detector adapter lowers only the person rows handed to SFSORT. If YOLO emits no person box, SmartCampus does not synthesize or coast a visible box through the gap. That is intentionally conservative against ghost occupancy.

New IDs are created only after existing tracks have completed both association passes. A would-be new box is suppressed when it overlaps an active person by IoU >= 0.50 or when at least 95% of the smaller box is contained inside the other box. This prevents YOLO full-body/partial-body duplicates from becoming competing IDs. Do not replace this with broad NMS or looser matching: during real person-person overlap, the system should prefer temporary uncertainty/new identity over carrying a known identity onto the wrong body.

### Body continuity is shared and provisional

Production uses SFSORT for camera-local physical association and the recognition owner for a short-lived, CPU-only appearance recovery cue after association ambiguity. That cue is provisional: it cannot create an enrolled identity, change SFSORT matching, or become a Passage feature. Face verification remains the only path to a hard enrolled name. Learned Body ReID and PersonViT were removed from the active repository/runtime rather than kept as an always-disabled feature flag.

When a new same-camera track is geometrically plausible against a recently face-verified retired track, `appearance_recovery_candidate` carries only source track IDs for a short evidence window. The automatic recorder may promote that window under `continuity_rescue_candidate` so later face truth can be reviewed. This evidence path does not grant identity by itself.

Historical learned-ReID and V30/V32 experiments are preserved in Git/archive history, not the production package. A future learned fallback should be introduced only for a demonstrated residual that the current tracker + cheap cue cannot handle, and should be evaluated as a new bounded feature rather than reviving the retired queue/model stack.

### Pose reuses the detector camera tensor

Both cameras are already prepared as 384x640 detector frames. YOLO-pose consumes that same normalized CUDA tensor after the detector instead of rebuilding person crops, resizing tiles, packing a grid, uploading it again, and carrying tile transforms back to source coordinates. The detector/tracker still owns person existence and track identity; YOLO-pose can only attach landmarks to an existing track.

The Jetson pose engine is dynamic B1/B2 with fixed production geometry 384x640. If both streams currently have tracked people, one B2 forward handles both camera frames. If only one stream has tracked people, the detector's prepared tensor is sliced to B1. Never wait for a second stream to fill a batch. The dynamic engine exists for B1/B2 switching, not arbitrary production image shapes.

YOLO-pose runs at person confidence `0.01` because upstream YOLO26n/SFSORT already establishes which tracks matter. Full-frame pose candidates are matched one-to-one to current SFSORT boxes. A pose candidate never creates a person, replaces a tracked box, or enters association. The downstream landmark confidence floor remains `0.45` for face geometry.

The active face path gets pose flicker tolerance from the pose owner, not from a second timer: `TopDownPoseTracker` may reuse a valid pose for at most two pair ticks while the same tracker observation remains visible. The separately implemented `ContinuityOwner` has a measured 200 ms capture-time recent-pose halo for optional downstream experiments; the current Passage runtime does not need that owner; no learned Body ReID path exists in the active runtime. Do not activate duplicate state merely to mirror old passage experiments.

### Fixed camera GPU launches

Jetson detector and frame-pose TensorRT execution uses fixed CUDA graphs for supported B1/B2 camera tensors. Each shape owns a context and stable input/output buffers; contexts within one model share activation memory and must execute serially. Retain the original backend for unsupported geometry. This adds 263.4 MiB of activation workspaces plus graph/context/buffer overhead. Sep-14 checks found exact raw outputs for random/zero inputs and repeated B2/B1 camera-slice switching; all three recorded workload gates passed with identical track, face-check, identity-outcome, and pose-path summaries. Throughput rose from 71.51/71.77/66.56 to 77.27/77.26/70.75 pairs/s (easy/entry/sustained), while synthetic 30-track core p95 fell from 17.46 to 15.45 ms. These are bounded Jetson comparisons, not an accuracy guarantee for unseen crowds. Keep the latest-only scheduler and deferred recognition policy below; forcing six recognitions onto each synthetic tick still costs about 59 ms.

Repeated sustained-scene runs kept the checked behavior and reached 70.03/70.21 pairs/s with 22.01/22.09 ms p95. Do not claim uniformly improved worst-case latency: replay still exposed isolated 176-182 ms cycles. Added GC attribution caught a 158 ms collection pause in video decoding near the same point on a diagnostic repeat; Python cleanup can be charged to whichever stage it interrupts. The profiler reports this without disabling collection or changing production policy.

### Recognition waits for observation slack

Pose first produces a cheap face opportunity. Each track keeps its best pending opportunity. AdaFace drains at most one ready B2 batch when no fresher A+B pair is waiting.

AdaFace B2 is the live sweet spot. B3 and B4 improve per-face throughput but take too much hard-scene slack. B1 remains the fallback for one face.

Passive presentation-attack detection (PAD) is inserted between the pose face opportunity and AdaFace, but it does not become another camera-tick model. The qualified candidate is MiniFASNetV2 with its original 2.7x source-space crop at 80x80. Jetson compute qualification has passed at both the 918 MHz production clock and the accepted 816 MHz fallback. Production now runs PAD in `enforce` mode. A single strong spoof sample is only suspicious; identity is blocked only after two independent attack scores reach `0.995` at least 150 ms apart. Ambiguous or unavailable PAD evidence fails open to the existing identity quality gate rather than becoming a false rejection.

When PAD is enabled for validation, the ancillary priority is camera -> PAD -> AdaFace -> enrollment. Service at most one ancillary model call per scheduler opportunity, then re-enter the camera scheduler. Never chain PAD and AdaFace merely because no pair was ready before PAD started, never wait to fill a PAD batch, and never run PAD concurrently with the detector/pose CUDA work on another stream. The qualified PAD cap is B6: whatever is ready (B1-B6) runs immediately, so the cap adds no wait-to-fill behavior.

PAD uses the raw expanded camera crop, not the 112x112 aligned AdaFace image. Once a track reaches a decisive PAD state, stop preparing new PAD crops for it. A strong bona-fide sample can mark the track live immediately; one strong spoof sample is only suspicious and a second independent high-score sample is required before `spoof`. Ambiguous or unavailable evidence is never called spoof. The pre-enforcement live shadow history contained 208 MiniFAS checks with zero suspicious/spoof outcomes; the highest observed attack score was 0.994 against the 0.995 hard threshold. This supports false-reject safety on the observed live camera traffic, but it is not a claim that every phone replay attack is detected; exact-camera attack coverage should continue to be expanded.

The detector's already-produced TensorRT rows may retain `cell phone`, `laptop`, and `tv` boxes as bounded auxiliary evidence before person-only filtering. Device overlap can prioritize which PAD candidate runs first, but it is not itself a rejection rule.

PAD telemetry must keep preparation and model cost separate. `anti_spoof_prepare_ms` is per-camera crop preparation on the observation path; `anti_spoof_ms` is deferred model execution. Desktop Health owns the operator view: current live/check/fake counts, latest per-camera scores, thresholds, runtime, and aggregate timing. Trace keeps the longer per-stage timing view, while replay pair logs expose bounded score/timing evidence for validation. Persistent health history may contain only aggregate PAD health, never identity, frame pixels, or track-level history.

Preview skeleton rendering is an operator diagnostic, not part of inference. Production preview defaults are boxes on, names on, pose skeleton off. Enabling/disabling the Pose checkbox must never change pose inference or the recognition path.

SCRFD is for guided enrollment and reference evaluation. A resident live pose-to-SCRFD fallback increased tail latency without improving accepted target identity in the checked identity recording.

The live pose face geometry floor is 20 px eye separation with the current confidence, span, and nose-offset checks. Raising it to 24 or 28 px lost useful identity frames without saving meaningful compute.

### Enrollment is allowed to finish later

Hosted enrollment captures seven guided poses in the browser. The browser writes a high-quality source JPEG and a max-720px processing JPEG from the same capture canvas. The source is the provenance and rebuild copy. The smaller derivative is the normal Jetson input.

Browser guidance is latest-only: preload the guide, warm MediaPipe before enabling capture, keep preview video at the camera's negotiated rate, and target at most 30 distinct camera frames per second for MediaPipe to avoid phone heat and throttling. Sweep capture adds no pose-hold timer or inference queue, but a retained frame must meet the same `stability <= 0.05` bound used for Jetson browser-pose trust. The saved source must be the same frozen canvas the tracker evaluated; never apply an analysis result to a later live video frame.

Media preload events are hints, not enrollment gates. Name submission remains immediate; only starting capture waits for a composited camera frame and a warmed tracker. Camera permission and model download have bounded, visible failure paths, and late camera streams are stopped.

The browser down-pose target is intentionally a mild -20 to -14 degrees; the Jetson SCRFD plausibility band remains -34 to -10 degrees because the same frame can shift several degrees across MediaPipe and SCRFD runtimes.

Convex and R2 verify source media before the local identity store changes. If the processing derivative is missing, corrupt, unsupported, or fails enrollment quality, the Jetson retries once from the verified source image.

Enrollment SCRFD and AdaFace both use B2+B2+B2+B1 for seven frames. Live camera work always wins GPU scheduling. A harder doorway scene should delay enrollment rather than create camera backlog.

Suspending an identity is not deletion. `enabled=false` removes it from future matching and bumps the store revision, while keeping embeddings, provenance, and the profile image. Re-enrollment preserves that administrative state.

### Preview, recording, and telemetry stay off the hot path

The engine publishes one annotated display preview and a clean 960x540 recording source on client demand. Clients do not redraw or reopen cameras. The live preview may EMA-smooth only its rendered track rectangle (`preview.bbox_smoothing_beta=0.45`); tracker state, recognition crops, passage geometry, recording metadata, and pose-debug boxes stay on exact raw coordinates. Enabling the pose overlay resets the preview rectangle to raw geometry so debugging never sees a cosmetically filtered track.

Recording samples the existing full-HD camera-ring lease before expensive work: clients call `request_recording_pair` at their save deadline, and the publisher releases unrequested frames before resize, IPC copy, or track/pose serialization. Requests coalesce into one change token, never a frame queue. A retry is bounded to camera cadence; the recorder requires a request acknowledgment and matching A/B dispatch/run IDs before accepting the exact pixels and metadata. The worker remains latest-only and releases leases even on failure. Keep one demand-based path, not selectable push/pull recording modes. Encoding consumes owned IPC snapshots on its existing bounded low-priority worker, so slow storage cannot retain camera-ring leases. The inside-camera signal gate is also the recording gate: when that exact frame is too dark/flat for inference, the engine does not retain its full-resolution recorder lease and the publisher writes a cached synchronized explanation frame with `recording_available=false`, the low-light reason, and the exact signal metadata. The explanation is burned into the placeholder pixels so every existing playback client shows why footage is absent without another transport/UI protocol. This preserves A/B sample indices without archiving unusable camera pixels.

A completed Sep-14 demand-based five-minute recording held 4,480 unique engine-dispatch pairs over 299.886 seconds (14.936 pairs/s), with monotonic source times on both cameras, 66.72 ms median / 86.63 ms p95 / 137.92 ms maximum source gaps. This verifies bounded sample cadence and exact engine pairing on that capture; it does not promise that every 15 FPS deadline is met.

Recording IPC readers return read-only arrays backed by their owned `read()` bytes, not views of mutable shared storage. Preserve that ownership when removing copies: snapshots must survive ring-slot reuse. Sep-14 Jetson paired 960x540 reads fell from 1.255 to 0.950 ms p50 after removing the redundant second copy; this saves recorder-side memory traffic, not measured inference time.

Desktop recording review does not change the recorder codec or open another camera path. Physical recorder files are implementation segments, not user-facing clips: the recorder rotates files because `VideoWriter` FPS is fixed per file, shorter files are safer after crashes, and retention can delete old media granularly. The desktop stitches those segments into one logical day timeline and collapses physical event chunks by recorder `event_group_id` before rendering them. Passage events inside one group are expandable child branches rather than extra top-level rows. This organization is desktop-side metadata work only; do not add inference or video decoding just to make the list look cleaner. The viewer scrubs across low-FPS background and high-FPS activity without exposing ordinary file boundaries. A real gap in saved coverage must remain a gap: playback may continue at the next segment, but the UI must say how much time was not recorded instead of silently jumping. When the recorder health gate suspends recording, annotate the closed manifest once with the root suspension reason so future playback can explain the gap after logs rotate. Gate on direct recorder/capture/resource faults, not a correlated inference-throughput dip: Sep-7 installed-camera telemetry showed low throughput persisted after recording stopped while camera-ring exhaustion stayed zero. Keep engine-down, camera-ring backpressure, critical-memory, and thermal protection fail-closed; persistent telemetry owns throughput reporting.

Recorder startup, interrupted-session recovery, and retention must scan recording manifests as a stream rather than materializing the full archive. The Sep-8 controlled-capture preflight found that loading about 10,000 full manifests at once left the recorder around 310 MiB RSS, above its 256 MiB `MemoryHigh`, and the video-writer thread stalled in memory-high reclaim while its bounded queue dropped pairs. Streaming the same archive kept the restarted recorder around 80 MiB with fresh sources and zero writer drops. Keep the recorder memory limits; do not hide this failure by raising `MemoryHigh`. Because even the streaming scan can take several seconds on the accumulated archive, a restarted recorder must restore its persisted audit deadline and publish `mode=starting` before scanning; otherwise the old process's final `stopped` status can make a healthy restart look dead. Periodic retention must also stay off the sampling/control thread. A Sep-10 five-minute audit had a 7.634 s source gap near 04:22:54 and ordinary recording showed a 6.448 s gap near 04:52:54, exactly one 30-minute retention period later; a live archive sweep itself took several seconds. Retention now runs on a dedicated worker, protects the active session, and exposes run timing in recorder status so maintenance cannot silently consume sample deadlines.

The remote bridge keeps at most two saved-video decoders, one per recorded camera, and a synchronized review tick decodes A then B serially rather than in parallel. The desktop pauses live preview requests while Recordings is open. Saved Boxes/Pose/Names switches operate on stored sample metadata only and must not send overlay commands to the live engine. Rapid moment clicks are latest-first: coalesce the UI click burst before seeking and supersede stale desktop frame-pair work before it unnecessarily fetches the second camera. Keep the active A/B decode serialized and never replace this with an unbounded queue or parallel review decode. Keep review work bounded and lower priority than the engine rather than making saved media easier to play by increasing recorder cost.

Desktop day catalogs request `include_days=false`: the date input already owns navigation, and discovering every archive date rereads unrelated manifests. Keep the default date list for older clients, but never require it for day review or silently replace an explicitly selected empty day. A Sep-13 Jetson spot check on Aug-25 preserved all 23 recordings while the library call fell from 3.301 s to 0.118 s; the deployed HTTP path returned in 0.127 s and its unchanged revision response in 0.057 s (412 bytes). This is one historical-day check, not an archive-wide latency guarantee.

Desktop attendance caches are bounded and owned by the mounted connection: show cached day/month data immediately, revalidate on return, ignore obsolete responses, and keep background polling serial. A failed refresh preserves available data with a visible error; an initial failure must settle as unavailable rather than leave a spinner or claim zero observations. Live preview may retain its last frame during reconnect only with an explicit stale overlay; changing connections clears it.

The attendance calendar reads `/api/v1/attendance/calendar` for monthly dates/labels; detailed journal and recording evidence requests cover only the selected day. The bridge keeps a disposable compact manifest index under `~/.cache/smartcampus/attendance-calendar`, invalidated by manifest size/mtime and `CATALOG_SEMANTICS_VERSION`, and projects journal labels directly in SQLite. Keep this index separate from the authoritative journal and reuse recording-browser evidence semantics. Daily recording evidence also invalidates by manifest revision, including retention and corrections, rather than repeatedly rebuilding on a short timer. Sep-13 Jetson checks: the old cold monthly overview took 3.26s; the persisted compact index took 227ms, with calendar HTTP responses of 206â€“267ms and 625 bytes. Emptying the index requires a first rebuild; these are observed timings, not a latency guarantee.

### Agent-first recorded-video investigation

Use `.\dev.ps1 validate video inspect` as the shared image-review front door. First use `catalog --root <recordings> --interesting-only` to rank sessions from compact metadata. `inspect --session <dir> --output-dir <packet>` renders a bounded adaptive overview and focus windows; `inspect --start <seconds> --end <seconds> --frames <budget>` focuses on an ambiguous interval through the same command. Source-frame references and discovery-only numeric evidence accompany the images; editable `review.json` findings survive packet rebuilds. Sampling is navigation, not proof of event absence. Use `--mode blind` when independent evaluation requires candidate metadata closed. Passage-specific reconstruction and synthetic-only training belong in [passage.md](passage.md).

`discovery` mode is allowed to use saved model metadata and is therefore development evidence. `blind` mode intentionally does not open `manifest.json` or `samples.jsonl`; it renders a bounded pixel overview only. Domain-specific validation policy still owns whether metadata is legal and whether an exhaustive source-FPS review is required. Absence of pose, tracks, events, or other metadata is never proof that an event did not occur. This keeps the general harness fast without letting a detector define its own recall denominator.

Automatic recording keeps exact same-frame detector/tracker/pose/identity metadata in `samples.jsonl`, plus whether each camera image was intentionally unavailable and the matching signal-gate values. It writes a compact `review_summary` index into the manifest for filtering. With the production pilot enabled, new recordings also preserve the live Passage candidate/hash and lifecycle/decision evidence needed to audit that pilot. This evidence is observational only: recorder policy, Attendance, and occupancy remain independently owned. Historical recordings may contain older Passage event/linkage schemas, and the recording browser keeps read-only replay compatibility. Recording overlays use saved metadata only and never rerun recognition.

The storage retention class `context` means pre-event footage: the preceding low-rate background segment that was preserved when an event began. It is an internal storage/retention detail, not a separate recording the operator has to browse. A person can legitimately appear there because it is simply earlier footage on the same logical timeline. High-FPS event coverage starts from shared doorway-relevant track state or the bounded continuity-rescue candidate flag. Current recording control does not consume live Passage pending/events.

The recorder also takes a model-independent validation sample so end-to-end misses are observable even when the doorway-person trigger itself fails. The closed Sep-10 prospective cohort used the existing recording path at 15 FPS for **300 seconds** on a randomized 10-20 minute start-to-start schedule (`900 s` interval with `+/-300 s` jitter); that schedule is historical evidence, not the current live policy. This is a temporary capture-isolation window, not another production passage mode or retention class. The original 20-second window established recorder safety, and the later one-minute policy established restart-safe natural collection, but prospective positive exposure remained the bottleneck. Five-minute audits multiply useful exposure by five without selecting them from activity. At audit start the recorder creates one marked high-rate writer. While that audit is active, ordinary model-driven event/background transitions and normal chunk rotation are deferred until the audit ends, so production activity cannot split one independently scheduled sample into several holdouts. Any existing `event_group_id` remains intact and pending semantic mode changes apply after the audit. Direct writer failure, health suspension, or health-driven FPS changes still fail closed and may terminate or rotate the writer rather than hide a fault. Three Sep-9 daytime audits had already been fragmented by the older behavior, which is why this isolation rule exists. The first natural post-fix 20-second audit wrote one complete 300-frame session at 15 FPS over 20.018 seconds with max source gap 123.29 ms and zero writer drops; unit tests additionally prove a 300-second audit stays one marked session across multiple ordinary chunk deadlines and that a recovery interval produces two distinct marked audit sessions. A degraded marked segment below 15 FPS is not negative-capable evidence. The frozen 300-second prospective policy also requires completed candidate-blind media duration to be within `300 +/- 2 s`; a materially short capture is closed as an acquisition fault before truth review rather than mixed into ordinary evidence. The older Sep-8 estimate of 13.20 MiB/min at 15 FPS materially understated the later Sep-10 audit byte rate and must not be used for capacity planning. The newest frozen 300-second audits measured about **113.82 MiB/min**, roughly **569 MiB per audit**; the old 900 s average cadence would therefore have produced about **53.35 GiB/day**. That **Sep-10 cohort** is closed; this historical paragraph does not describe the current recorder or audit schedule. Capacity tooling derives its estimate from recent frozen evidence instead of carrying the historical bitrate as a default. The schedule itself is persisted atomically as a system-wide monotonic deadline plus Linux boot ID. Same-boot recorder restarts must restore that exact deadline; an OS reboot resets it explicitly; and a due audit that cannot start is counted and skipped rather than moved to a later healthy period. A prospective policy must also leave a real recovery interval after each audit. Sep-18 proved that `300 s` duration on a `301 s` interval is unsafe because the recorder can remain validation-marked across the next deadline, merging independent opportunities and producing an incomplete ledger. The active anonymous-pilot policy therefore uses `300 s / 360 s`, and the freezer plus activation path reject a policy whose declared minimum recovery gap is not met. Recorder qualification also binds both the running implementation self-hash and the on-disk source hash before restart, because selective source updates can otherwise change collector bytes at activation. The current front door resolves the active frozen policy, preserves newly closed audits before qualification work, and fails closed on policy drift so already captured evidence is never silently lost.

Every automatic recording now gets an empty `recording.complete` sentinel only after its writer queue has drained and the files are closed successfully. Validation audits additionally carry empty `validation_audit.marker` and `validation_audit.complete`; the generic sentinel does not weaken or replace those stronger audit provenance markers. Candidate-blind tooling may use marker existence and byte size to discover safely closed sessions, but it must not open `manifest.json`, `samples.jsonl`, trigger reasons, tracks, identities, or passage output before truth is frozen. An ordinary blind fetch must refuse audit sessions rather than silently dropping their audit provenance.

Recording metadata is written with the exact source frame. Do not reconstruct it from `status.json`; status runs much slower than event recording.

Timing accounting has two useful boundaries:

- `batch_cycle_ms` is scheduler wait plus dispatched engine work.
- `batch_total_ms` is dispatched work through frame-lease release.

The named hot-path parts must add back to the reported wall time, with an explicit residual left visible. The same rule applies inside model timing. Do not hide residual work or add background timings into the hot-path total.

## Recorded datasets

Media under `output/dataset_recordings/` is ignored and may not exist on every machine.

| Recording | Good evidence for | Do not use it for |
| --- | --- | --- |
| `doorway_session4_20260730_180318` | overlap, tracker behavior, doorway pose gating, passage errors, hard-scene timing | primary identity quality |
| `doorway_session2_20260730_174838` | sustained identity, face alignment, pose-face thresholds, longer timing runs | passage recall without separate event labels |
| `doorway_session3_20260730_175931` | quiet throughput/resource baseline and single-person duplicate/ghost-track checks | overlap safety, identity quality, pose quality, or passage recall |

Session4 has four human-labelled crossings and a legacy A/B timing mismatch. Use `pipeline/validation/ground_truth/doorway_session4.json` instead of assuming equal frame number or media time.

For a new live tracker failure, preserve the actual camera video and cache the exact production TensorRT YOLO person rows frame-by-frame before changing tracker logic. A screen recording is useful for locating the visible transition but cannot prove whether YOLO emitted zero, one, or multiple candidates. Replay competing tracker changes on identical detector rows so detector variance cannot decide the result.

Call a metric recall, false-positive rate, or ID-switch rate only when the required ground truth exists. Observation counts are not recall.

Person-height reporting uses original-frame buckets `>400`, `250-400`, `150-250`, `100-150`, `75-100`, `50-75`, `30-50`, and `<30 px`.

## Measurements that still explain current choices

Keep only conclusions that still constrain the current system. Exact historical runs, hashes, and rejected experiment diaries live in Git/archive history. Rerun the current validation command before making a new performance claim.

- **Tracking:** SFSORT remains the camera-local physical-association owner. Production uses `high=0.30`, `low=0.05`, `new=0.30`, `match_first=0.67`, `match_second=0.30`, and `track_first_margin=0.005`. Low-tier detections may recover an existing track but may not create one. Duplicate/nested new-track suppression is part of the current safety contract.
- **Identity safety:** hard identity is withheld on non-reciprocal association or margin `<= 0.175` and requires fresh face verification to become hard again. The CPU body-appearance cue may restore only short-lived provisional identity.
- **Dark-camera handling:** the inside-camera signal gate may suppress unusable inference while the outside stream continues. Do not synthesize/coast visible people through detector absence just to make previews smoother.
- **Pose:** pose reuses the detector-prepared camera tensor and is attached only to existing person tracks. Keep B1/B2 dynamic execution rather than buffering for larger batches.
- **Recognition:** AdaFace and PAD use observation slack instead of blocking the paired detector/tracker path. Do not widen batches or add parallel learned identity systems without whole-system evidence.
- **Recording:** 960x540 is the current saved-video tradeoff. Prior full-HD software encoding consumed too much latency/storage for little product value. New recordings store compact review/replay metadata, not full live debug status.
- **Continuity:** the cheap same-camera appearance cue has useful real evidence but remains provisional. Learned Body ReID/PersonViT are not part of `main` or the live runtime. If a future residual justifies a learned fallback, treat it as a new bounded feature and re-qualify it from scratch.
- **Passage:** the active field candidate is the qualification-only h0.25 active-residual runtime described in `docs/passage.md`. Passage consumes existing bbox/pose/lifecycle evidence and does not own identity.
- **Jetson qualification:** performance claims require the current replay/workload gates plus a live soak with recorder, remote bridge, telemetry, and both cameras active. Historical numbers are context, not a configuration contract.

## Decisions we do not want to repeat

| Idea | Result | Revisit only if |
| --- | --- | --- |
| Carrying accepted identity through ambiguous tracker association | Hard identity is now governed by SFSORT association certainty, not raw box overlap. A reciprocal match with margin above `0.175` may keep its hard identity even when people overlap. A non-reciprocal or low-margin match fails soft and stays non-hard until fresh face verification. The last clean body signature may restore only short-lived orange appearance-provisional identity; the same retired track ID may retry within the 1.8 s appearance lifetime after contaminated pixels clear. | Labelled multi-person evidence shows a different certainty rule reduces false withholding without increasing wrong-person hard IDs. |
| Pre-tracker doorway filtering | Rejected. Session4 exact overlap fell from 11/13 to 5/13. | A method preserves association evidence. |
| Transitive doorway-neighbor expansion | Rejected. Box chains can pull the room into pose. | A bounded method proves it cannot spread through a crowd. |
| One-frame tracker and next-YOLO overlap | Not promoted. It adds another in-flight state boundary for a synthetic-only gain. | Sustained real crowd telemetry misses target. |
| Async or pinned detector staging | Not promoted. The current B2 prepared path is already about 7.12 ms p50. A fresh 918 MHz sweep measured persistent pinned-host staging only about 0.02 ms faster end-to-end than the qualified direct reusable CUDA-slot path, and double-buffered side-stream input overlap saved only about 0.02 ms on input+inference. | Detector preparation becomes material again, or a new runtime changes transfer/launch behavior enough to produce a whole-system gain. |
| Global OpenCV thread cap for camera prep | Not promoted. Two simultaneous detector resizes can oversubscribe the six CPU cores with OpenCV's current six-thread default, and isolated sweeps favored fewer threads, but the setting is process-global and also reaches pose/recording code. The camera prep already runs outside the main inference thread, so the modest off-path gain does not justify changing every OpenCV call without a full crowded-scene qualification. | OpenCV exposes a per-call pool, or capture prep becomes a measured scheduler/power gate. |
| Serializing just the two detector-preparation calls | Not promoted. Sep-14 isolated paired preparation fell from 4.33 to 2.58 ms with identical pixels, but live medians stayed near 4.4 ms and tails worsened with the lock. Both live health and recorded behavior gates passed; the lock was removed because the isolated win did not establish a live benefit. `capacity benchmark --stages camera_prepare` retains the comparison. | Representative live contention shows a repeatable improvement in frame age or scheduler tails. |
| Resizing directly into the final letterbox allocation | Not promoted. Exact-pixel Jetson comparison saved only about 0.06 ms for concurrent A/B preparation. | Allocation/copy cost becomes a measured live bottleneck. |
| Direct 1080p recording from the camera ring | Keep 960x540. Sep-14 Jetson paired real-video tests measured 22.75 ms p50 / 25.00 ms p95 for resize plus production `mp4v` encoding, versus 86.42 / 104.73 ms for direct 1080p, beyond the 66.7 ms paired 15 FPS budget. Avoiding resize saved only 1.73 ms while full-HD files used 4.53x the bytes. This isolated writer comparison excludes capture, IPC, metadata, and storage flush. Earlier 720p tests left little system headroom; camera A's compressed source is storage-heavy and camera B exposes only raw YUYV. Remove unrequested publication work instead of encoding four times the pixels. | A usable hardware encoder appears, both cameras provide a qualified compressed source, or recording requirements justify a new full-system quality/power/storage trade. |
| A second learned body-identity subsystem | Do not add one by default. Production uses SFSORT plus the same-camera CPU provisional cue. Treat any future learned fallback as a new bounded feature, not a resurrection of the retired queue/model stack. | A current face-confirmed continuity residual survives the tracker + CPU cue, and a new bounded fallback proves quality and whole-Jetson cost on frozen evidence. |
| Archived recorder video as learned-ReID promotion evidence | Diagnostic only. The strongest native retained clip reproduced one current track on all 900 frames but zero current accepted face truth, so a zero recovery-candidate count cannot answer the product question. Do not seed historical identities, relax the face gate, or upscale lossy clips to manufacture replay truth. | A future recorder format preserves production-equivalent face pixels and current replay independently reproduces hard face truth without alternate thresholds or historical identity seeding. |
| Five or more pose-grid resize workers | Not promoted. Five workers was only marginally faster in isolated pose, but on the six-core Jetson the repeated 816 MHz hard-limit comparison made concurrent background face prep/harvest about 5 to 6 ms slower than four workers; six workers also worsened scheduler tails. Four workers keeps the better whole-system balance. | The CPU topology changes, or face/pose scheduling changes enough that a new full-pipeline comparison wins without worse tails. |
| `detect_every=2` with pose skip | Not promoted. Faster, but reduced track and face observations and increased unique IDs. | A new use case accepts that quality trade. |
| AdaFace B3/B4 live drain | Not promoted. Calls are too long for hard-scene slack. | Upstream pose cost drops enough to create measured room. |
| MiniFAS PAD B8 cap | Not promoted. B6 already drains the canonical six-face hard backlog in one no-wait call; widening the engine to B8 increased B1 tail without reducing hard-workload scheduler opportunities. | A qualified workload regularly has more than six simultaneous PAD candidates and a wider profile preserves B1/B2 latency. |
| Manual CPU affinity | Not promoted. Forensic traces showed little harmful migration. | New traces show migration correlated with latency. |
| Parallel A/B tracker thread pool | Not promoted. Tails were noisy and median did not improve. | The tracker implementation changes materially. |
| YOLO temporal B4 | Not promoted. Small compute saving for more buffering and ordering state. | A larger measured gain justifies the extra state. |
| Detector side 608 | Rejected. Rear overlap person regressed. | Detector behavior changes and the overlap dataset passes. |
| 416 pose grid | Not promoted. It was cheaper per forward but needed another forward sooner; 640 with up to 16 known tracks gave the better integrated crowd tail. | A different pose model changes the size/capacity trade. |
| YOLO-pose AdaFace crop retune | Not promoted. A 15-point crop-scale/vertical-offset sweep found only tiny aggregate gains and no cross-session winner; the strongest aggregate candidate hurt the session2 low-score tail versus the canonical ArcFace geometry. | Multi-identity held-out evidence shows a consistent score/margin gain. |
| Hardware `nvjpegdec` for the ELP | Rejected on current hardware. The physical stream did not negotiate reliably. | A new camera or Jetson image changes that boundary. |
| Subject-driven indoor exposure metering | Removed. A Sep 1 live trace showed Camera A gain pumping because a person ROI changed meaning as dark clothing, a laptop, and bright background moved through it. Camera A now has one positive exposure source: the fixed useful-room region, with current tracked people masked before p40 is measured and a hold when fewer than 20% room samples remain. A close front-facing face is only an upper exposure bound. Current pose eyes+nose refresh its metering geometry immediately before exposure while projected `metering_face_bbox` remains fallback between usable pose faces; neither carries identity authority. Close-face p50 is capped at `90` and p90 at `190`; exceeding either may zero gain and reduce shutter in the same write, but the face can never request more light. Normal room control keeps its conservative step and settle guard, except a newly available hot close face may immediately reverse a completed brighten. An accepted `70 / 0` far-room frame measured room p40 about `114`, so the room target remains `115`; a close-face `50 / 0` frame was the usable reference. | Camera placement/framing changes, or live evidence shows the fixed room meter no longer represents usable indoor brightness. |
| Auto-recovery from the post-OC3 816 MHz fallback | Not promoted. Hard-limit replay did not reproduce live OC3; preserved live trips instead align with recorder startup plus multi-person pose/recognition under the former combined-max CPU/GPU profile. The 1497.6 CPU + 918 GPU balance passed an initial clock-focused live trial without a new OC3, but one short run does not validate automatic retry. The 816 MHz fallback still meets the prepared-pose-grid gates. | A long live soak confirms the new balance and a controlled trial can exercise the real trigger, or 816 MHz misses a gate. |
| Faster status serialization (orjson, payload trimming, slower cadence) | Rejected. An A/B/A experiment throttling the 0.5 s status publisher to 10 s moved hot-path percentiles only within ambient drift, while individual status writes spiked to about 64 ms with no measurable engine effect. | Status publication starts costing a measurable gate, or consumers need more than the current 2 Hz. |
| Switching trackers to hide ID flicker | Not the production fix. Some holes are genuine YOLO absence, but the Aug 29 fully-visible failure was duplicate SFSORT new-track creation, fixed at the source by recovery-before-spawn and duplicate/nested spawn suppression. SFSORT keeps the crowd CPU advantage and the identity layer now fails closed on actual association ambiguity or replacement IDs instead of treating overlap itself as identity failure. | Labelled evidence shows another tracker improves continuity and overlap safety on identical YOLO rows without adding wrong-body identity carry. |
| OpenCV V4L2 MJPEG capture | Rejected. Physical A/B cadence was lower than GStreamer. | The camera stack changes. |
| RTMPose TensorRT EP FP16 | Rejected. Landmark error tails were unacceptable. | A new runtime or export proves same-crop parity. |
| RTMPose TensorRT EP FP32 | Not promoted. Correct, no useful speed gain. | Runtime performance changes. |
| Dynamic RTMPose batching | Rejected. Latency spikes were severe. | A new runtime removes the spikes. |
| RTMPose-S Body7 | Rejected. No identity gain and slightly worse cost behavior. | New downstream evidence changes the trade. |
| RTMO-S | Rejected. Compute was already outside budget. | Model or hardware cost changes substantially. |
| Pose-to-SCRFD calibration | Rejected. Proxy landmark fit improved while independent embedding agreement got worse. | Independent identity evidence improves too. |
| Live SCRFD fallback | Rejected. No accepted target-track gain and worse tail latency. | A new failure mode produces measured identity benefit. |
| RTMPose for guided enrollment | Rejected. SCRFD kept more useful close-up faces and already fits low-priority GPU gaps. | Enrollment evidence changes materially. |
| Larger SCRFD enrollment batches | Not promoted. B2 yields to live work much sooner for little total-session cost. | Live work gets much cheaper. |
| Single-centroid enrollment gallery | Not promoted. One-subject results were not enough to justify dropping pose diversity. | Multi-identity genuine and impostor data supports it. |
| 24 or 28 px pose eye floor | Rejected. Useful identity frames were lost. | Face model behavior changes. |
| Dynamic 816/918 MHz GPU scaling | Not promoted. Governors did not recover the fixed-918 gain and app-driven changes were too slow. | Hardware control latency changes. |
| MAXN_SUPER 1020 MHz production GPU | Rejected. The hard-limit stress added OC3 events. | A new hardware qualification passes the same stress without OC3. |
| 1280x720 recording source | Not promoted. Resize cost was several milliseconds per camera. | A cheaper qualified resize path appears. |
| Nearest-neighbor 720p recording | Rejected. It made aliasing too visible for review video. | A better low-cost resampler is available. |
| Fragmented MP4 recording | Not promoted. CPU use exceeded the recorder quota. | Hardware encoding becomes available or CPU cost drops. |
| MJPEG or software H.264 recording | Rejected. CPU and storage costs were worse than `mp4v`. | A low-cost hardware encoder is qualified. |

Old scripts that only reproduce these decisions belong in the archive for the room that owns them. They are not normal starting points and do not need active tests unless they become useful again.
