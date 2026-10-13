# SmartCampus dashboard review brief

Paste this whole file into the reviewing agent's chat and attach the screenshots. This is one self-contained brief: task, user preferences, data inventory and limits. Repository access is not needed for the product proposal.

## Prompt for the reviewing agent

Help me decide what the SmartCampus desktop dashboard should help a person do, and how to provide that with the least clutter and complexity. Start with the user's questions and actions. Then organize the information around those needs. Do not start by polishing the existing tabs or displaying every available field.

This is planning, not implementation. Do not write code, produce a finished visual design or spend the response on fonts, colors and component styling. I like the current visual style. I need a useful product plan: purpose, priorities, information, actions, navigation, detail levels, loading behavior and honest states.

You have no codebase access. Use the inventory below as an audited starting point and the screenshots as evidence of the experience. Separate current facts, user reports, proposals and unknowns. Do not claim you reproduced bugs or found their technical cause. Some internal data has no UI endpoint. Proposed additions do not exist yet.

### System and intent

SmartCampus is a classroom pilot with two cameras: A inside and B outside. A Jetson runs person detection, tracking, pose, face recognition and anti-spoof checks. It publishes live previews and state, saves selected paired footage with matching metadata, preserves named sightings for attendance, and runs a separate crossing model called Passage. It also supports enrollment, room light/AC controls and automation. The desktop app is a client of these owners.

I use the app to inspect what is happening, check system operation, look up attendance, check evidence behind a person's history, browse footage, manage enrollment and control the room. Treat these as starting tasks, not a fixed ranking. Help me establish what is important and what success means.

The goal is the simplest useful app with clear, honest information. Less is more. Remove things that do not help a person understand, decide or act. Keep useful detail accessible when needed. Do not replace clutter with hidden information that the user needs.

Use two perspectives:

1. **User first:** What question is the person trying to answer? What information and action do they need? What would make them trust or doubt the result?
2. **Organizer second:** How do we provide those needs through a few clear views, shared evidence and good defaults? What can we combine, remove or reveal only when needed?

One owner computes or records a result once, then consumers reuse it. Do not propose separate attendance and recording truths, duplicated video stores or repeated work per viewer. Different tasks can share a source without being forced into one crowded screen.

### User preferences and reported problems

| Area | Keep | What needs reconsideration |
| --- | --- | --- |
| Overall | Minimal, brutalist feel; existing button style; persistent paired preview | Too many titles, subtitles, explanations and repeated states. Every visible item should earn its place. |
| Preview | Vertically stacked cameras on the left during ordinary live tasks | Remove the large gap above the first camera. Top-align videos and bottom-align overlay controls. Preserve context across tasks. Do not assume saved-evidence playback must show live pixels instead of the requested evidence. |
| Health | Useful information about speed, work and waits | “Camera work” and “Frame wait” are awkward labels. Long timing explanations and overflowing hover boxes add clutter. Decide which measurements help a person and which belong in detail. |
| Metric states | Meaningful simple numbers | I prefer zero for genuinely inactive work over “Idle” or inconsistent dashes. Do not invent a duration when no call occurred or turn unavailable/stale data into zero. Find one clear treatment. |
| Cameras | Controls are mostly useful already | Different panel heights are a minor issue. Do not redesign a working area just to make it new. |
| Room | Controls and useful automation | Tuya errors appear repeatedly; permission failure becomes “gateway offline”; unavailable states can look definitively off. State an actionable failure once. Keep independently working controls usable. |
| Attendance | Calendar and student/status list are central | Slow loading, initially empty-looking days, “checking evidence” and reconnect messages undermine trust. Selected month/day first; further detail on demand. |
| Person detail | Summary to useful evidence | Current downward expansion repeats sightings. I prefer day → person → moment → evidence, revealing detail to the right where space permits. The sketch expresses that intent, not an exact layout. |
| Attendance evidence | Stay in the attendance task | Do not make me leave attendance and find the same moment again in Recordings. Group repeated observations without hiding facts or inventing crossings. |
| Unknown/review cases | Recognized people as the ordinary starting point | An optional way to inspect unknown observations and meaningful review cases. Current “Needs review” is often zero and does not mean what I expect. Define categories; do not just rename that count. |
| Recordings | Browse and play saved footage | Often blank/loading. Decide how general footage browsing relates to attendance evidence. Shared playback may help; merging every task may not. |
| Enrollment | Core function is broadly fine | Awkward spacing and empty states. Focus on information, actions and states before styling. |

These are reported symptoms and preferences. A screen redesign alone will not fix a faulty or slow data path. Do not take frustration as proof that a complete rewrite is necessary.

### Decision rules

- Start with human tasks, not fields or the existing six tabs. This dashboard is human-first; the engineering harness is a separate agent-first tool.
- Explain what question or action each proposed item supports. Omit default-view items that have no useful purpose.
- Separate default information, selected detail, diagnostics and things this app should not show. Hiding a field does not authorize deleting durable evidence.
- Keep sightings, identities, anonymous tracks, predicted crossings, human truth, current occupancy and attendance distinct.
- Keep loading, unavailable, partial, stale and empty honest, using minimal wording. Do not add permanent walls of technical caveats or repeat one error in several places.
- Recommend defaults yourself. Ask only about choices that change meaning or priorities. Do not invent schedules, attendance rules or approval workflows without a need.
- Mark presentation changes, data/query changes and unresolved performance bugs separately. A rewrite must earn its cost.
- Write in plain, concise language, about 80% aligned with ASD-STE100. Technical detail belongs where it explains a decision, not as filler on the screen.
- Put important questions directly in chat with simple options and your recommendation. Do not use a question-prompt tool. Do useful independent planning before waiting for answers.

### Required result

Give me one concrete direction that we can review together:

1. **Purpose and priorities:** Rank the main user questions and define success. State your assumptions about who is using the app.
2. **Useful information:** A table of tasks, default information, actions, optional detail and limits. Explain why each item belongs. Do not repeat the entire raw inventory.
3. **Views and relationships:** What stays separate, what combines and what shares evidence/playback. Do not preserve the current tabs automatically or merge them just to reduce the tab count.
4. **Concrete flows:** Checking a day; selecting a person and moment; inspecting evidence without leaving attendance; checking unknown/review cases; browsing unrelated footage; handling a room-control failure.
5. **State and loading rules:** Zero versus unavailable, empty versus still loading, partial attendance, missing footage, stale preview, accepted command versus physical device state. State what loads first and what loads on demand.
6. **Data decisions:** What remains recorded, what is derived, what clients receive by default and what small additions are necessary. Separate existing capabilities from proposals and explain added cost.
7. **Change order:** Correctness/loading failures first, then simpler flows and content. Identify what the code-owning agent must measure or verify before implementation.
8. **Important questions for me:** Only unresolved product choices, with recommended answers and consequences.

Explain alternatives only when the trade-off matters. Do not claim perfection or solved bugs. Make the improvement and its limits easy to judge.

## Screenshot guide

The user will attach screenshots with this brief. Use the descriptions if ordering is unclear.

| Screenshot | Evidence |
| --- | --- |
| Health | Paired previews, timing/resource tiles, Pose “Idle,” face-work dashes, verbose subtitles and a large top gap |
| Cameras | Mostly acceptable control panels with different heights |
| Room | Repeated Tuya permission/subscription error, “gateway offline,” disabled lights, AC and automation/door controls |
| Attendance loading | October calendar initially showing little/no attendance, evidence unavailable and reconnecting previews |
| Attendance loaded | Same selected day later showing 4/5 students, anonymous movement totals, zero review cases and different named-person crossing counts |
| Person timeline | Repeated outside sightings and an inside sighting in a downward expansion |
| Sketch | A summary point branches to detail on the right |
| Recordings | Blank/loading footage and offline state |
| Enrollment | Empty/offline list, large placeholder and waiting previews |

Screenshots can show different moments and connection states. They do not establish simultaneous facts or technical causes.

## Data inventory: scope and definitions

Audited on 2026-10-13, starting from repository commit `39ef7078`. Another agent is changing the runtime and benchmark. The audit inspected source contracts and a small sample of local recording schemas. It did not check current cloud/device operation, reproduce the reported bugs or inspect the full archive.

The inventory below is self-contained. File/endpoint names identify provenance and implementation boundaries; you do not need to fetch those files for this product review. Code owners must recheck current contracts before implementation.

- **Live:** latest state or bounded in-memory history. It can disappear after restart.
- **Saved:** an existing writer persists it. Some sources are subject to retention.
- **Derived:** calculated from other evidence, not an independent observation.
- **Possible:** requires a change; not an existing feature unless stated.
- A source frame, saved frame, model batch and browser update are different units and rates.
- A supported field can be absent from old files or unavailable now.
- Zero means measured zero. Missing, disabled, stale, unreadable and not applicable are distinct. No model calls means zero work, but no measured per-call duration.

Retention recommendations below are proposals from the audit, not approved new collection requirements. Challenge them if a concrete user need justifies another choice.

## Data owners and existing reads

| Owner/source | What it offers | Lifetime |
| --- | --- | --- |
| Engine status | Cameras/tracks/recognition, presence, model/system health, enrollment progress and Passage state | Latest shared status file and rolling metric windows |
| Camera/preview buffers | Recent source pixels, preview pixels and frame identity | Bounded buffers replaced by new frames |
| Recording archive | Paired videos, source timing, saved-frame observations, summaries/provenance | Session files under `pipeline/production/recording/data`; retention applies |
| Attendance journal | Named observations and operator passage-identity corrections | Local SQLite, independent of video retention |
| Passage review | Human crossings/absence intervals, deferrals/retractions, track ownership and frozen anonymous observations | Canonical saved review state and selected evaluation manifest |
| Enrollment | Identities, roles/enabled state, templates, source media and model/sample provenance | Local registry plus hosted tables/object storage |
| Room control | Relay readback, accepted AC virtual state, automation and door state | Live state plus small policy/restore/session files |
| Health/logs | Bounded sampled health; service startup/errors and emitted operations | Rotating health files and OS journal |
| Compute/replay tools | Workload costs, traces, coverage, misses and evaluated results | Explicit engineering runs; not ordinary attendance |

| Existing client read | Scope | Not provided by this read |
| --- | --- | --- |
| `/api/v1/status` | Latest engine state, sampled host resources, preview transport and fresh recorder status | Full historical health, raw recording samples or traces |
| `/api/v1/stream/{slot}` | Live JPEG with source header for one camera | Durable footage or hardware synchronization |
| `/api/v1/room` | Current controller, automation and door snapshots | Full action history or physical AC confirmation |
| `/api/v1/attendance/calendar?month=...` | One month's distinct inside-evidence labels, availability/error | Formal schedule or historical roster |
| `/api/v1/attendance?date=...` | Resolved day events, availability/completeness, movement/review | Current response contains all returned day events; per-person lazy projection is a proposed change. |
| `/api/v1/recordings?date=...` | Day catalog, optional date list, revision-based unchanged reply; compact `view=review` | Automatic raw bundle or arbitrary metadata streaming |
| `/api/v1/recordings/{session}/frame/{slot}?at=...` | Requested saved frame, optional overlays and source-time headers | Full raw observations or original native frame |
| Hosted enrollment queries | Session, roster and source-integrity data | Local attendance or proof that an unavailable roster is empty |

Data existing in a file or internal object does not establish a current dashboard endpoint. Shared sources should not become competing ledgers.

## Video, time and camera pairing

| Data | Current form | Limit |
| --- | --- | --- |
| Source pixels | Camera A MJPEG decoded to BGR; B can deliver native YUYV; production geometry 1920×1080 | Recent live buffers, not all saved frames |
| Live preview | Shared JPEG per camera with selected overlays | A display product; not clean evidence video |
| Preview header | Sequence, frame index, captured/published nanoseconds, source age at server send and JPEG size | Age excludes network transit and client display time. |
| Saved pixels | Clean paired MPEG-4 Q3 video, recording path up to 960×540 | Lossy/resized. Read actual video dimensions; `saved_video_size: null` does not establish native resolution. |
| Saved rate | Config selects 2 FPS background, 15 FPS event, 5 FPS degraded event | Targets, not actual cadence. Earlier event context retains its lower rate. |
| Paired recording | Matching run/dispatch when available, measured source skew | A shared dispatch is not simultaneous exposure. |
| Unavailable camera | Marked placeholder can replace inside pixels while outside recording continues | Both video files can exist without real images from both cameras. |
| Timing index | `timing.jsonl`, row per saved pair | Source time to sample/video indexes, gaps and clock changes |
| Session clocks | UTC start/finish, wall/monotonic anchor, elapsed time and source coverage | Recorder lifetime, encoded duration and covered source time differ. |

Capture timestamps are host monotonic times taken after the camera read returns. They are not hardware exposure-start timestamps.

The anchor records version, wall time, wall nanoseconds, monotonic nanoseconds, boot ID, synchronization indicator and timezone. Anchor nanoseconds are strings to avoid JavaScript integer precision loss.

Timing rows contain sample/video indexes, encoded time, source pair offset/skew, engine run, dispatch and pairing quality, recorded monotonic offset, observed wall offset/error, and per-camera source/published offsets and frame keys. The summary supplies actual coverage start/duration, intervals/gaps, expected frame hold, sample count and clock-adjustment evidence. Legacy sessions can have approximate timing.

Campus days use UTC+07:00 / `Asia/Phnom_Penh`, independent of client timezone. Jetson and laptop monotonic clocks cannot be subtracted. Transfer time does not replace capture time.

**Not routinely saved or not established:** every original 30 FPS frame, native-resolution video, raw camera packets, audio, hardware-synchronized exposure, calibrated sensor-to-display delay or exact external network transit time. Missing frames and placeholder pixels cannot be recovered from metadata. Many timestamp digits do not prove equal physical precision.

**Recommendation:** retain clean video with original timing, gaps, frame bindings and provenance. Higher-resolution/rate capture is possible as an explicit mode, but requires changes and storage/CPU qualification. Audio needs a new source and purpose. Do not make either continuous without a specific user need.

Source owners: camera reader, preview protocol, recording publisher/writer and shared recording timing reader.

## Saved perception and recognition

`samples.jsonl` records observations for saved video pairs, not every processed source frame. Top level: sample index, recorder monotonic time, A/B metadata, capture skew and track payloads. Track payloads are stored once rather than repeated inside camera metadata.

| Per-camera group | Saved fields |
| --- | --- |
| Binding | Sequence, frame index, captured/published time, source dimensions, optional engine run/frame key/dispatch |
| Availability | Recording availability/reason and detector signal state |
| Detection | Native-coordinate `[x1,y1,x2,y2,confidence,class_id]` rows when supplied |
| Tracker membership | Active/lost track ID lists when supplied |
| Exposure | Compact gain/shutter, firmware low-light flag, metered luma and clipping fraction |

Boxes/landmarks use source-frame coordinates and must be scaled to saved/display pixels.

| Per-track group | Current recorder field selection | Use/limit |
| --- | --- | --- |
| Track | `track_id`, `frame_index`, `timestamp_ms`, `bbox`, `confidence` | Tracked observation, not permanent person ID |
| Identity decision | `label`, `is_known`, `decision_status`, `decision_label`, `decision_score`, `decision_reason`, `match_frame_index` | Accepted versus pending/rejected; match freshness |
| Candidates | First/second candidate labels/scores and `candidate_margin` | Diagnosis; candidates are not attendance. |
| Face geometry | `face_bbox`, `metering_face_bbox`, `face_age_frames`, `face_confidence` | Geometry/freshness; cached crop is not new evidence. |
| Face work | Blur/brightness, checks, rejection reason, work status and quality metrics | Why usable/rejected/pending |
| PAD | Status, checks, source frame, live/spoof scores and device overlap/class | Anti-spoof evidence, not proof of identity |
| Pose | Keypoints and direction | Available body evidence on that observation |
| Association | Stage, cost, margin, reciprocal and ambiguous flags | Tracking/identity continuity diagnosis |
| Compatibility | `passage_identity`, if supplied | Retained field, not new cross-camera truth |

Face quality can include crop dimensions/minimum side, inter-eye distance, nose offset, landmark spread, edge contact, Laplacian variance, mean luma, contrast, black/white clipping and entropy. These describe a selected crop, not recognition success. Live status supplies much of the same information at its publication cadence.

**Not saved routinely:** live face crops, every attempted embedding, full output tensors/model activations, tracker covariance/history and every queue transition. Selected enrollment embeddings are saved for a separate purpose.

**Recommendation:** retain current source-bound observations. Avoid another per-person frame log or enrollment vectors in video metadata. Bounded crops/raw internals can help targeted diagnosis but add sensitive pixels, memory, disk work and schema coupling. Scores/reasons often suffice.

**Local schema sample:** six session folders were present. Two newest manifests checked were schema 2: 891 pairs at a 15 FPS target and 60 pairs at a 2 FPS target. Only manifest/first-sample keys were inspected, not cadence/accuracy. The older event sample contains retired `appearance_identity`/`appearance_recovery_candidate` fields and lacks newer fields. The background sample has camera-unavailable metadata and no first-camera tracks. This is not the whole Jetson archive. Missing/legacy fields must not be interpreted as current runtime behavior.

Source owners: recognition snapshot, recorder field projection, face diagnostics and recording writer.

## Recording sessions, acquisition and retention

| Data | Existing saved/live form | Use/limit |
| --- | --- | --- |
| Manifest | Schema/session ID, state, start/finish, source/target FPS, dimensions, camera info, video names/encoding, sample/drop counts, bytes, errors and timing | Discover evidence without decoding videos |
| Acquisition | Retention class, trigger reasons, event group, audit flag and engine run | Why recorded; not crossing truth |
| Provenance | Config/source hashes, tracking policy/backend, model settings, engine manifests, Passage model/profile where supplied | What produced evidence; do not fill old gaps with current settings. |
| Derived review summary | Known labels/presence spans, per-camera track counts, peak people, contact/review windows and Passage events | Navigation, not source truth |
| Recorder status | Mode/rate, session age, written pairs/drops, queue capacity/peak/full events, source age, errors/suspension | Current acquisition health; counters have a scope. |
| Retention status | Free space, reserve/allowance, protection and cleanup state | Capacity/protection, not guaranteed retention duration |
| Audit schedule | Scope, opportunities, usable/unavailable inputs, missed starts, resets/completion | Current selected audit interval is zero: paused. |

Writer manifests also have legacy label slots: classification, subject, notes and update time. Empty slots are not human truth. Canonical review and journal corrections have separate contracts.

Bottom contact in both views within two source seconds selects higher-rate acquisition. Background chunks are normally 30 seconds; events 60 seconds plus post-roll; two preceding background chunks can become context. Audit mode can use a separately configured smaller output. Config settings, class defaults and actual saved output can differ.

Retention protects active sessions, review leases and saved review/frozen truth. Under pressure it removes unprotected evidence by owner priorities. Selected reserve is 24 GiB with a 3 GiB working allowance. Background 48-hour and audit seven-day targets are not guaranteed coverage.

**Recommendation:** keep one archive; share evidence between attendance/playback/review. Rebuild derived catalogs rather than duplicate videos/databases. Do not erase labels or protected pixels in UI cleanup. Measure useful detail and device cost before changing rate, size, codec or retention.

Source owners: recording config/policy, recorder, writer, library and protected review state.

## Attendance, people and presence

### Journal and corrections

The engine journals accepted named sightings. Same-camera/same-track repeats within 60 seconds and rapid same-camera track changes within 10 seconds are suppressed. This is compact observation history, not every-frame history.

`attendance_events` stores event ID, occurrence wall time, monotonic time, kind, subject ID, identity label, camera role, track ID, confidence, certainty, passage event ID and detail. Current sighting kinds are `seen_inside`/`seen_outside`; historical named `entered`/`exited` remain supported. Anonymous attendance rows are excluded.

`attendance_corrections` holds one identity correction per passage event: label, correction time, occurrence time, direction/status, camera role and confidence. Confirmed corrections can survive video removal. They do not rewrite original automatic recording evidence.

### Existing answers

| Query/data | What it offers | Limit |
| --- | --- | --- |
| Month | Days and distinct inside-evidence labels, availability/error | Already month-scoped; no timetable/final attendance verdict |
| Resolved day | Journal plus recording recovery with deduplication and journal precedence | Journal read capped at 20,000 rows; completeness matters. |
| Evidence status | `available`, `journal_available`, `journal_complete`, `recording_available` | One readable source does not establish full coverage. |
| Person events | Time/kind/identity, source/certainty, camera/score and exact covered footage links | Outside sighting is not entry. First sighting is not true arrival. |
| Movement | Confirmed entry/exit predictions deduplicated by event ID | Anonymous totals can differ from named students' crossings. |
| Review events | Unconfirmed entry/exit predictions in retained recording evidence | Not unknown people, missed crossings, all unlabeled clips or all human review cases |
| Video link | Session, relative source time and timing quality | Only when exact event time is covered; nearby clip is not substituted. |

The month cache keeps manifest fingerprints/inside labels. Day resolution reads journal and recording recovery in background threads. The browser already queries selected month/day separately. Slow loading therefore needs measurement of cold recovery, invalidation, payload, transport and client state; it cannot be explained by assuming month scoping is absent.

### Current occupancy

`status.presence`: availability, source, total, named labels and anonymous count from usable inside tracks. Names are deduplicated; anonymous count is track-based. It is a current projection, not a durable occupancy ledger or entry-minus-exit balance. Outside identities are also present in live stream state.

Unavailable inside vision means unknown occupancy, not empty. Leaving camera view does not prove leaving the room.

### Unsupported conclusions

- Unknown IDs do not identify unique people across cameras, restarts or tracker switches.
- Current student enrollment roles/state are not a historical roster for each date.
- No formal class schedule, lateness/absence policy or verified time-in-room is established by these sources.
- Subject IDs use `known:<label>`; renaming updates journal/corrections. Labels are not separate immutable student IDs.
- No observation does not prove absence; missing evidence matters.
- Similarity score is not a calibrated probability that a name is correct.

**Recommendation:** preserve the journal independently of video. Derive daily totals. Add dated roster/stable IDs/formal attendance policy only if the chosen task needs them. Define an unknown-person review case before proposing its count; existing `needs_review` cannot supply it.

Source owners: attendance store/day resolver/calendar, recording library, live presence and current client derivations.

## Passage predictions and human review

| Data | Current form | Limit |
| --- | --- | --- |
| Predictions | Event ID, direction/status, source time, confidence/reason, source/arrival roles; recent/last events | Predictions, not truth; names excluded from model features |
| Provenance | Enabled/mode, candidate/run, model/profile hashes | Prevents mixing model versions |
| Worker | Queue/capacity, submitted/processed/dropped/peak, completion/drop age, compute/lag and error | Live counters, not proved delay causes |
| Recording copies | Compact events in samples and manifest summaries | Async worker/status evidence, not exhaustive lifetime or exact emission-frame history |
| Canonical review | `review.json` findings, reviewed intervals, deferred/resolved intervals and retractions; frozen truth where created | Different from runtime review-event count |
| Crossing truth | Entry/exit, source-frame bounds, count, notes, optional frame-bounded ownership across track switches | Visually established; identity can remain unassigned. |
| Negative truth | Watched absence intervals/whole clips | Unwatched sampled gaps cannot be declared negative. |
| Frozen observations | Anonymous source-bound tracker/perception inputs and availability, detector rows where available | Recognition candidates/enrollment vectors excluded |
| Evaluation selection | Canonical benchmark manifest and media/source/selection binding | Selected coverage, not whole-archive truth |

Image pages and video are views of the same evidence, bound by source indexes and timing. Extracted pages/rendered packages are disposable; labels, observations and protected source footage are durable.

**Recommendation:** keep predictions, operator identity corrections and visually reviewed truth separate. Deferred does not mean false; empty queue does not mean correct model. Blind truth review must not expose candidate predictions. Real recordings serve evaluation/review; Passage trains/calibrates on synthetic data only.

Source owners: production Passage worker and Passage review/package/evaluation contracts.

## Enrollment and identity

| Data | Existing storage/live form | Meaning |
| --- | --- | --- |
| Identity | Local registry and hosted identities | Label, enabled/roles, backend, embeddings/keys, content hash/revision, model/provenance |
| Samples/templates | Local samples and hosted provenance | Frame/time/track when available, pose bucket, quality/diversity, template flag, source session/object/hash/media binding |
| Thumbnail | Local image saved beside registry when possible | Convenience; can be missing |
| Session | Hosted enrollment sessions | Student ID, state, source/device, frame/accepted/target/saved/template counts, quality/rejection/error, lifecycle and processing state |
| Uploaded media | Frame records/object storage | Original type/size/hash/readback; optional processing derivative with separate integrity |
| Capture guidance | Optional upload metadata | Pose/angles, scale/centering, brightness/blur, stability, face count, eligibility/calibration/sequence progress |
| Source integrity | Session media state/counts/manifest/audit/error | Retained/verified/missing/corrupt/repair/unrecoverable are distinct. |
| Model manifest | Backend, checkpoint/hash, color space, preprocessing/alignment/pipeline versions and dimension | Templates must be compatible. |
| Recovery/deletion | Local tombstones and hosted deletions/release evidence/cleanup audits | Prevents stale resurrection and supports deliberate retirement |
| Sync | Running, last result/error, processed/synced count, failures/retry | Not proof that full roster is currently readable |
| Notice | Version/acknowledgment/authorization reference where populated | Enrollment-session record, not general room-recording policy |
| Legacy research storage | Retained research sessions/frames/reports in schema | Not an active research enrollment execution path |

Browser guidance is not proof of Jetson crop acceptance. Completed upload is not completed enrollment. Missing cloud/local data is not zero enrolled people.

**Recommendation:** preserve enrollment sources/provenance through their owner. Ordinary UI needs names/roles/state, progress and useful failures, not embedding arrays or access capabilities. Do not duplicate enrollment originals into the footage archive.

Source owners: hosted schema/sync, local identity registry and profile-image storage.

## Room and devices

| Data | Current source/persistence | Actual knowledge |
| --- | --- | --- |
| Lights | Front/back relay values, online flag, query time from Tuya | Reported state; follow-up can lag command. |
| AC | Accepted virtual power, temperature, mode/fan | No physical IR readback |
| Availability | Room response/controller errors | Permission failure, cloud failure and offline device differ. |
| Automation | Saved policy; current state/eligibility, inside snapshot, separate vacancy countdowns, last action/error, restore availability and guest-session latch | Current explanation, not full action history |
| Recovery | Local policy, remembered light state and hosted-session latch | Small restart state, not identity history |
| Door | Policy, intended unlocked state, hardware-configured flag, relock time/reason/error | Intent/status, not physical position without readback |
| Occupancy input | Engine presence | Passage does not drive room occupancy. |

Light gateway and AC IR hub are independent. The presence sensor is not a qualified automation source. Desired AC temperature is not measured room temperature; actual AC power/energy use is unavailable.

A room controller exception can be returned as unavailable, empty AC/lights and `lights_online=false`. This does not prove that the gateway is physically offline. Keep failure category and independently known path states separate.

**Recommendation:** retain settings/recovery state. A bounded transition/action history could help: time, target, requested action, outcome and later readback where possible. There is no complete structured trail today. Do not save every poll or present IR acceptance as physical success, or disabled/unconfigured door as confirmed locked.

Source owners: room controller, automation/door and remote room route.

## Health, timing and engineering evidence

| Data | Existing availability | Limit |
| --- | --- | --- |
| Engine/services | State, PID/run/uptime, source/config/model identity/errors; separate service diagnostics | Engine status alone is not all services' health. |
| Cameras | Device/backend/format/settings, capture/processed/delivered/unique rate, repeats/age, restarts/reconnects, ring/scheduler state | Capture, processing and display rates differ. |
| Exposure/signal | Control/source/decision, measured/target/scene/highlight luma, clipping, requested/current gain/shutter/limits, staleness/write state, firmware low-light/transitions/errors | Selected measurements, not image truth |
| Stage times | Rolling means/call counts, 30-second percentiles and stage/queue metrics | Overlapping wall durations must not be added as GPU time. |
| Recognition progress | Queue/path admission/completion/rejection and progress | Aggregate completion is not progress proof for every track. |
| Resources | Aggregate/per-core CPU where exposed, GPU load, clocks/temps, RAM/available memory, CUDA allocated/reserved, board power and OC counters | Samples, not exact peaks or per-model electricity/memory ownership |
| Preview | Encoding rate/bytes/viewers/freshness | Local output is not external delivered FPS. |
| Recorder | Source age, actual written rate, loss/backpressure/storage/suspension | Engine health is not saved-footage health. |
| Persistent health | Selected fields in rotating JSONL; code defaults 10 seconds, 8 MiB/file and eight backups | Bounded history; no names/tracks/events/images/ROIs. Installed settings can differ. |
| Logs | Emitted service failures/startup/operations | Not exhaustive structured history; raw messages are not default client content. |
| Compute runs | Phases/demand/coverage, misses/replacements, recording/enrollment/viewer load, settings/hashes | Synthetic coverage does not establish real accuracy. |
| Traces | Perfetto scheduling/wakeups/thread epochs, optional CUDA work/flows/allocations, I/O/stacks and sampled sysfs | Explicit diagnosis, loss/observer cost visible; deep FPS is not capacity truth. |
| Replay | Source windows, predictions, truth matching/results | Claims limited to labeled coverage |

Do not persist whole live status as health history: it duplicates evidence and stores identities/tracks. Detailed traces belong to explicit engineering runs. Event precision and resource sampling are different. Syscall wait is not necessarily disk wait; CUDA span is not utilization; logical allocation lifetime is not physical residency.

**Recommendation:** bounded health and useful failure transitions; existing tools for deep diagnosis rather than a permanent dashboard profiler. Retain raw evidence for detail; expose compact findings on demand.

Source owners: engine/status metrics, health collector, shared host-resource sampler and benchmark/replay tools. This area is changing in another agent's work; do not treat this inventory as final qualification of that work.

## Possible additions and hard evidence limits

These are proposals, not implemented or approved features.

| Possible addition | Question | Smallest useful shape/cost |
| --- | --- | --- |
| Stable ID/historical roster | Who was expected that day despite renames/current enrollment? | Identity owner plus dated membership; requires policy, not more video |
| Structured human decision | Who corrected a result, why and when? | Versioned correction bound to source; original prediction preserved |
| Review-case lifecycle | What warrants review and what was resolved? | Case ID/category/source/state/decision; define case first |
| Availability coverage | Was vision/journal/video usable in this interval? | Compact transition/reason intervals independent of retained clips; coarse samples miss brief outages |
| Room action history | Why changed and did it respond? | Bounded request/result/readback transitions; IR confirmation still absent |
| Client delivery timing | Where did delay/reconnect occur? | Frame-linked send/receive/display times with clock limits; on demand |
| Thumbnail | Can one moment be checked before video? | Derived exact retained frame, source-bound cache; not another permanent archive |
| Evidence export | Can another person review it with time intact? | Relevant source files/metadata/hashes; derivatives preserve source indexes |
| Recognition failure capture | Why failed on this face? | Bounded source-bound crop/decision; extra sensitive pixels/cost |
| Higher-detail recording | Are current pixels/cadence insufficient? | Explicit bounded existing-writer path; qualify CPU/storage/usefulness |

More compute cannot recover an unsaved exposure/frame, invisible person, unknown real identity, physical AC/lock state with no readback, or human crossing truth from a prediction. New source recordings, qualified sensors or human evidence are needed.

Avoid permanent copies of calendar totals, repeated per-viewer results, every idle poll, every model tensor or unlimited diagnostics. Keep evidence once with source/provenance. Do not delete a field simply because it is not default human content.

## Essential implications for the product review

- Current month/day APIs already exist. Per-person lazy detail is a query proposal, not an existing capability. Video/raw observations should load for selected evidence, not to populate a calendar.
- Default zero review count describes unconfirmed recorded crossing predictions only. Unknown people and human deferrals are different review needs.
- Anonymous movement totals and named student crossing counts can differ without contradiction. Give each a clear scope rather than forcing equality.
- Preserve authoritative resolved day evidence; do not create a browser-specific merge rule.
- Group sightings for navigation while keeping individual facts available. Grouping does not establish visit duration or a traversal.
- Ordinary users should not need raw candidates, vectors, profiler traces and full logs to read attendance.
- A missing/unreadable recording source does not erase the independent attendance journal. One available source can still be incomplete.
- The screenshots establish symptoms only. This audit did not measure query/transport/decode/render latency. Source inspection found month scoping and background archive reads, so those symptoms need targeted verification before prescribing a rewrite.

Settle meaning only when needed: observation-based versus formal attendance, current versus historical roster, review-case definition, correction authority, retention/export needs. Recommend simple defaults and ask about genuinely unresolved priorities. Do not turn policy gaps into a complicated screen.

This brief is sufficient for a product proposal without source access. Implementing agents must verify current code and actual operation before making data/behavior changes.

---

## Technical answers for the UI reviewer

These answer the eight follow-up questions. Checked on the live Jetson on 2026-10-13, starting around 18:24 campus time, using existing authenticated reads and read-only camera-control queries. No services were stopped, no device controls changed and no enrollment was created or edited. Names are consistently replaced with `Person N`; private URLs are omitted. Field names and observed values remain real unless explicitly labeled proposed or illustrative.

All latency numbers below are Jetson-local HTTP or direct-reader measurements. They exclude laptop network, browser rendering and image display. No OS cache eviction or reboot was used. They are small samples, not latency guarantees.

### 1. Timeline: existing reads, proposed shape and cost

Today the least additional work is to reuse two sources:

- `GET /api/v1/attendance?date=YYYY-MM-DD` supplies resolved sighting times, named person, camera, source/certainty and covered footage links.
- `GET /api/v1/recordings?date=YYYY-MM-DD&include_days=false&view=review` supplies compact footage coverage and playable camera availability. It still builds the full catalog first; projection reduces bytes, not that construction cost.

Each recording's `started_at` is its coverage origin. Add each interval's relative start/end seconds to get absolute coverage times. If the compact response omits `coverage_intervals`, its single full interval is `[0, duration_seconds]`. Do not treat `session_started_at` or encoded frame time as the same origin.

**Proposed simplification, not implemented:** extend the existing selected-day response with compact `coverage` rows, using the shared day manifest snapshot directly. Do not build every detailed catalog item and then discard its fields. Keep a single coverage row per source session, its timing quality, camera availability and gaps; derive merged timeline bands for display. Sighting events stay in the authoritative day stream. No second ledger or another video store is needed. The current API already carries a whole day's sightings; per-person reads are unnecessary for the measured 23-event day.

Below are real response excerpts; arrays are deliberately limited. These are not complete-day arrays.

```json
{
  "attendance": {
    "available": true,
    "date": "2026-10-05",
    "journal_available": true,
    "journal_complete": true,
    "recording_available": true,
    "events": [
      {
        "event_id": "presence:5a6ab9330de7412780365d82b9aa1b3e:0",
        "occurred_at": 1791183200.4717562,
        "monotonic_ms": 2053946461.197114,
        "kind": "seen_outside",
        "subject_id": "known:Person 1",
        "identity_label": "Person 1",
        "camera_role": "outside",
        "track_id": 228,
        "confidence": 0.6313970883687338,
        "certainty": "observed",
        "passage_event_id": null,
        "detail": "Accepted face identity on the current camera track",
        "recording_session_id": "20261005_135252_02055264",
        "recording_at_seconds": 28.195756196975708,
        "recording_timing_quality": "source_indexed"
      },
      {
        "event_id": "presence:5a6ab9330de7412780365d82b9aa1b3e:1",
        "occurred_at": 1791183232.4300048,
        "monotonic_ms": 2053978419.446179,
        "kind": "seen_inside",
        "subject_id": "known:Person 1",
        "identity_label": "Person 1",
        "camera_role": "inside",
        "track_id": 93,
        "confidence": 0.6119369268417358,
        "certainty": "observed",
        "passage_event_id": null,
        "detail": "Accepted face identity on the current camera track",
        "recording_session_id": "20261005_135320_2508cd42",
        "recording_at_seconds": 31.745004892349243,
        "recording_timing_quality": "source_indexed"
      }
    ],
    "movement_summary": {
      "entries": 17,
      "exits": 25,
      "needs_review": 0
    },
    "review_events": []
  },
  "recording": {
    "session_id": "20261005_135252_02055264",
    "started_at": "2026-10-05T06:52:52.276+00:00",
    "duration_seconds": 28.50662,
    "coverage_intervals": [
      {
        "start_seconds": 0.0,
        "end_seconds": 28.50662
      }
    ],
    "coverage_gaps": [],
    "timing_quality": "source_indexed",
    "target_fps": 2.0,
    "videos": {
      "A": true,
      "B": true
    },
    "playable": true
  }
}
```

**Measured first/repeat costs:**

| Read | First observed HTTP read | Next reads | Scope |
| --- | --- | --- | --- |
| October month calendar | 3,008.957 ms | 13.526 / 7.187 ms | Whole requested month; pre-existing server/disk cache state unknown |
| October 5 attendance | 222.573 ms | 27.559 / 25.742 ms | Whole selected day, 23 events |
| October 5 full catalog | 145.387 ms | 14.558 / 16.369 ms | 234 sessions, roughly 367 KB; no videos decoded |
| October 13 full catalog | 20,325.544 ms | 23,567.977 / 21,923.977 ms | Grew from 2,084 to 2,090 sessions; latest replies 2,813,504 bytes |

Fresh separate reader/application caches, with OS filesystem cache already warm: month **1834.707 ms**, then **0.795/0.412 ms**; October 5 day **179.513 ms**, then **21.239/20.369 ms**. This measures application-cold work, not cold storage or full HTTP/browser startup. The proposed combined timeline is unimplemented, so it has no measured latency.

The current-day catalog remained slow on repeats. Do not use a small historical day to estimate today's load. The client GET timeout is 10 seconds; this observed catalog path can exceed it before a response arrives.

Current-day attendance was also measured: two HTTP 200 replies took **30,373.559 / 15,966.666 ms**, each **207 bytes with zero events**. Journal/recording availability and journal completeness were true. These numbers show expensive answer preparation despite a small response; they do not prove which preparation step dominates. This path also exceeds the client's 10-second GET deadline. It is separate from the much larger recording catalog.

### 2. Playback: actual path and supported speeds

`GET /api/v1/recordings/{session_id}/frame/{A|B}?at=<source-relative-seconds>&boxes=0&pose=0&labels=0` returns one JPEG, not MJPEG, MP4 range playback or HLS. The Jetson uses OpenCV to decode the saved MP4, optionally draws overlays, resizes to at most 640 pixels wide and JPEG-encodes at quality 70. The laptop/browser decodes and displays that JPEG.

The client requests A/B for the same source-relative time and commits the returned pair. The server currently has one shared decoder lock and one cached decoder per camera, so concurrent requests do not imply parallel video decoding. Nearby forward requests read forward; larger/backward jumps seek; one failed decode reopens and retries once.

Current speed choices are **1×, 2×, 4×**. Neither 0.5× nor 8× is exposed. The presentation clock determines requested source time; requests are serial, at most one pair in flight. Display requests are capped at 8 FPS or the lower recording target. Slow delivery skips obsolete display moments to preserve playback speed; it does not delete source evidence. This is not proof of frame-by-frame review at accelerated speed.

No browser end-to-end seek benchmark or sustained speed qualification was performed. The measured request times below include Jetson HTTP/decode/JPEG but no laptop transit/display. The one tested historical session is about 20.58 seconds long; it does not establish an arbitrary-time worst case.

| Request in the same historical clip | A | B |
| --- | --- | --- |

| Jump to 0 s | 25.183 ms | 18.517 ms |

| Jump to 10 s | 74.123 ms | 70.621 ms |

| Jump to 0 s | 13.663 ms | 18.600 ms |

Response headers include `X-SmartCampus-At-Seconds`, `Duration-Seconds`, `Source-Fps`, `Width`, `Height`, `Track-Count`, `Sample-Index`, `Encoded-At-Seconds`, `Timing-Quality`, `Camera-At-Seconds` and `Pair-Skew-Ms` (all with the same `X-SmartCampus-` prefix). `Source-Fps` here is the video decoder's FPS, not measured physical camera FPS. A missing/undecodable frame can return 404/422; the client treats both cameras unavailable as a failed moment, not successful blank playback.

### 3. A/B alignment and newest playable footage

For indexed recordings, both cameras resolve to the same saved sample/video index and common pair timeline. Their individual capture times remain separate in `Camera-At-Seconds`; measured skew remains in `Pair-Skew-Ms`. For a real tested moment near 10 seconds, both selected sample 150 and common time 10.015138 s; individual camera times differed by 0.086 ms. At the first pair, skew was 16.639 ms. This is source/read-completion alignment, not hardware exposure synchronization.

Across all **42,691 indexed pairs in 234 October 5 sessions**, observed skew was **p50 8.82 ms**, **p95 22.86 ms**, **maximum 57.548 ms**, with no failed session reads. That maximum applies only to this inspected retained day; no universal worst-case bound is established.

The active background session's newest timing row was **0.563 s old** when checked. Requests for that pair both returned HTTP 200 and the requested sample 23; A took 187.404 ms, B 180.382 ms. This is one successful near-live observation, not a live-edge guarantee.

The slow catalog's newest returned closed session ended about 42 seconds before its reply; direct active-session playback was fresher. The catalog can lag discovery even while frames exist. Fragmented MP4 commit, metadata flushing, decoder visibility, query delay and client delivery all affect the live edge. A thumbnail/video file's existence does not prove its tail is decodable.

### 4. Health: real excerpt, units and updates

This is a real `/api/v1/status` excerpt. Omitted fields include model/source provenance, longer lifetime counters, detailed exposure/queue state and unchanged metadata. The excerpt is not a replacement full schema. Its sample has unavailable inside presence despite zero numeric totals; that zero must not be displayed as confirmed empty.

```json
{
  "schema_version": 1,
  "version": 2,
  "state": "running",
  "age_seconds": 0.485308312,
  "streams": {
    "A": {
      "camera": {
        "index": 0,
        "name": "16MP USB Camera: 16MP USB Camer",
        "profile_id": "inside",
        "role": "inside_cam"
      },
      "processed": {
        "current_2s": 30.0,
        "current_30s": 29.967,
        "lifetime": 29.922,
        "lifetime_count": 79893
      }
    },
    "B": {
      "camera": {
        "index": 2,
        "name": "Arducam B0497 (USB3 8.3MP)",
        "profile_id": "outside",
        "role": "outside_cam"
      },
      "processed": {
        "current_2s": 30.0,
        "current_30s": 29.967,
        "lifetime": 29.922,
        "lifetime_count": 79893
      }
    }
  },
  "health": {
    "global_stages": {
      "batch_cycle_ms": {
        "count_2s": 60,
        "count_30s": 899,
        "current_2s": 33.329,
        "p50_30s": 33.366,
        "p95_30s": 33.988,
        "lifetime_mean": 33.404,
        "lifetime_min": 8.056,
        "lifetime_max": 1915.343,
        "lifetime_count": 79845
      },
      "batch_total_ms": {
        "count_2s": 60,
        "count_30s": 899,
        "current_2s": 7.292,
        "p50_30s": 7.056,
        "p95_30s": 9.343,
        "lifetime_mean": 7.432,
        "lifetime_min": 6.304,
        "lifetime_max": 59.702,
        "lifetime_count": 79846
      },
      "batch_wait_ms": {
        "count_2s": 60,
        "count_30s": 899,
        "current_2s": 25.961,
        "p50_30s": 26.167,
        "p95_30s": 26.951,
        "lifetime_mean": 25.84,
        "lifetime_min": 0.025,
        "lifetime_max": 50.111,
        "lifetime_count": 79846
      },
      "yolo_ms": {
        "count_2s": 60,
        "count_30s": 899,
        "current_2s": 5.132,
        "p50_30s": 4.837,
        "p95_30s": 6.535,
        "lifetime_mean": 5.159,
        "lifetime_min": 4.589,
        "lifetime_max": 53.389,
        "lifetime_count": 79846
      },
      "pose_decode_ms": {
        "count_2s": 0,
        "count_30s": 0,
        "current_2s": null,
        "p50_30s": null,
        "p95_30s": null,
        "lifetime_mean": 4.909,
        "lifetime_min": 4.35,
        "lifetime_max": 7.354,
        "lifetime_count": 115
      },
      "deferred_adaface_ms": {
        "count_2s": 0,
        "count_30s": 0,
        "current_2s": null,
        "p50_30s": null,
        "p95_30s": null,
        "lifetime_mean": null,
        "lifetime_min": null,
        "lifetime_max": null,
        "lifetime_count": 0
      }
    },
    "memory_total_bytes": 7976845312,
    "memory_available_bytes": 3974713344,
    "cpu_temp_c": 58.3,
    "gpu_temp_c": 57.5,
    "board_power_w": 9.4682,
    "gpu_clock_hz": 816000000,
    "emc_clock_hz": null,
    "oc3_count": 2
  },
  "presence": {
    "available": false,
    "source": "inside_tracks",
    "total": 0,
    "named": [],
    "anonymous": 0
  },
  "host_resources": {
    "cpu": {
      "overall_percent": 28.3,
      "cores": [
        {
          "id": 0,
          "util_percent": 30.5,
          "frequency_mhz": 1728.0
        },
        {
          "id": 1,
          "util_percent": 22.4,
          "frequency_mhz": 1728.0
        },
        {
          "id": 2,
          "util_percent": 23.2,
          "frequency_mhz": 1728.0
        },
        {
          "id": 3,
          "util_percent": 24.2,
          "frequency_mhz": 1728.0
        },
        {
          "id": 4,
          "util_percent": 36.2,
          "frequency_mhz": 1728.0
        },
        {
          "id": 5,
          "util_percent": 33.2,
          "frequency_mhz": 1728.0
        }
      ],
      "load1": 2.12,
      "load5": 2.08,
      "load15": 1.8
    },
    "gpu": {
      "util_percent": 11.0,
      "clock_mhz": 816.0
    },
    "services": {
      "engine": {
        "cpu_percent": 102.0,
        "memory_mib": 1530.4,
        "tasks": 41,
        "active": true
      },
      "terminal": {
        "cpu_percent": 17.7,
        "memory_mib": 75.0,
        "tasks": 13,
        "active": true
      },
      "recorder": {
        "cpu_percent": 10.8,
        "memory_mib": 253.3,
        "tasks": 23,
        "active": true
      },
      "remote": {
        "cpu_percent": 1.1,
        "memory_mib": 189.2,
        "tasks": 31,
        "active": true
      },
      "telemetry": {
        "cpu_percent": 0.0,
        "memory_mib": 9.8,
        "tasks": 1,
        "active": true
      }
    },
    "sampled_at_monotonic_ns": 57817391289536
  },
  "recorder": {
    "mode": "background",
    "effective_fps": 2.0,
    "writer_pairs": 48,
    "writer_drops": 0,
    "source_age_seconds": 0.03
  }
}
```

**Metric field map:** engine status is published about every 0.5 s; the client polls status at 1 Hz. Full stage-window snapshots refresh every 2 s. Engine resource reads refresh every 2 s; shared remote host-resource sampling runs on demand at most once per second. These are snapshot rates, not the underlying frame/model call rates.

| Path/group | Unit and meaning | Scope/update |
| --- | --- | --- |
| `age_seconds` | Seconds since source status publication | Each read; stale/missing engine status produces HTTP 503 |
| `streams.{A,B}.processed.current_2s/current_30s` | Processed frames/s | Rolling 2/30 s rate |
| `streams.{A,B}.capture_health.capture.*` | Capture frames/s | Separate from processed/delivered rate |
| `capture_health.capture_freshness.*` | Delivered/unique FPS, repeat ratio and run count | Camera freshness, where exposed |
| `capture_health.latest_frame_age_ms` | Source frame age in milliseconds | Live status |
| `capture_health.capture_cpu.all_threads_ms/caller_thread_ms` | CPU milliseconds per delivered frame | Caller is included in all threads, not additive. |
| `capture_health.capture_stages.{read_ms,normalize_ms,publish_ms,prepare_ms}` | Wall milliseconds per captured-frame stage | Read includes sensor wait; prepare is camera resize/pad, not the YOLO batch upload. |
| `host_resources.cpu.overall_percent` | Busy percentage across aggregate CPU time | At most 1 Hz; first/missing counter can be null |
| `host_resources.cpu.cores[].{util_percent,frequency_mhz}` | Per-core busy %, MHz | At most 1 Hz |
| `host_resources.cpu.{load1,load5,load15}` | Load averages, not CPU % | At most 1 Hz |
| `host_resources.gpu.{util_percent,clock_mhz}` | Sampled GPU %, MHz | At most 1 Hz |
| `host_resources.services.*.{cpu_percent,memory_mib,tasks,active}` | % of one core (can exceed 100), MiB, task count, boolean | At most 1 Hz; unavailable counters null |
| `health.*_bytes` | Bytes: host memory/RSS/swap and CUDA allocated/reserved/peaks | Resource snapshots; CUDA measures do not cover every native allocation. |
| `health.{cpu_temp_c,gpu_temp_c,board_power_w}` | Celsius, Celsius, module watts | Every 2 s resource refresh |
| `health.{cpu_clock_khz,cpu_max_khz,gpu_clock_hz,emc_clock_hz}` | kHz, kHz, Hz, Hz | Every 2 s resource refresh |
| `health.oc3_count` | Latched event count | Not present power or a temperature |
| `health.{uptime_seconds,system_uptime_seconds}` | Engine/system seconds | Status snapshots |
| `health.{batch_rate,target_pair_fps,batching_ratio}` | Batches/s, selected pair FPS, ratio | Different from physical camera FPS |
| `remote_transport` | Active/viewer counts, encode FPS/bytes and encode wall-time windows | Shared encoder snapshot; not external delivered FPS |
| `recorder.{effective_fps,writer_pairs,writer_drops,source_age_seconds}` | Selected effective target, written/drop counters, seconds | Recorder status about 1 Hz; written rate requires counter/time deltas. |
| `streams.{A,B}.detector_signal.{enabled,usable,luma,reject_below,resume_above}` | Booleans and sampled 0–255 brightness/control thresholds | Unusable camera vision can coexist with fresh capture/processed counters. |
| `recorder.retention.*` | Bytes, counts and storage/cleanup flags | Latest recorder/storage read; reserve is not footage duration. |
| `passage.worker.{compute_ms,lag_ms}` | Worker call/lag milliseconds | Worker windows, separate from engine submission time |
| `passage.worker` queue/drop/age fields | Items/counters/seconds | Bounded worker state |

All `MetricWindow` objects use `count_2s`, `count_30s`, `current_2s` (mean of observations), `p50_30s`, `p95_30s` and lifetime stats. Counts are samples of that metric, not a universal count of model calls. No observations yields count 0 and null duration; a recorded zero yields positive count and numeric 0. Missing field/stale status is distinct. Some per-cycle bookkeeping records zero even when no face work runs; pose timing counts only real pose calls.

**Global stage names observed in this response (all durations in ms unless grouped below):**

Duration: `yolo_ms`, `yolo_preprocess_ms`, `yolo_inference_ms`, `yolo_postprocess_ms`, `yolo_output_copy_ms`, `yolo_rows_decode_ms`, `pose_decode_ms`, `pose_preprocess_ms`, `pose_inference_ms`, `pose_postprocess_ms`, `tracking_ms`, `recognition_ms`, `recognition_prepare_ms`, `inline_adaface_ms`, `recognition_resolve_ms`, `anti_spoof_ms`, `deferred_adaface_ms`, `deferred_matching_ms`, `batch_cycle_ms`, `batch_total_ms`, `batch_wait_ms`, `batch_manifest_ms`, `batch_model_ms`, `batch_model_residual_ms`, `batch_model_overlap_ms`, `batch_exposure_ms`, `batch_preview_submit_ms`, `batch_recording_hotpath_ms`, `batch_other_ms`, `preview_ms`, `recording_prepare_ms`, `recording_publish_ms`, `passage_ms`, `enrollment_ms`, `enrollment_pose_ms`, `enrollment_adaface_ms`, `status_ms`.

Items per observation: `pose_batch_size`, `pose_fresh_count`, `pose_cached_count`, `anti_spoof_batch_size`, `detection_count`, `tracker_active_count`, `tracker_lost_count`, `batch_size`.

Per-stream stage fields also include `tracking_ms`, `face_candidate_ms`, `pose_face_ms`, `pose_candidates` (count), `quality_ms`, `anti_spoof_prepare_ms`, `anti_spoof_ms`, `anti_spoof_live_score`, `anti_spoof_spoof_score` (scores), `adaface_ms`, `matching_ms`, `exposure_ms`.

`batch_cycle_ms` is cadence between processing cycles; `batch_wait_ms` waits for fresh camera input; `batch_total_ms` is camera-batch work excluding later face batches. Model/CPU work can overlap. The selected per-stage averages cannot be added to recover GPU time or one frame's complete critical path.

**“5 of 5 services”:** the remote sampler exposes engine, terminal, recorder, remote and telemetry. Its current `active` value is **cgroup-directory existence**, not a `systemctl is-active` result or full health check. The UI counts true booleans among known service flags. Therefore 5/5 is a process-group presence indicator, not proof of camera freshness, successful recording or all runtimes working. If the redesign promises service health, this contract needs a stronger source.

### 5. Camera controls: measured driver inventory

Read through `POST /api/v1/control`, action `camera.controls.get`, params `{"slot_id":"A"}` or B. This action is read-only. Each returned control has `name`, `label`, `type`, `minimum`, `maximum`, `step`, `default`, `value`, `options`, `flags`, `inactive`, `read_only`, `source`.

Only listed controls are driver-exposed on that camera. An omitted control is not supported through this inventory; a listed inactive control is supported but unavailable in the current mode. All listed controls were `read_only=false`, source `driver`. Values are a snapshot; adaptive exposure can change them. Range/step values use raw driver units; do not label exposure/gain as physical units without verified conversion.

**Camera A:**

| Name | Type | Min | Max | Step | Default | Observed value | Inactive |
| --- | --- | --- | --- | --- | --- | --- | --- |

| brightness | int | -64 | 64 | 1 | 0 | 0 | False |

| contrast | int | 0 | 64 | 1 | 32 | 32 | False |

| saturation | int | 0 | 128 | 1 | 64 | 128 | False |

| hue | int | -40 | 40 | 1 | 0 | 0 | False |

| white_balance_automatic | bool | — | — | 1 | 1 | 1 | False |

| gamma | int | 72 | 500 | 1 | 100 | 100 | False |

| gain | int | 0 | 100 | 1 | 0 | 100 | False |

| power_line_frequency | menu | 0 | 2 | 1 | 2 | 1 | False |

| white_balance_temperature | int | 2800 | 6500 | 1 | 4600 | 4600 | True |

| sharpness | int | 0 | 6 | 1 | 3 | 3 | False |

| backlight_compensation | int | 0 | 2 | 1 | 1 | 0 | False |

| auto_exposure | menu | 0 | 3 | 1 | 3 | 1 | False |

| exposure_time_absolute | int | 1 | 5000 | 1 | 157 | 200 | False |

| exposure_dynamic_framerate | bool | — | — | 1 | 0 | 0 | False |

| pan_absolute | int | -36000 | 36000 | 3600 | 0 | 0 | False |

| tilt_absolute | int | -36000 | 36000 | 3600 | 0 | 0 | False |

| zoom_absolute | int | 0 | 9 | 1 | 0 | 0 | False |

Menu `power_line_frequency`: 0 = Disabled, 1 = 50 Hz, 2 = 60 Hz.

Menu `auto_exposure`: 1 = Manual Mode, 3 = Aperture Priority Mode.

**Camera B:**

| Name | Type | Min | Max | Step | Default | Observed value | Inactive |
| --- | --- | --- | --- | --- | --- | --- | --- |

| brightness | int | -64 | 64 | 1 | 0 | 0 | False |

| contrast | int | 0 | 20 | 1 | 10 | 10 | False |

| saturation | int | 0 | 15 | 1 | 10 | 10 | False |

| white_balance_automatic | bool | — | — | 1 | 1 | 1 | False |

| gain | int | 100 | 20000 | 1 | 100 | 16000 | False |

| power_line_frequency | menu | 0 | 2 | 1 | 0 | 1 | False |

| white_balance_temperature | int | 2300 | 6500 | 1 | 4500 | 4500 | True |

| backlight_compensation | int | 0 | 1 | 1 | 0 | 1 | False |

| auto_exposure | menu | 0 | 3 | 1 | 0 | 0 | False |

| exposure_time_absolute | int | 5 | 10000 | 1 | 5 | 180 | True |

Menu `power_line_frequency`: 0 = Disabled, 1 = 50 Hz, 2 = 60 Hz.

Menu `auto_exposure`: 0 = Auto Mode, 1 = Manual Mode.

- **Apply:** sends `camera.controls.set` per changed field and uses driver readback. Any manual setting disables adaptive exposure for that stream.
- **Defaults:** changes the browser draft to driver defaults for writable, active controls. It does not immediately change hardware or startup policy; Apply is still needed.
- **Save startup:** sends `camera.profile.save` with the controls applied in that editing session, not a snapshot of every adaptive value. The engine atomically merges them into its config's `camera.profiles.<profile_id>.uvc_controls` (or default camera controls). Normally this is `pipeline/production/config.json`. It is separate from Apply.
- **Adaptive:** `camera.exposure.set_enabled` enables/disables the engine's adaptive exposure controller, not simply UVC firmware auto-exposure. Enabling A currently restarts its reader to recover/reapply the 30 FPS manual startup controls, then syncs the controller. This is not an entirely passive display toggle. The enable flag itself is not persisted by this action.

### 6. Room failures, automation and reported time

Real current `/api/v1/room` response:

```json
{
  "available": false,
  "error": "Tuya API error 28841002: No permissions. Your subscription to cloud development plan has expired.",
  "ac": {},
  "lights": {},
  "lights_online": false,
  "automation": {
    "policy": {
      "enabled": false,
      "empty_minutes": 5,
      "ac_empty_minutes": 15,
      "access_mode": "open",
      "arrival_action": "restore",
      "arrival_setup": {
        "front_light": true,
        "back_light": true,
        "ac_power": true,
        "ac_temperature": 23,
        "ac_mode": "cool",
        "ac_fan": "auto"
      }
    },
    "state": "disabled",
    "light_empty_seconds_remaining": null,
    "ac_empty_seconds_remaining": null,
    "last_action": "",
    "error": "",
    "has_saved_room_state": true,
    "eligible": null,
    "hosted_session_active": false,
    "inside": null
  },
  "door": {
    "policy": {
      "enabled": false,
      "allowed_roles": [
        "student",
        "teacher",
        "admin",
        "cleaner"
      ],
      "relock_seconds": 30
    },
    "unlocked": false,
    "hardware_configured": false,
    "relock_seconds_remaining": 0,
    "reason": "disabled",
    "error": ""
  }
}
```

Failure categories are currently **not structured enums**. The API carries a human error string. Permission/expired subscription can look like the real sample above; cloud HTTP failures use `Tuya HTTP <status>: ...`; transport/timeouts use `Tuya request failed: ...`; device offline can be a false online flag in a successful read or a Tuya error on a command. These other categories are source-confirmed possibilities, not failures induced in this audit.

Illustrative status error shape: `{"available":false,"error":"Tuya request failed: timed out","ac":{},"lights":{},"lights_online":false,"automation":{...},"door":{...}}`. The omitted objects are independent snapshots. An illustrative command failure is HTTP 400 with `{"error":"Tuya API error <code>: <message>"}`; unconfigured controller returns HTTP 503. These are examples, not real samples of each failure.

The current room status call reads AC then lights in one controller operation. Either exception collapses both device sections into one unavailable response. This does **not** establish that both independent devices are offline. Automation and door are appended separately even after the device query fails.

| Automation field | Allowed values |
| --- | --- |
| `enabled` | Boolean |
| `empty_minutes`, `ac_empty_minutes` | Integer 0–240; zero means a 3-second quick-test vacancy interval, not immediate shutdown |
| `access_mode` | `open`, `recognized_only`, `hosted_guests` |
| `arrival_action` | `restore`, `preset`, `nothing`; restore is lights only |
| `arrival_setup.front_light`, `.back_light`, `.ac_power` | Booleans |
| `arrival_setup.ac_temperature` | Integer 16–30 C, desired setpoint |
| `arrival_setup.ac_mode` | `cool`, `heat`, `auto`, `fan`, `dry` |
| `arrival_setup.ac_fan` | `auto`, `low`, `medium`, `high` |

Live automation adds `state`, two vacancy countdowns, `last_action`, `error`, `has_saved_room_state`, `eligible`, `hosted_session_active`, `inside`. Countdown can be null when no vacancy interval is active. Presence unavailable pauses decisions; it does not mean empty.

Door policy: `enabled`, `allowed_roles` from `student/teacher/staff/admin/cleaner`, `relock_seconds` integer 1–600. Snapshot: `unlocked`, **`hardware_configured`** (the current GPIO availability field), countdown, reason/error. Current actuator is logical/unconfigured; there is no actual GPIO level or physical lock-position readback field.

Room update endpoints: `POST /api/v1/room/control`, `/room/automation`, `/room/door`. Light target uses `target=light`, `load=front|back`, `state` boolean; AC target uses `target=ac` with power/setpoint/mode/fan. No mutation was tested.

“Reported 2:14 PM” is not a current label found in the UI source. If the redesign uses `room.updated_at`, it is **Jetson query-completion wall time**, not the relay's last transition time or AC physical readback. Error responses may omit it. Lights are cloud-reported relay state; AC is accepted virtual state with no physical IR confirmation.

### 7. Attendance, unnamed sightings and reconnects

The real day sample under question 1 has person, camera role, time, certainty/source and exact footage links. `historical_source` may be absent for journal events; recording recovery sets it. Do not invent a `source` field for every event: an absent historical source plus journal origin is different from `recording` or `recording_manual`. `occurred_at` is Unix seconds; `monotonic_ms` is device-run timing and cannot be compared to browser time. `camera_role` is inside/outside; role maps to A/B here, rather than a literal per-event `camera` field.

Unknown history can be extracted **without decoding video** from saved `samples.jsonl` and source timing. There is no current daily unknown-sightings endpoint. This audit scanned all 234 October 5 sessions, 42,691 pairs, in **4,750.739 ms**, and found **800 unnamed track fragments** grouped by session/camera/track. They are not unique people. Unsaved frames, dark placeholders and missing recognition fields limit interpretation; they cannot become verified anonymous visits.

If the product needs this view, use an owner-derived fragment summary/index with source spans and availability, not a full archive scan on every page poll. Do not equate unknown history with the current `needs_review` count. Month/day timings are in question 1.

The preview marks reconnecting after five seconds without a complete framed image. A closed/broken stream, engine/encoder/service restart, auth/network interruption or stalled delivery can reach that timer. The last image remains visibly stale. No one of those causes was proved for the screenshots.

The recorded catalog request exceeds the client's 10-second GET deadline and can explain failed catalog loading. It does not by itself prove the cause of preview reconnects. Live streams and data requests are separate; contention can still affect them. Correlate frame counters, received frame gaps and request timing before attributing the reconnect to attendance logic.

### 8. Enrollment fields, actions and new capture

Real current identity/sync excerpt (names replaced):

```json
{
  "state": "running",
  "active_backend": "adaface-scrfd-ir101-webface12m-rgb-v1",
  "identity_count": 6,
  "enabled_identity_count": 6,
  "identity_states": [
    {
      "label": "Person 1",
      "enabled": true,
      "role": "student",
      "roles": [
        "student",
        "admin"
      ],
      "embedding_count": 11
    },
    {
      "label": "Person 2",
      "enabled": true,
      "role": "admin",
      "roles": [
        "admin"
      ],
      "embedding_count": 11
    },
    {
      "label": "Person 3",
      "enabled": true,
      "role": "student",
      "roles": [
        "student"
      ],
      "embedding_count": 11
    },
    {
      "label": "Person 4",
      "enabled": true,
      "role": "student",
      "roles": [
        "student"
      ],
      "embedding_count": 11
    },
    {
      "label": "Person 5",
      "enabled": true,
      "role": "student",
      "roles": [
        "student"
      ],
      "embedding_count": 11
    },
    {
      "label": "Person 6",
      "enabled": true,
      "role": "student",
      "roles": [
        "student"
      ],
      "embedding_count": 11
    }
  ],
  "running": true,
  "last_result": "subscribed",
  "last_error": null,
  "consecutive_failures": 0,
  "retry_seconds": 2.0
}
```

`identity_states[]` currently provides `label`, `enabled`, legacy `role`, `roles[]` and `embedding_count`. It does not provide per-identity target, pose progress or last-updated time. Eleven embeddings is not eleven captured poses: templates can be derived. Local sample records carry bucket/quality/source metadata; hosted identities have `updatedAt`, revision/content/model/provenance. Those fields are not automatically exposed by the current desktop identity list.

Identity edits use the existing `POST /api/v1/control` envelope:

```json
{"version":1,"request_id":"CLIENT-GENERATED-ID","action":"identity.set_enabled","params":{"label":"Person 1","enabled":false}}
```

This is illustrative; no identity was deactivated. Success shape is `{"version":1,"request_id":"same-id","ok":true,"result":{"label":"Person 1","enabled":false},"error":null}`. Responses are completion results, not streamed progress. Identity actions have a longer server control wait, currently 35 seconds; the client checks response ID/ok and updates status afterward.

| Action | Params | Success result |
| --- | --- | --- |
| `identity.rename` | `old_label`, `new_label` | `renamed` boolean |
| `identity.set_enabled` | `label`, `enabled` | Label and enabled state |
| `identity.set_roles` | `label`, `roles` | Label and normalized roles |
| `identity.set_role` | `label`, `role` | Legacy single-role edit |
| `identity.delete` | `label` | `deleted` boolean |
| `enrollment.retry` | Optional `session_id` | `queued` boolean and reason if unavailable |

**New capture is in the hosted student web app, not a desktop `enrollment.start` REST endpoint.** Current flow: seven guided browser pose captures → Convex `enrollment.createSession` → `r2.createFrameUploadUrls` action → source/processing uploads → `enrollment.markFramesUploaded` → Jetson validation/processing → reactive `enrollment.getSessionStatus`. Access/session authorization is required; capabilities are not UI fields to expose. Desktop currently lists/edits identities and retries hosted sessions; adding capture there is a product change.

Session status values: `created`, `uploading`, `uploaded`, `processing`, `completed`, `failed`, `canceled`. The status query fields are `status`, `frameCount`, `acceptedCount`, `targetCount`, `savedEmbeddingCount`, `templateEmbeddingCount`, optional `qualityScore`, `latestRejectionReason`, `error`, `updatedAt` (Unix ms). During capture the browser also has local guide/step/upload progress; do not confuse it with backend-accepted samples.

Illustrative field-shape example, not a new live capture:

```json
{"status":"processing","frameCount":7,"acceptedCount":0,"targetCount":7,"savedEmbeddingCount":0,"templateEmbeddingCount":0,"updatedAt":1791891000000}
```

Seven backend buckets target one selected sample each: `frontal`, `left_34`, `left`, `right_34`, `right`, `vertical`, `down`. The browser names the upward guide `up` but uploads `vertical`. Local coverage rows use `bucket`, `accepted`, `target`, `completed`; that coverage array is not returned by the hosted session status query today.

Guide target angles in degrees: frontal yaw ±12/pitch ±14/roll ±10; partial left yaw −30 to −14, right 14 to 30; full left −58 to −38, right 38 to 58; those turn guides pitch ±16/roll ±12; up pitch 16–28, down −20 to −14 with yaw ±16/roll ±12. Guide success is not backend acceptance; source verification, crop/quality, supported pose, diversity/duplicate checks and actual processing still matter.

Backend sample quality score is `0.30*confidence + 0.25*blur + 0.25*size + 0.20*brightness`, with bounded terms: blur `v/(v+45)`, size `min(1, face_side/(2*minimum_face_size))`, brightness `max(0,1-abs(luma-135)/135)`. Highest-quality eligible samples are selected per bucket; the final score averages selected samples. It is a ranking measurement, not probability of correct identity. It should not be the ordinary UI's main explanation of enrollment success.

### What the reviewing agent can finish now

There is enough verified data to map ordinary attendance, evidence, health, camera and room flows. The main implementation gaps are a cheap large-day coverage/catalog path; optional unnamed-history projection if chosen; honest independent room-path failures/service-health semantics; and any desktop capture feature the user actually wants.

Unmeasured facts remain: external-network/browser seek latency and sustained speed behavior; universal skew/live-edge guarantees; physical AC/lock readback; and a proved cause of the screenshot reconnects. Treat these as bounded implementation checks, not reasons to postpone all product decisions or invent values.
