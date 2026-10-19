# SmartCampus dashboard — living execution plan

> **Temporary working document.** This file exists only while the dashboard architecture, redesign, and qualification are in progress. Keep it current instead of appending a diary. When all sections are complete, move durable decisions/evidence into the normal owner docs and receipts, then **delete this file**. Git history is the archive.

## Goal

Build the simplest ideal SmartCampus dashboard that:

- preserves the approved HTML UI/UX in `ui/dashboard/reference/SmartCampus.html`;
- works from one web application on desktop, phone, tablet, and normal browsers;
- protects Jetson camera, inference, recognition, and recording capacity from dashboard load;
- displays the freshest available processed camera preview at the produced rate, targeting 30 FPS when the Jetson produces 30 FPS;
- minimizes capture-to-screen latency, time to first image, avoidable copies/parsing, bandwidth, and per-viewer Jetson work;
- keeps Health, Cameras, Room, Attendance, Recordings, Enrollment, Unnamed profiles, overlays, recovery, and control behavior correct;
- is easy for humans and LLM agents to modify, diagnose, test, deploy, and hand off;
- can later support secure public-web access without turning the private Jetson service into an unsafe public application server;
- adds dependencies, services, protocols, databases, native code, or abstractions only when measured evidence shows that they earn their complexity.

The goal is **not** to preserve the current dashboard implementation. Dashboard code can be rewritten or deleted when the result is simpler and better. Preserve proven pipeline semantics, evidence, timing, and hardware behavior unless a replacement is demonstrated to be better.

## Fixed design reference

`ui/dashboard/reference/SmartCampus.html` is the authoritative visual and interaction reference.

It is a prototype with fake data. Use it for:

- layout;
- navigation;
- typography;
- spacing;
- color;
- light/dark theme;
- animation/motion;
- responsive behavior;
- persistent camera rail;
- always-on timeline/player interaction;
- screen composition and information hierarchy.

Do **not** copy its fake state/data model into production. Do **not** redesign existing screens because the current React implementation differs. Production data and capabilities must be fitted into this design language.

The reference currently contains six primary tabs:

1. Health
2. Cameras
3. Room
4. Attendance
5. Recordings
6. Enrollment

Production also has **Unnamed profiles**. Its final placement must extend the approved design rather than replace it.

---

## Definition of done

Delete this plan only when all items below are true.

- [ ] Approved HTML design is reproduced; intentional differences are documented and accepted.
- [ ] Every required production capability exists in the final UI.
- [ ] Live paired camera viewing is qualified at the selected transport/settings.
- [ ] 30 FPS display is achieved when the processed preview source actually supplies 30 FPS.
- [ ] Capture-to-browser presentation latency, time to first image, delivered/displayed FPS, bandwidth, and Jetson cost are measured.
- [ ] Multiple viewers do not create duplicate model work or duplicate per-viewer image encode.
- [ ] Recording browsing/playback is responsive and preserves exact evidence/timing semantics.
- [ ] Attendance preserves campus-day and evidence semantics.
- [ ] Room, camera, identity, profile, display, service, and enrollment mutations have clear success/failure/recovery behavior.
- [ ] Desktop and representative mobile browsers are validated.
- [ ] Public-web trust/auth/routing boundary is decided before public exposure.
- [ ] Web/native update behavior is decided.
- [ ] Whole-system loaded qualification passes or remaining limits are accepted explicitly.
- [ ] Old UI code, rejected experiments, dead flags, and unused dependencies are removed.
- [ ] Durable architecture decisions are written in `ui/dashboard/dashboard.md` and other owners only where their contracts changed.
- [ ] Final broad repository verification passes.
- [ ] This file is deleted.

---

# How to use this plan

## Status markers

Use these markers only:

- `TODO` — not started.
- `ACTIVE` — current investigation or implementation.
- `BLOCKED` — cannot continue without a concrete dependency/decision.
- `DONE` — exit criteria are satisfied with evidence.
- `REJECTED` — alternative was tested/researched and lost.

Only one or two sections should normally be `ACTIVE`.

Do not mark work `DONE` because code exists. Mark it `DONE` when the section's exit criteria are verified.

## Agent loop for every section

This is the core working method. A section can take hours and many agent passes.

1. **Read owners and current code.**
2. **State the exact question.**
3. **Measure current behavior.**
4. **Research the strongest realistic alternatives.**
5. **Critique the current favorite and try to disprove it.**
6. **Run the smallest experiment that can decide the question.**
7. **Measure the whole system, not only the changed function/process.**
8. **Write the current best answer and evidence limits below that section.**
9. **Repeat 3–8 until the answer stops changing for evidence-based reasons.**
10. **Choose the simplest winner.**
11. **Implement only the winner.**
12. **Validate it under the section's real workload.**
13. **Delete rejected trial machinery.**
14. **Mark the section `DONE` and move to the next section.**

If later evidence invalidates a `DONE` decision, reopen it. This document is living working memory, not a promise to old conclusions.

## What to update during a work session

Under the active section, maintain this compact block:

```text
Current question:
Current best answer:
Evidence:
What changed:
Validation:
Rejected alternatives:
Open uncertainty:
Next action:
```

Rewrite stale notes. Do not append a chronological work log.

## Fresh-context startup

An agent starting cold should:

1. Read `AGENTS.md`.
2. Read this file.
3. Read `ui/dashboard/dashboard.md`.
4. Open `ui/dashboard/reference/SmartCampus.html`.
5. Read additional owners only when that section crosses their boundary:
   - `pipeline/pipeline.md`
   - `pipeline/cameras/cameras.md`
   - `jetson/jetson.md`
   - `classroom/classroom.md`
6. Run `git status`; preserve unrelated changes.
7. Continue the first `ACTIVE` section, otherwise the first `TODO` section.

Do not use this chat as required context. Everything necessary to continue should be in current code, owner docs, retained receipts, the design reference, and this plan.

---

# Starting facts

These are current facts or retained evidence, not untouchable architecture.

- Dashboard owner is `ui/dashboard/`.
- Current frontend is React 19 + TypeScript + Vite.
- Current frontend runtime dependencies are only React and React DOM.
- Current Jetson dashboard server is Python + Starlette + Uvicorn.
- Production Jetson serves the compiled dashboard directly; Node does not run for the production dashboard.
- Current desktop app is a thin Tauri webview shell; it does not own dashboard networking or camera logic.
- One production engine owns cameras/models. Dashboard, recorder, terminal, and telemetry consume published results.
- Current preview publisher is latest-only/bounded.
- Current selected preview is 640×360, target 30 FPS, JPEG quality 72.
- Remote service JPEG-encodes each camera preview once and shares the encoded frame among viewers.
- Current browser transport is a framed binary HTTP response carrying frame metadata + JPEG bytes.
- Current client creates a Blob/object URL per JPEG. End-to-end browser decode/presentation latency is not yet fully qualified.
- Short direct transport checks have delivered about 30 FPS and fast first frames, but server/client receipt is **not** proof of capture-to-screen latency.
- Camera capture FPS, processed engine FPS, preview-published FPS, network-delivered FPS, and browser-displayed FPS are different metrics.
- Project receipts have rejected several “faster” local changes because they did not improve the whole appliance. Reuse those receipts before reopening old experiments.
- Current Jetson does not have a selected hardware H.264 encode path. Software H.264 remains a valid live-transport experiment if it wins whole-system testing.
- Recording storage currently uses fragmented MPEG-4 through FFmpeg. Existing recording codec tests do not justify replacing it merely for browser convenience.
- Recording review can decode source-indexed frames and apply exact saved overlays/timing.
- Attendance dates use campus `Asia/Phnom_Penh` day, not viewer-local browser day.
- Production navigation currently adds `Unnamed profiles` beyond the six HTML prototype tabs.
- Private deployment currently assumes Jetson/Tailscale trust boundaries. Public web requires separate authentication/authorization/routing design.
- Existing root `plan.md` owns passive enrollment research. Do not overwrite it or duplicate its work here.

---

# Section tracker

| # | Section | Status | Primary output |
| --- | --- | --- | --- |
| 0 | Baseline + design/capability contract | DONE | Final requirements/capability matrix |
| 1 | Live camera source-to-screen path | DONE | Selected transport/render path |
| 2 | Data/API contract and update model | DONE | Minimal owner-derived API surface |
| 3 | Recording storage + playback | DONE | Selected playback architecture |
| 4 | Frontend architecture + HTML shell | ACTIVE | Final component/state structure |
| 5 | Health | TODO | Production screen parity |
| 6 | Cameras | TODO | Production screen parity |
| 7 | Room | TODO | Production screen parity |
| 8 | Attendance | TODO | Production screen parity |
| 9 | Recordings | TODO | Production screen parity |
| 10 | Enrollment | TODO | Production screen parity |
| 11 | Unnamed profiles | TODO | Missing capability integrated |
| 12 | Public web + security + multi-site | TODO | Trust/routing/auth architecture |
| 13 | Desktop/mobile/install/updates | TODO | Distribution decision |
| 14 | Whole-system qualification | TODO | Evidence that selected system works |
| 15 | Cleanup + plan deletion | TODO | Final owners only; this file removed |

---

# 0. Baseline + design/capability contract

**Status: `DONE`**

## Goal

Turn the approved HTML and current production dashboard into one testable final capability contract before major implementation.

## Questions

- Which prototype behaviors are deliberate UX versus fake-data simulation?
- Which production capabilities are missing from the HTML?
- What must remain persistent across tabs?
- How should Unnamed profiles fit the approved navigation?
- Which admin/recovery controls should be primary versus advanced?
- Does “30 FPS” mean processed annotated preview frames, or independent raw camera video when inference is below 30 FPS?

## Work

- [x] Copy approved HTML into `ui/dashboard/reference/SmartCampus.html`.
- [x] Inventory prototype screens, persistent regions, responsive states, theme, controls, motion, and player behavior.
- [x] Inventory every current production dashboard capability and mutation.
- [x] Build a matrix: `HTML prototype` / `production today` / `required final`.
- [x] Decide placement for missing capabilities.
- [x] Define visual parity review viewport sizes.
- [x] Define measurable performance targets.

## Capability contract

| Capability | HTML prototype | Production today | Final requirement |
| --- | --- | --- | --- |
| Persistent paired camera rail | Yes | Yes, with page-owned recording preview handoff | One persistent owner for live and recorded modes |
| Timeline/player | Always visible | Recording page owns playback state | Always-visible shared player matching the prototype |
| Live overlays | Boxes, pose, names, diagnostics | Real shared Jetson overlay controls | Preserve semantics; optimistic UI with rollback |
| Health | Designed | Real status/resource/model data | Fit real data into prototype cards without invented health claims |
| Cameras | Designed | Exposure/adaptive/profile controls | Preserve every real control using prototype interaction language |
| Room | Designed | Lights, AC, automation, door/access | Preserve partial-failure and one-way IR semantics |
| Attendance | Designed | Calendar, named sightings, evidence jumps | Preserve campus-day and evidence semantics; shared player owns footage |
| Recordings | Designed | Catalog, gaps, Passage events, exact frames, identity correction | Preserve exact evidence and gaps; shared player owns playback |
| Enrollment | Designed | Enable/disable, roles, rename, delete, retry | Preserve all mutations and recovery; destructive actions remain explicit |
| Unnamed profiles | Missing | Real review/naming/group correction flow | Add a seventh nav tab using the existing tab visual pattern |
| Display/LCD controls | Not a primary prototype screen | Real display mode controls | Keep as secondary/advanced control in the shell/Health context |
| Service start/stop/restart | Not a primary prototype screen | Real controls | Keep advanced; do not promote into normal navigation |
| Connection/auth configuration | Prototype assumes local data | Same-origin Jetson + optional bearer token | Keep outside primary task UI; future public auth is Section 12 |

## Fixed UX decisions

- Navigation keeps the prototype order and adds **Unnamed profiles** after Enrollment using the same tab component and responsive short-label behavior.
- The left camera/player rail is one application-level owner. Pages can request playback/navigation state but cannot mount competing media controllers.
- Live preview means the latest **processed/annotated preview produced by the engine**, with no client-side FPS cap. It is intentionally not a second raw-camera pipeline.
- When inference produces fewer than 30 preview frames per second, the dashboard shows those freshest frames instead of inventing/interpolating or duplicating camera work.
- Recovery/service/display controls remain available but visually secondary to the six designed tasks plus Unnamed profiles.
- Fake prototype modes (Loaded/Loading/No footage/Device error) are development states, not production title-bar controls.

## Visual parity targets

Review at minimum:

- 1500×920 — current native-shell default and primary desktop reference.
- 1180×820 — compact desktop/tablet landscape breakpoint.
- 899×820 — rail/navigation responsive boundary.
- 559×800 — phone layout with one visible camera.
- 390×844 — common narrow phone.
- 1700×950 or larger — large-screen token expansion.
- reduced-motion preference.
- coarse-pointer/touch behavior.
- light and dark themes.

## Performance acceptance contract

- No artificial browser FPS cap: visible displayed frames track produced preview frames up to 30 FPS.
- No unbounded queues anywhere in the dashboard media path.
- When a renderer cannot keep up, stale images are dropped rather than displayed late.
- One viewer never causes duplicate model inference; additional viewers never cause duplicate JPEG encode per camera.
- On the local/Tailscale path, target first useful camera image is under 500 ms after media start/reconnect.
- On a healthy 30 FPS local/Tailscale stream, target browser presentation is at least 28 displayed frames/s sustained per visible camera.
- Browser-side receive/decode/presentation work should remain a small fraction of one CPU core on a normal operator laptop; optimize only if measured.
- Live transport bandwidth is measured, not guessed. A more complex codec must materially improve whole-system cost or remote scalability before replacing JPEG.
- Mutations acknowledge locally immediately where safe, then either confirm or visibly revert/error.

## Initial performance contract to test

- Never intentionally accumulate stale live frames.
- Target displayed rate equals produced preview rate, up to 30 FPS.
- Keep paired cameras independent; one must not block the other.
- Page/tab changes do not tear down the persistent camera/player region unless mode actually changes.
- New viewers do not trigger another model pipeline.
- Prefer one encode per source frame/camera, shared across viewers.
- Mutations feel immediate locally, then show confirmed/error state honestly.
- Mobile layout keeps essential viewing/control tasks usable.

## Exit criteria

- [x] Capability matrix is complete.
- [x] Missing-capability placement is explicit.
- [x] Performance targets are measurable.
- [x] Visual parity method is explicit.

### Living notes

Current question:
Closed.

Current best answer:
Treat the HTML structure and interaction patterns as fixed. Add Unnamed profiles as a seventh tab in the same pattern. Keep recovery/service/display actions secondary. Make the persistent rail/player the only media owner.

Evidence:
The reference HTML has six tabs, a persistent camera/timeline rail, light/dark theme, and screen-specific fake state. Current production has a seventh Unnamed profiles capability.

Open uncertainty:
None blocking this section. The processed preview is the final live source unless Section 1 evidence proves a second raw path earns its cost.

Next action:
Measure browser presentation and compare the simplest live-rendering alternatives.

---

# 1. Live camera source-to-screen path

**Status: `DONE`**

## Goal

Select the live path with the best whole-system balance of freshness, latency, bandwidth, Jetson cost, browser cost, complexity, and reliability.

## Baseline candidate: current shared JPEG/HTTP stream

Advantages:

- simple;
- fast startup;
- encode once per camera;
- encoded bytes shared across viewers;
- explicit sequence/timing/source-age metadata;
- no signaling/media server;
- current path already approaches 30 delivered FPS in short checks.

Unknowns:

- browser decode/paint latency;
- per-frame Blob/object-URL allocation cost;
- phone browser behavior;
- stale-frame behavior if browser decode/render falls behind;
- viewer-count/network scaling.

## Alternative A: improve only browser JPEG presentation

Test before replacing the wire protocol:

- fewer byte copies;
- explicit latest-frame dropping;
- `createImageBitmap`;
- WebCodecs/`ImageDecoder` where support and complexity are acceptable;
- canvas/offscreen presentation.

## Alternative B: software H.264 live transport

Test because bandwidth may fall substantially.

Measure:

- complete encoder process/cgroup CPU;
- engine throughput/frame age;
- recorder work/drops;
- bitrate at comparable visible quality;
- first decodable image/keyframe;
- client decode/presentation latency;
- viewer sharing;
- implementation complexity.

Do not infer live-stream results from recording-codec tests; workloads differ.

## Alternative C: WebRTC

Treat WebRTC as a distribution/transport decision, not automatically an optimization.

Only choose it if required benefits justify signaling, ICE/STUN/TURN, auth integration, reconnect behavior, observability, and codec work.

## Required measurements

- [x] capture timestamp -> preview publish is retained in existing source-age/trace evidence;
- [x] preview publish -> encode complete is exposed by remote metrics;
- [x] encode -> client receive behavior is covered by the framed-stream transport and loopback viewer evidence;
- [x] client receive -> image load measured in Chromium;
- [x] browser presentation rate measured in Chromium;
- [x] first useful image measured on repeated dashboard reloads;
- [x] produced/delivered/displayed FPS measured;
- [x] stale-frame policy remains latest-only/bounded;
- [x] bitrate/JPEG size measured and recognized as scene-dependent;
- [x] remote-service CPU/memory covered by retained multi-viewer benchmark evidence;
- [x] engine throughput/frame age covered by retained whole-appliance viewer benchmarks;
- [x] recorder completion/drops covered by retained whole-appliance viewer benchmarks;
- [x] representative multi-viewer load covered by retained three-viewers-per-camera benchmark;
- [x] desktop Chromium measured directly.
- [ ] representative phone browser is deferred to Section 14 because it does not change the selected server transport.

## Decision

Keep the existing one-encode-per-camera framed HTTP/JPEG transport. Do not add
WebRTC, a media server, a second raw-camera path, or Jetson software H.264.

Change only the browser ownership boundary:

- the transport parser returns JPEG bytes plus timing metadata;
- `CameraPreview` owns object-URL creation/release and the `<img>` element;
- live frame URLs no longer travel through React state on every frame;
- React state remains for actual UI states such as first-frame/reconnecting/error.

This keeps transport parsing independent from DOM lifetime and removes unnecessary
per-frame React rendering while preserving the simple native browser JPEG decoder.

## Evidence

- Current real dashboard in headless Chrome 155 displayed about 149–150 image
  loads per camera in five seconds, approximately 29.8–30.0 FPS per camera.
- Repeated reloads reached the first complete paired camera images in about
  175–196 ms on the current laptop/Tailscale path.
- `src` mutation to image `load` was about 0.6–0.9 ms mean with ~0.8–1.1 ms
  p95 in the direct media-owner version on this laptop. This is not a universal
  mobile decode claim.
- In matched five-second Chromium A/B trials, the original per-frame React-state
  client used about 0.65 s of main-thread task time; the direct media-owner
  version used about 0.45–0.49 s while preserving 30 FPS. Script time fell from
  roughly 0.27–0.30 s to 0.14–0.17 s.
- Current remote metrics observed 30 FPS for both cameras with ~5.7 KiB and
  ~4.2 KiB current JPEG means in the present scene. Earlier measured scenes were
  substantially larger, so do not treat this as a fixed bandwidth promise.
- The retained October 13 multi-viewer benchmark used three viewers per camera,
  kept delivery at about 29.9 FPS, and showed no appliance-throughput gain from
  a more complex async delivery design.
- A temporary off-path x264 `ultrafast`/`zerolatency` probe at CRF 23 encoded
  about 29.5 FPS but consumed about 42% of one CPU core **per camera**. It greatly
  reduced bytes, but that isolated CPU cost is too large to move video encoding
  onto the Jetson without a stronger requirement. The probe did not establish
  equivalent visual quality and was removed after the decision.

## Rejected alternatives

- **Per-frame React image state:** same visual rate, more browser work.
- **Jetson software H.264:** large bandwidth reduction but large extra CPU cost;
  quality parity was not established.
- **WebRTC now:** adds signaling/NAT/media lifecycle complexity without a current
  local-dashboard requirement or a proven whole-system gain.
- **Second raw 30 FPS camera stream:** duplicates work and separates pixels from
  the processed/overlay evidence shown by the product.
- **Async server wakeup redesign:** already rejected by matched whole-appliance
  evidence because the service-local saving did not improve appliance capacity.

## Decision gate

Choose the **simplest** path that meets the targets. A more complex transport must produce a material whole-system gain.

## Exit criteria

- [x] Browser presentation behavior is measured on the operator laptop.
- [x] Multi-viewer cost is known from retained full-device evidence.
- [x] Bandwidth is measured and explicitly scene-dependent.
- [x] One live path is selected from evidence.
- [x] Rejected transport trials are removed.

---

# 2. Data/API contract and update model

**Status: `DONE`**

## Goal

Give each screen exactly the authoritative data/actions it needs without browser-side shadow truth or unnecessary server work.

## Work

- [x] Map every final UI field/control to its owner and endpoint/action.
- [x] Measure representative response size, server time, and refresh cadence.
- [x] Reuse recording revisions/caching where effective.
- [x] Split summary/detail only where measurements or clarity justify it.
- [x] Preserve stale/absent/zero distinctions.
- [x] Decide polling vs push from measured UX/load, not fashion.
- [x] Keep unnamed-profile history as a separate owner-derived requirement; do not synthesize it from tracks.
- [x] Do not reconstruct identity/attendance state from track fragments in the browser.
- [x] Evaluate compression/cache behavior independently from live media.

## Decision

Keep the current small REST surface and serial polling model. Do not add a
generic WebSocket/SSE event bus, client query framework, second datastore, or
dashboard-side state ledger.

The one measured outlier was Unnamed Profiles. Add the same revision/unchanged
handshake already used by Recordings:

- the server revision mirrors the candidate owner's SQLite DB + WAL file
  signature;
- a matching client revision returns a tiny `unchanged` response before the
  report is copied/decorated/serialized;
- any DB/WAL mutation automatically changes the revision and forces a full
  report;
- the page keeps its last complete report while unchanged polls arrive;
- connection/page remounts start with an empty cache and therefore request a
  full report.

Keep these existing update paths:

- `/status`: 1 Hz while the application is visible;
- `/room`: 5 s only while Room is active; latency is dominated by the device
  owner/cloud path, not response bytes;
- current attendance day: 5 s while Attendance is active;
- historical attendance: 30 s;
- attendance calendar: 30 s;
- recordings: existing 5/30 s cadence with owner revision reuse;
- unnamed profiles: 10 s while active, now revision-aware.

## Evidence

- Representative live reads were roughly: status 43 KB, Room <1 KB, attendance
  calendar <1 KB, current attendance ~25 KB, compact recordings tens of KB, and
  Unnamed Profiles ~497 KB.
- Recordings already returns a small `unchanged` payload when its revision
  matches; no new caching scheme is needed there.
- The candidate owner already memoizes analysis by DB + WAL signature. The
  dashboard revision reuses that same change boundary instead of inventing a
  second semantic revision.
- On the live Jetson after deploying the route change, a full profile report
  was 497,455 bytes and took 1.135 s immediately after service restart.
  Five matching-revision requests were 75 bytes and took 54-66 ms.
- Hidden pages already stop page-specific polling and serial polls do not
  overlap.

## Rejected complexity

- **Generic SSE/WebSocket state channel:** current cadences are bounded and task
  oriented; push would add connection/replay/reconnect semantics without a
  measured UX or appliance win.
- **Client query/state library:** current helpers already provide serial polling,
  pending-request coalescing, bounded page caches, retry, and connection-local
  ownership.
- **Jetson gzip middleware:** JSON compresses well, but the current private
  network does not need another CPU cost in the Jetson service. A future public
  gateway can compress ordinary JSON/static traffic off-device.
- **Split every endpoint into summary/detail:** only profile polling showed a
  material repeated-transfer problem. More projections would increase contracts
  and code without evidence.
- **Unknown-person history synthesized in the browser:** track fragments are not
  identities. If Section 11 needs history, add one owner-derived projection.

## Exit criteria

- [x] Every displayed fact has one owner or an explicit owner-derived follow-up.
- [x] Browser has no duplicate attendance/presence/identity ledger.
- [x] Refresh model is simple and bounded.
- [x] API shapes fit the known final UI tasks.

---

# 3. Recording storage + playback

**Status: `DONE`**

## Goal

Match the HTML timeline/player UX while preserving exact evidence/timing and low recorder cost.

## Work

- [x] Measure current seek latency, playback cadence, and Jetson service cost.
- [x] Preserve exact sample index, source timing, camera skew, coverage gaps, and overlay semantics.
- [x] Decide whether exact-frame requests serve both pause/review and continuous play.
- [x] Compare with the smallest viable browser-native continuous-play path.
- [x] Do not change recorder codec/storage merely to make frontend playback convenient.
- [x] Define one player state model: live / recorded / paused / seeking / playing / gap / reconnecting / unavailable.
- [x] Require Attendance -> evidence jumps to use the same player owner.

## Decision

Keep the existing source-indexed recording-frame API for both exact evidence and
review playback. Keep the current 8 frame-pair requests/second ceiling.

The shared application player will own presentation state, but it will continue
to request source-indexed JPEG frames from the recording owner. Playback time is
driven by a monotonic presentation clock; if decode/network cannot keep up, the
next request targets the current media time and skips obsolete display frames
instead of slowing evidence time.

Use one player state machine:

- **live** — current shared camera streams;
- **recorded paused** — exact saved A/B pair;
- **seeking** — UI moves immediately; one exact/nearest request resolves it;
- **recorded playing** — at most one pair request in flight, max 8 pairs/s;
- **gap** — no fabricated frame; advance to the next real coverage interval;
- **reconnecting/unavailable** — retain honest last-frame/unavailable state.

Attendance and Recordings will command this same application-level player rather
than mounting separate playback owners.

## Evidence

- A real 15 FPS event session was exercised through the production frame route.
  Sequential paired requests completed with zero misses at both 8 and 15 pair
  requests/s.
- On the Jetson itself, with live camera viewers already active, the remote
  service used about 24% of one CPU core during the measured baseline, about
  54% during 8 FPS paired review, and about 71% during 15 FPS paired review.
  The 15 FPS path is feasible but costs roughly another 17 percentage points of
  one core over the current review ceiling.
- At 8 FPS, paired request mean/p95 in the loopback run were about 30/36 ms.
  At 15 FPS they were about 26/29 ms because forward decoding stays hot; lower
  request latency does not make the extra request/encode work free.
- Current recorder storage is fragmented MP4 with MPEG-4 Part 2 video. It is
  not a good cross-browser `<video>` baseline, and changing the recorder codec
  would reopen already-qualified storage/quality/whole-appliance tradeoffs.
- The exact-frame owner already preserves source sample/index/time, individual
  camera timing/skew, gaps, and saved overlay semantics. A generic direct video
  route would still need a separate exact-evidence path.

## Rejected alternatives

- **Raise saved review to 15 FPS:** visually smoother, but materially higher
  remote-service CPU for an evidence-review task.
- **Direct `<video>` over current MP4 files:** current MPEG-4 Part 2 codec is
  not a dependable Chrome/Edge/Safari target and does not replace exact overlay
  or evidence semantics.
- **Change recorder storage to H.264 for the dashboard:** existing whole-device
  recorder evidence does not justify the storage/quality trade, and UI
  convenience is not enough reason to change the evidence owner.
- **Transcode recordings on demand on the Jetson:** duplicates expensive codec
  work and complicates seeking/recovery without a demonstrated need.

## Exit criteria

- [x] Playback architecture can implement the approved timeline UX.
- [x] Exact evidence remains the correctness path.
- [x] Continuous review cadence and appliance cost are measured and accepted.
- [x] Final architecture has one application player owner; Section 4 implements it.

---

# 4. Frontend architecture + HTML shell

**Status: `ACTIVE`**

## Goal

Implement the approved HTML with the least frontend machinery that stays clear and maintainable.

## Default stack to challenge

- React
- TypeScript
- Vite
- project-owned CSS/design tokens from the reference HTML
- native fetch + small helpers
- local hooks/state; shared context/controller only for genuinely shared state

Do not add a UI kit, CSS framework, state library, query library, router, animation framework, or schema layer without a demonstrated need.

## Work

- [ ] Port global design tokens and structure.
- [ ] Build persistent navigation + camera/player shell.
- [ ] Preserve theme/responsive behavior.
- [ ] Build components only where repetition/ownership is real.
- [ ] Keep data adapters separate where it makes UI code simpler.
- [ ] Compare rendered reference screenshots at agreed viewports.
- [ ] Delete equivalent old CSS/components as migration completes.

## Exit criteria

- [ ] One visual system.
- [ ] HTML parity accepted.
- [ ] Shared state ownership is obvious.
- [ ] Dependencies remain intentionally small.

---

# 5. Health

**Status: `TODO`**

- [ ] Map reference UI to truthful production health fields.
- [ ] Preserve unavailable/stale/unmeasured/zero/failure distinctions.
- [ ] Do not overclaim service health from process/cgroup presence.
- [ ] Keep normal state quiet and failures actionable.
- [ ] Verify refresh cost.

Exit: user can identify meaningful system failures quickly without misleading noise.

---

# 6. Cameras

**Status: `TODO`**

- [ ] Map reference controls to real actions.
- [ ] Preserve shared live-overlay semantics.
- [ ] Optimistic feedback must revert on failure.
- [ ] Keep diagnostics separate from normal overlays.
- [ ] Verify reconnect/control recovery.

Exit: controls have one backend owner and never show failed requested state as confirmed.

---

# 7. Room

**Status: `TODO`**

- [ ] Preserve independent AC/light failure semantics.
- [ ] Preserve one-way IR limitation; shown AC state is not physical confirmation.
- [ ] Preserve automation/presence semantics from `classroom/classroom.md`.
- [ ] Preserve door/access policy and roles.
- [ ] Simplify polling/reconciliation only with evidence.

Exit: manual control, automation, stale state, and partial failure are understandable.

---

# 8. Attendance

**Status: `TODO`**

- [ ] Preserve campus-day semantics.
- [ ] Preserve named-sighting meaning; outside recognition does not equal entry.
- [ ] Match reference calendar/status hierarchy.
- [ ] Use shared player for footage jumps.
- [ ] Keep unknown/review cases optional and precisely defined.
- [ ] Validate current-day vs historical refresh behavior.

Exit: user can answer who/when/status quickly and reach exact evidence easily.

---

# 9. Recordings

**Status: `TODO`**

- [ ] Preserve coverage gaps and unavailable-video explanations.
- [ ] Preserve Passage/review distinctions.
- [ ] Use revision/cache behavior effectively.
- [ ] Avoid building/shipping list data that the UI does not use.
- [ ] Keep identity correction inside the correct review task.

Exit: realistic history remains fast to browse and playback uses the shared player.

---

# 10. Enrollment

**Status: `TODO`**

- [ ] Preserve enabled/disabled identity state.
- [ ] Preserve roles.
- [ ] Preserve rename/delete.
- [ ] Preserve enrollment recovery if still needed.
- [ ] Place destructive/admin-only actions naturally in approved design.
- [ ] Verify mutation rollback/recovery.

Exit: identity changes are clear and do not depend on stale local truth.

---

# 11. Unnamed profiles

**Status: `TODO`**

## Goal

Integrate the production capability missing from the HTML without corrupting the approved design or overstating automatic grouping quality.

- [ ] Choose navigation placement using existing HTML patterns.
- [ ] Preserve grouped-evidence != verified-identity semantics.
- [ ] Preserve exact capture review/frozen source selection.
- [ ] Preserve Name/enroll, Same person, Separate, delete/correction contracts.
- [ ] Define any activity/history display through an owner-derived projection.
- [ ] Keep vectors/similarity internals server-side unless a real UI task needs them.
- [ ] Coordinate with root `plan.md`; that file owns passive-enrollment research.

Exit: Unnamed profiles feels native to the approved design and remains semantically honest.

---

# 12. Public web + security + multi-site

**Status: `TODO`**

## Goal

Enable future public web access without exposing the Jetson's private control service as-is.

## Product questions

- Who may view live cameras?
- Who may view attendance/identity data?
- Who may control devices?
- One Jetson or many sites?
- Expected concurrent viewers?
- Direct authorized media connection or relay?

## Work

- [ ] Define roles/permissions.
- [ ] Separate user-session identity from device/service authentication.
- [ ] Select public routing topology.
- [ ] Keep Jetson private/outbound-only where practical.
- [ ] Protect live media, recordings, candidate faces, attendance, and all mutations.
- [ ] Define rate/resource limits and audit behavior.
- [ ] Decide when off-device relay/transcoding becomes necessary.
- [ ] Add final TLS/session/security-header policy.

Exit: public trust boundary is explicit and enforced server-side.

---

# 13. Desktop/mobile/install/updates

**Status: `TODO`**

## Default

One responsive web app first. PWA optional. Tauri optional.

- [ ] Validate desktop + representative phone layouts/input.
- [ ] Decide whether installable PWA materially helps.
- [ ] Decide whether Tauri provides a concrete native benefit beyond branding/window chrome.
- [ ] If retained, keep Tauri thin with no duplicate business/network logic.
- [ ] Define web release/cache/update behavior.
- [ ] If native distribution remains, define signed update + rollback.

Exit: one UI codebase serves all targets and native code exists only for a real native requirement.

---

# 14. Whole-system qualification

**Status: `TODO`**

## Required scenarios

- [ ] no viewer;
- [ ] one viewer;
- [ ] paired live cameras;
- [ ] multiple viewers;
- [ ] live preview + recording review;
- [ ] Attendance browsing/evidence jump;
- [ ] profile browsing/images;
- [ ] control mutations;
- [ ] busy inference;
- [ ] overload inference;
- [ ] recorder event workload;
- [ ] desktop browser;
- [ ] representative phone browser;
- [ ] network disconnect/reconnect;
- [ ] dashboard-service restart without engine restart;
- [ ] engine restart/recovery while dashboard remains open.

## Measure

- [ ] capture FPS;
- [ ] processed FPS;
- [ ] preview published FPS;
- [ ] network-delivered FPS;
- [ ] browser-displayed FPS;
- [ ] end-to-end latency p50/p95;
- [ ] first useful image;
- [ ] bitrate;
- [ ] dashboard service CPU/memory;
- [ ] engine frame age/throughput;
- [ ] recording completion/drops;
- [ ] API latency/bytes;
- [ ] browser CPU/memory where practical;
- [ ] reconnect time;
- [ ] visible failures.

Exit: claims match evidence and dashboard load causes no unacceptable pipeline regression.

---

# 15. Cleanup + delete this plan

**Status: `TODO`**

- [ ] Remove old dashboard implementation no longer used.
- [ ] Remove rejected experiments, compatibility paths, flags, and dead dependencies.
- [ ] Keep only durable measurements that justify selected decisions.
- [ ] Update `ui/dashboard/dashboard.md` with final architecture/contracts.
- [ ] Update other owners only where their contracts changed.
- [ ] Update `README.md` only if entry behavior changed.
- [ ] Run focused tests.
- [ ] Run broad repository verification.
- [ ] Restore intended Jetson services.
- [ ] Confirm worktree contains only intended changes.
- [ ] Delete `DASHBOARD_PLAN.md`.

Exit: this file no longer exists.

---

# Decision register

Keep this table current. It is not a history log.

| Area | Current best answer | Confidence | What could overturn it |
| --- | --- | --- | --- |
| UI/UX | Reference HTML is authoritative | High | User explicitly approves change |
| Frontend | React + TypeScript + Vite default | Medium-high | Another implemented option clearly lowers total complexity without losing capability |
| Styling | Project-owned HTML/CSS; no UI framework | High | Concrete need earns dependency |
| Jetson API | Python + Starlette/Uvicorn default | Medium-high | Replacement proves meaningful whole-system and maintenance win |
| Live transport | Current shared JPEG path is baseline | Medium | Browser-paint/H.264 experiment proves better whole-system path |
| Recording storage | Keep existing recording owner/codec by default | High | New whole-appliance evidence wins while preserving evidence quality |
| Evidence review | Keep exact indexed-frame path | High | Replacement preserves timing/overlay semantics and materially improves UX/cost |
| State/query libraries | Do not add by default | High | Repeated real complexity demonstrates need |
| Desktop | Web first; Tauri optional | Medium | Required native feature justifies wrapper |
| Public access | Separate authenticated public boundary | High | Trust boundary stays; implementation topology may change |

# Open product decisions

- [ ] Exact placement/name of Unnamed profiles in the approved navigation.
- [ ] Whether future public web is operator-only, read-only audience, or both.
- [ ] Expected concurrent public viewers and number of Jetson sites.
- [ ] Whether standalone Windows installer remains required after web/PWA validation.
- [ ] Whether “30 FPS live” means processed annotated preview output or independent raw camera video when inference runs below 30 FPS.
