# Dashboard

The dashboard is the responsive React/Vite UI for both operator and shared access. [Pipeline](../../pipeline/pipeline.md) owns live models, attendance meaning and recording evidence. [Jetson](../../jetson/jetson.md) owns service operation.

Service CPU needs two readable counters from the same sampling period. A missing
counter clears its history; recovery starts with unknown CPU rather than a spike
from an older interval. Unknown is not zero utilization.
The remote owner samples host resources at most once per second on demand.
Viewers share that read-only snapshot and its source timestamp, so another viewer
does not repeat kernel reads or change the CPU sampling window. No extra worker
or timer is needed.

## What runs

Naming a captured profile can also confirm an existing enabled, source-backed
person. The exact included source snapshot supplies review evidence; existing
enrollment vectors stay unchanged. The success message distinguishes confirming
sightings from creating an enrollment. Pipeline owns publication and receipts.

One React/Vite app runs in a browser engine. The existing Jetson remote service uses Starlette for routes and static files, and Uvicorn for HTTP. The Jetson runs no Node server or desktop wrapper.

The installed `smartcampus` command opens that same URL in a thin Tauri window on the operator laptop. The shell owns only the native window and same-origin navigation boundary; dashboard state, camera streaming, APIs and assets remain owned by the Jetson-served web app.

The engine owns cameras and models. The dashboard reads IPC and owner APIs. Its attendance route calls `pipeline.attendance.store.read_attendance_day`; the attendance owner resolves journal and recovered recording evidence. Exact retained footage is located only when a viewer opens that moment, then the recording frame is fetched directly without waiting for the day catalog. The browser does not merge another ledger. Saved recording overlays use exact-frame observations and timing, not slower live status.
An attendance link with no valid source-relative recording offset uses this
same exact-time lookup; a missing offset must not be treated as second zero.

Saved-footage frame requests have a ten-second timeout. A stalled decode or
connection releases playback's one pending request so its existing retry logic
can recover instead of leaving the viewer waiting indefinitely. When neither
requested camera has a saved frame, the viewer reports unavailable footage
instead of advancing a blank frame as successful playback.

The day catalog is paginated navigation data. Playback and ten-second skips
resolve an unloaded timestamp through the recording owner's exact coverage
lookup before fetching its catalog entry. An absent page entry is not a footage
gap. A real gap stops playback with a visible explanation and retains the last
image; it must not silently jump to a later recording.
Loaded older pages keep the first-page revision for unchanged refreshes. When
retention or another catalog change advances that revision, old page entries
are discarded instead of presenting footage that no longer exists. A delayed
older-page response cannot replace a newly selected day's catalog.
The recording calendar provides total retained day coverage; the paged catalog
only counts sessions and passage events loaded so far. The review summary and
play control must distinguish visible pages from whole-day totals.
Selecting a recording-calendar day while Live is active enters saved-footage
review and lets the loaded day catalog select a retained frame. It does not
invent a near-midnight footage timestamp or reset the selected day to today.
Saved playback stops at the selected campus-day boundary. A recording that
spans midnight is clipped only in the review timeline: the footage and its
source-relative timestamps remain unchanged for both days.
Passage events from an overlapping recording appear only on the campus day
where their source timestamp occurred; midnight belongs to the new day.

The private header's issue count opens an explanation at the current page,
including expected low-light pauses, with a link to Health. Profiles owns
reviewed source cards and naming; the shared dashboard has no profile controls.

Attendance and recording dates and event/footage clocks use campus `Asia/Phnom_Penh` time, not the browser's local timezone. A remote viewer therefore sees the same day boundary and evidence time as the Jetson.
Attendance's month cells are daily student-activity evidence, not scheduled
classes. The dashboard shows the selected campus weekday explicitly and rejects
an attendance response whose returned day differs from the requested day. A
formal Friday/Monday class distinction needs a real timetable owner; it must not
be inferred from sightings.
Moving to an earlier attendance month selects its latest day with student
evidence from that month's compact index, or its latest saved-activity day if
no enrolled students appear. Empty calendar entries do not count as activity.
A day explicitly selected during the calendar load takes priority.

## Streaming

The media service encodes one demand-driven H.264/fMP4 preview per requested camera.
Operator and shared listeners deliver the same fragments to their viewers;
additional viewers add transport work, not encoders or live models.
Demand leases are **per camera** (A/B) and per listener, not per viewer.
One-camera mobile views run only their selected H.264 encoder. A short
2.5-second lease grace period prevents churn while switching views; when
no camera remains requested, both encoders stop. A Jetson check served
Camera A alone at 30 FPS with B at 0 FPS and about 24% of one CPU core
in the media service, versus about 40% with both cameras active. A
390x844 Chrome check switched A to B, decoded the selected camera and
confirmed the unselected output stopped without interrupting recording.
`pipeline/runtime/config.json:preview` owns the selected rate, bitrate and size.
These settings do not change physical camera capture FPS. The access section
below describes media ownership and the two authority listeners.

Live video uses a shared 640x360, 30 FPS, 1,800 kbps H.264 baseline stream.
The browser player accepts the same fMP4 fragments through standard MediaSource
or, when that is absent, Safari's ManagedMediaSource. The latter disables
remote playback so WebKit can open its source without adding an HLS/AirPlay
transport. This fallback has a mocked API/lifecycle regression check, but
still needs playback verification on a physical iPhone. The Windows Playwright
WebKit build exposes neither API and cannot qualify live Safari video.
The 640px detector-prepared image can feed live preview without another
native-camera conversion. A matched [whole-device resolution comparison](../../jetson/receipts/dashboard-resolution-comparison-20261030.json)
found that 960x540 preserved more daylight detail but consumed substantially
more media CPU and reduced loaded frame coverage. Returning to 640x360 removes
the extra camera lease/conversion path; H.264 level 3.0 and its advertised codec
match. Saved playback instead retains clean 960x540 images, at 2 FPS in
background or up to 15 FPS during events, with quality-based encoding. A
noisy night sensor source does not gain missing detail from bitrate alone.

The bitrate setting is an encoder target/ceiling, not a total upload budget:
two live cameras cost about 3.6 Mbps of video **per viewer**, plus overhead.
The media encoder receives the finished shared BGR preview, including its
overlays, but converts once to planar YUV420 before its existing FFmpeg x264
process. Compared with piping BGR24 into FFmpeg for conversion, this halves
raw pipe bytes and reduced media-process CPU from 72.8% to 68.0% of one core
in short, quiet four-viewer Jetson A/B checks at the earlier 960x540 setting.
The recorder uses separately timed, unannotated
frames; sharing the final overlaid preview with recordings would change their
content and is not an appropriate optimization.
Neither private-Tailscale test qualifies public Funnel bandwidth.
Demand leases report which listener needs each camera, not viewer counts
or client throughput; Funnel has separate, nonconfigurable bandwidth limits.
Dividing an unknown uplink capacity by inferred viewer count and restarting
the one encoder on every join/leave penalizes all viewers. Keep 30 FPS until
a sustained measured constraint justifies 15 FPS. Multiple renditions or
external relay/CDN fanout require evidence of a real scalability bottleneck.
A byte-metered **local** proxy test, not a public-Funnel measurement, sent
3.65 Mbps for both camera streams together under an 8 Mbps link cap; Chrome
decoded each at 30 FPS. With an actual 2 Mbps aggregate cap, measured
delivery was 1.99 Mbps and Chrome decoded about 18.7 FPS (A) and 14.7 FPS
(B), with dropped frames. Restoring 8 Mbps let the players drain their
backlog and return to live playback without stream errors. Chrome's
network-emulation toggle did *not* constrain already-open Fetch streams;
do not use that method as low-bandwidth evidence. A one-camera mobile view
needs only one encoded stream. Global quality changes would penalize all
viewers, while a lower-bitrate second rendition would add Jetson encoding
work; neither tradeoff is justified without real public-viewer evidence.

Browsers read framed video packets with Fetch/ReadableStream and append them to
a MediaSource. Each half-second fragment starts with a keyframe; the player
keeps only the newest pending fragment and bounds buffered playback. The player
owns its blob URL and releases it on disconnect. Both listeners must permit
blob media in their Content Security Policy. Status uses serial 1 Hz requests;
hidden pages stop page-specific polling. LCD viewing uses the separate shared
JPEG lane described below.

Earlier JPEG-stream measurements and the rejected software-H.264 probe describe
prior implementations, not the selected shared media service or its loaded
capacity. Preserve those receipts as history; do not use their results to claim
current throughput or remove the existing media owner.

Live cameras display their latest frames independently; browser arrival does not
make them a synchronized pair. The stream preserves device timestamps as integer
strings. Source age is measured on the Jetson when sending, so it excludes later
network and browser delay. Do not subtract a Jetson monotonic timestamp from a
laptop or browser clock, or call stream duration frame latency.

The outside preview labels firmware low-light exposure when the camera reports
it, including on shared access through one projected Boolean. On October 30
the B0497 reported gain 16000 and shutter 180 with firmware low-light active,
while the retained native preview already contained heavy colored noise. This
is a camera-light limit, not proof that the H.264 encoder alone is faulty.
The notice exposes no camera controls or detailed exposure settings to shared
viewers; it must not change acquisition or recognition policy.

A stream reconnects after five seconds without a complete frame. A stalled GET expires after ten seconds. Camera video clears its ready state when the MediaSource is released on failure, so a blank decoder does not claim to show the last image. LCD JPEG keeps the last decoded image with a reconnecting indicator. Compare delivered gaps with engine frame counters before blaming inference.

Physical-screen viewing reads the complete X11 `:0` display only while
requested. That is the same desktop/output surface presented to the physical DP
panel, not a SmartCampus terminal re-render: OS dialogs, updater windows, crash
messages, another application covering the terminal, and any other X11-visible
content are part of the captured pixels. One worker captures and encodes each
image for all viewers. Closing the page ends demand after a short lease. It does
not run inference or rebuild the terminal. [Device evidence](../../jetson/receipts/lcd-stream-20261005.json)
records readability and simultaneous camera/screen delivery. A controlled
[full-display popup probe](../../jetson/receipts/lcd-full-display-stream-20261020.json)
also placed an ordinary X11 window over the terminal and confirmed that the
window appeared in the remote stream.

The physical terminal and the remote display preview have different jobs and
cadences. The terminal continues to redraw at its configured 30 FPS while the
remote whole-screen X11 capture is intentionally sampled at 4 FPS to bound
screenshot/JPEG cost. The browser preview double-buffers those JPEGs: the
currently displayed frame stays visible until the replacement image has
decoded, then the old blob URL is released. Remote 4 FPS therefore looks less
fluid than the physical LCD without exposing a blank decode interval between
frames.

Transport metrics expose the last successful LCD capture's native `source_size`,
before thumbnail scaling. Fullscreen uses the actual screen geometry; launch
width/height are requests and must not stand in for the measured render size.

Keep raster camera scaling in QPixmap. Scaling QImage first reduced isolated
preparation CPU, but the full appliance's terminal CPU rose from about 17% to
40% of one core. The small probe used requested geometry rather than the actual
1080x1920 fullscreen surface. See the [rejected raster trial](../../jetson/receipts/remaining-cpu-rejected-20261018.json).

Keep Pillow capture. The [MSS/XShm trial](../../jetson/receipts/lcd-xshm-rejected-20261018.json)
matched tested pixels/JPEG bytes and saved about 7.34 ms of combined client/Xorg
CPU per streamed frame, about 2.93% of one core at 4 FPS. This demand-only saving
does not yet earn a dependency plus geometry/reconnect handling; it has no
full-appliance throughput qualification.

The LCD panel controls physical screen power through `/api/v1/display` (GET,
POST `{ "mode": "daytime"|"auto"|"on"|"off" }`). Auto wakes for any admitted outside-camera person box
and sleeps five source seconds after the last detection. Brief detections are
latched by the engine; no face, gaze, identity or tracker confirmation is needed.
The terminal reads those timestamps with its existing status poll. Missing or
stale outside inference keeps the display awake, including a five-second grace
after startup/recovery. Inside detections do not extend the timer.

Daytime keeps the screen on daily from 07:00 through 18:59 campus time
(`Asia/Phnom_Penh`, UTC+7), then follows that same Auto policy. The terminal
checks the clock in its existing status poll; no external scheduler is needed.
Recording dates and this window share the lightweight campus-clock owner.
The API's `schedule` field supplies the dashboard's displayed hours and zone.

The panel shows X11's reported state, not measured backlight power. The saved
mode lives in `~/.config/smartcampus/display.json`; legacy saved booleans retain
their manual meaning, and new installations default to Auto. Manual Screen on/off
persists until Auto or Daytime is selected again. Automatic transitions do not write files.
X11's separate idle timers remain disabled. Remote screen viewing does not wake
the panel; cameras, inference and recording continue at their selected settings.

While X11 reports the screen asleep, terminal redraws match the shared 4 FPS
LCD-stream cadence. Visible or unknown power state keeps the configured terminal
rate. One power read per second restores the normal rate after wake; the LCD
controls poll only while their panel is visible. The [sleep-refresh check](../../jetson/receipts/display-sleep-refresh-20261016.json)
keeps live CPU, wake and remote-view evidence; it is not a loaded-capacity test.

The [activity qualification](../../jetson/receipts/lcd-activity-harness-20261018.json)
keeps the full LCD-viewer workload and five-second sleep/wake evidence. A separate
ten-second quiet probe measured terminal CPU at 17.07% of one core awake and 3.12%
asleep; Xorg fell from 9.89% to 1.20%. These are idle costs, not loaded FPS gains.
Selecting Auto again leaves an already sleeping screen asleep.

The terminal uses the raster renderer for stability. On October 16, an operator
reported visible corruption also captured in the LCD stream: both OpenGL camera
panes were affected while raster attendance text stayed clear. Restarting with
raster restored a clear image; the exact GL/driver cause and long-term recovery
remain unproved. `--renderer gl` / `SMARTCAMPUS_TERMINAL_RENDERER=gl` remain explicit
diagnostic overrides, with startup fallback for an invalid GL surface. The earlier
[OpenGL qualification](../../jetson/receipts/terminal-opengl-accepted-20261014.json)
measured lower CPU and exact initial framebuffer pixels, but did not establish
long-term display stability. Camera inputs, recording and model work are unchanged.

## Live overlays

Live switches change the shared Jetson preview. Show immediate switch feedback and undo it if the request fails. Recording-viewer overlays are independent display choices.

Diagnostics shows the source frame, admitted detector count, active/lost numeric IDs and two recent ID transitions for twelve seconds. Cyan corners mark detector candidates; one solid white box marks a physical track. Pose draws landmarks only. Track badges show `ID n | Name`, or identity state when names are hidden.

An admitted count of zero means no candidate survived confidence and overlap filtering. It does not prove that the model emitted no rows. A positive count requires inspecting which bodies the rows describe. Transition messages describe published previews; a short change between previews can be missed.

The badge separates detector confidence, the latest face similarity/margin/source frame, PAD result/source frame and queue stage. Crop rejection describes the current attempt, even when an earlier crop is queued. A poor later attempt does not erase a confirmed name on the same track. Its score is not confidence in the retained name.

Missing old association details mean the tracker did not expose them. Do not turn missing evidence into confidence. Diagnostics reruns no models and creates no separate frame log.

State stays bounded: one queued preview per camera, two transition messages per camera and the latest active/lost IDs. Drawing caches expire retired IDs after 15 source frames. Turning Diagnostics off clears history; closing the renderer releases images and caches. Diagnostics is off after engine restart and can be enabled through `preview.overlay.set` or the UI switch.

## Changes and checks

Health shows camera work separately from face-ID batches serviced between camera
dispatches. Full cycle includes both and fresh-frame waits. Face-ID batch time
is model-call wall time, including CPU preparation and transfers; it is not a
CUDA kernel timer. Each card averages its own calls over two seconds. Do not
add these averages as if they came from one camera cycle. Percentiles remain
in the card details.

Pose counts only real model calls. Idle camera updates do not lower its mean or
percentiles. The card shows call count over two seconds, mean images per call,
and Idle when no call occurred. A brief person detection or an enrollment image
can trigger Pose even when the displayed preview looks empty. Timing variation
alone does not prove a pose or detection error. Overlay switches change drawing,
not model execution.

Camera resize/pad is CPU image work per frame, before dispatch. YOLO tensor
setup/upload is a separate batch step; queued GPU conversions can finish in
the model-execution interval. Pose reuses that tensor where possible. Keep these
boundaries visible instead of calling both steps input prep. Recording target is
the configured rate; preview output is encoded on-device rate, not client delivery.

Camera-card hover details also show all-thread and calling-thread CPU per
delivered frame from the independent capture child. Camera read is wall time,
including the wait for the next sensor frame, not CPU utilization. GStreamer
decoder/converter work can run on other native threads; parent resize/pad runs
in a different process. Do not add these per-call and per-frame averages to
manufacture a processing cycle.

Use normal package tools for frontend work. Check shared transport changes with the client/server behavior tests. Measure streaming under the complete Jetson workload before selecting rate, size, quality or codec changes.

## Data available to clients

The existing owners supply the data below. Internal availability does not imply
that every field has a dashboard endpoint or exists in every older recording.
Do not add another attendance ledger, video archive or per-viewer model owner.

| Data | Owner and current read | Meaning and limits |
| --- | --- | --- |
| Live camera pixels | Shared H.264/fMP4 packets at `/api/v1/stream/{slot}` | Source identity/freshness; independent camera arrival is not synchronization. |
| Camera/model state | `/api/v1/status` | Capture and processed rates, tracks, recognition decisions/quality/PAD, exposure, model and queue health; latest state, not complete history. |
| Current presence | `status.presence` from usable inside tracks | Availability, named/anonymous counts; not an entry-minus-exit ledger. Unavailable is not empty. |
| Named attendance | Journal plus recording recovery through `/api/v1/attendance?date=...`; exact moment lookup through `/api/v1/recordings/locate?at=...` | Sighting times/camera/source/certainty. Footage is resolved only on demand and only when that timestamp remains covered. Outside sightings do not establish entry. |
| Month calendar | `/api/v1/attendance/calendar?month=...` | Distinct inside-evidence labels per day; no formal schedule or historical roster. |
| Unnamed attendance activity | `/api/v1/attendance/unnamed?date=...` | Recording-owner periods where at least one unnamed track was present, with exact saved-footage links. Same-camera intervals are coalesced with a 30-second inactivity boundary before this API is returned, absorbing file rotation and short detector/tracker holes. These are activity periods, not people; cameras are never joined and legacy recordings without interval timing are reported incomplete rather than guessed. |
| Saved footage coverage | `/api/v1/recordings?date=...&include_days=false`; optional `view=review` | Sessions, source coverage, gaps, video availability, acquisition reasons and predictions. Compact view reduces payload after full catalog construction. |
| Recording calendar | `/api/v1/recordings/calendar` | Revisioned per-day unioned saved coverage seconds from the manifest index. Overlapping retention classes are not double-counted; the selected-day evidence request is independent so a cold calendar scan does not block review. |
| Saved moment | `/api/v1/recordings/{session}/frame/{slot}?at=...` | Jetson MP4 decode/overlay/JPEG; source-indexed timing and skew headers. Current output is at most 640 pixels wide, JPEG 70. |
| Saved frame evidence | Recording owner's `samples.jsonl` and `timing.jsonl` | Detector rows, tracker membership/association, pose, identity/candidate/quality/PAD facts and availability for saved frames; no generic raw-observation endpoint. |
| Passage and review | Runtime/recording predictions; canonical Passage review state | Predicted crossings, operator identity corrections and visually reviewed truth remain separate. `needs_review` is unconfirmed recorded crossings, not unknown people. |
| Enrollment | Local registry, hosted sessions/source media; current status identity list | Labels, enabled state, roles, template/sample provenance and source integrity. Desktop list exposes embedding count, not bucket progress or per-person update time. |
| Profiles | `/api/v1/face-gallery/review`, exact capture images and explicit corrections behind the existing dashboard access boundary | Known and unknown visitors share one anonymous collection. Cards show coarse views, native pixel size, selection scores, defects and source encounters; vectors and identity similarity scores stay server-side. Review freezes the selected sources. Naming and Same person/Separate corrections use the [pipeline's review contract](../../pipeline/pipeline.md#candidate-review-and-promotion); `RemoteClient` uses that same contract. |
| Room | `/api/v1/room`, controller/automation/door owners | Relay readback, AC virtual state, policies/countdowns/action/error. IR has no physical readback; logical door state is not measured lock position. |
| Health history and diagnostics | Bounded telemetry, service logs and explicit benchmark/trace runs | Sampled resources/exposure/camera health; telemetry excludes identities/pixels. Deep traces are explicit engineering evidence. |

Source recording geometry and encoded video geometry differ. Preserve source
frame indexes, run/dispatch IDs, timestamps, timing quality and availability.
Most original 30 FPS/native-resolution frames are not retained. Retention can
remove footage without removing the independent attendance journal. Protected
review/source data is not disposable UI cache.

The current student list comes from enrollment roles/state, not a dated class
roster. Track IDs are not unique people across cameras/restarts. A late sighting
does not establish arrival; no observation does not prove absence. Missing raw
face crops, embeddings, sensor exposures or physical device readback cannot be
reconstructed by rearranging existing metadata.

Profiles show usable capture sets by default. **Show excluded profiles**
keeps earlier poor evidence available for inspection. Naming sends only eligible
source images and requires two distinct sources; the pipeline owner enforces the
same rule on the server. Selection rank orders samples after quality checks.
The three observed-view cards summarize a group's sources; promotion can select
up to five images. Cards are provisional groups, not a count of distinct people.
The product goal and unresolved grouping failures are tracked in [plan.md](../../plan.md).

## Query costs

Current-day attendance and recording queries share the recording owner's manifest
cache. A live current-day revision does not invalidate unchanged manifests.
One-minute fingerprint rechecks bound external backfill staleness; operator
corrections invalidate caches immediately. The [Jetson measurement](../../jetson/receipts/dashboard-manifest-reuse-accepted-20261014.json)
over about 2,859 manifests reduced warm catalog refresh from 1.27 to 0.48 seconds
and attendance fallback from 0.95 to 0.36 seconds, with unchanged payloads.
The earlier [slow-query trace](../../jetson/receipts/whole-jetson-agent-harness-20261013.json)
identified repeated manifest work; it does not establish the separate preview
reconnect cause or the current query baseline. Diagnose query scope and repeated
work before adding longer timeouts or retries.

Attendance and unnamed profiles use the same serial query hook. Polls do not
overlap; mutation refreshes start a fresh read and ignore older responses. Each
connection owns its cache, and a profile's selected review snapshot remains fixed
while new captures arrive. Attendance Unnamed history is owner-derived from
recording summary intervals; do not scan all samples on each poll or treat track
fragments as distinct people. A longer client timeout does not remove query work.

Unnamed-profile polling also carries the last candidate DB/WAL revision. A
matching revision returns only `available`, `revision` and `unchanged`
before the server copies or serializes the full review report. On the October 19
live Jetson, the full report was about 497 KB; five unchanged responses were 75
bytes and returned in about 54-66 ms. Keep this narrow owner-revision path rather
than adding a dashboard-wide push/cache system.

## State boundaries to preserve

- No metric observations means count zero and null duration; a measured zero has a positive sample count. Missing/stale is different. Some bookkeeping metrics sample zero per cycle; those counts are not model calls.
- The Health service count covers seven core units, including the media owner and shared listener. Its details expose cgroup CPU (percent of one core) and memory from the same shared sample. It reports nonempty task groups, not full systemd/runtime health; unreadable counters are unknown rather than passing. CPU is unknown until consecutive readable counters establish a sampling interval; never substitute zero.
- A controller query exception currently clears both AC/lights sections and sets `lights_online=false`; that does not prove both independent paths are offline. Automation/door snapshots remain separate.
- `room.updated_at` is query completion time, not device transition time or physical AC confirmation. Failed queries may omit it.
- Saved playback currently offers 1x/2x/4x with at most eight frame-pair requests per second and one pair in flight. It skips obsolete display moments to preserve playback speed; that is not exhaustive frame review.
- Keep that eight-pair review ceiling. An October 19 loopback probe on a real
  15 FPS event recording completed both 8 and 15 pair requests/s without misses,
  but the remote service rose from about 24% of one core with live viewers to
  about 54% at 8 FPS and about 71% at 15 FPS. The smoother 15 FPS review does
  not earn the additional Jetson cost. Background recordings are normally 2 FPS,
  so this ceiling only constrains denser event review.
- Indexed A/B playback shares sample/index/time while retaining individual camera times/skew. October 5 skew was p50 8.82 ms, p95 22.86 ms, max 57.548 ms across 42,691 pairs; no universal bound is established.
- One active-session check read a pair 0.56 seconds old successfully. Catalog discovery can lag playable source data. This is not a guaranteed live edge.
- The reported preview reconnect cause remains unproved. Slow queries exceed their own deadline; they do not alone establish why a separate preview stream stalled.

## Final dashboard architecture

The approved HTML reference owns the visual language. Production keeps React +
TypeScript + Vite because the real dashboard has shared asynchronous state,
mutations and persistent media ownership; no UI kit, router, query/state
library, CSS framework or animation framework is needed.

The application shell owns navigation, live cameras, one persistent rail player,
shared recording overlays, theme, connection, display and service controls.
Attendance and Recordings command that same player and recorded-media owner.
Live is the player's right edge, not a second player or UI mode: dragging left
selects a campus-day timestamp and hands it to the indexed recording reviewer;
dragging a current-day review back to the right edge returns to the fresh
processed preview. Coverage, Passage markers and recording gaps stay on that one
timeline and come from the recording catalog rather than being inferred from
live availability. The horizontal rail band means only retained footage
availability; background/event capture-rate transitions and physical file
rotations are deliberately not rendered as separate bands. The compact rail timeline keeps its time scale above the
track, playback controls on the left, then one previous/date/next control
immediately to the left of the single Live control. Gaps stay visible as missing coverage rather than a
banner that changes rail height; nearest-frame scrubbing semantics are
unchanged. Retained coverage uses the stronger green band so it remains legible
without adding another legend or status surface.

Unnamed Attendance uses recording-library activity periods rather than physical
file/session rows. Same-camera intervals stay in one period until there has
been 30 seconds without unnamed evidence; this is continuity of anonymous
activity evidence, not an inferred persistent person identity.

The production DOM drives the approved reference's motion hooks directly:
startup camera wipe, staggered screen/calendar entry, live Health number/ring
updates, timeline band/tick/tooltip motion, Attendance selection/connectors,
deferred Apply/Save swaps, skeleton loading and animated pickers. Prototype-only
mock chrome, fake camera drawings and fake enrollment-session progress stay out
of production. Saved review boxes use the same one-pixel stroke as live preview
boxes so changing the media source does not change the visual weight.

Host GPU utilization is an instantaneous one-second sysfs sample and can swing
sharply with scheduler timing even while camera throughput is steady. The large
Health GPU gauge therefore shows a five-sample recent mean; its small detail
keeps the current raw sample and clock. Health numbers render directly from
React state; only the ring/bar geometry transitions in CSS. There is no separate
numeric tween state that can overshoot, restart from zero, or chase an obsolete
one-second sample.

Attendance Unnamed mode means periods of unnamed saved activity, not unknown
people. Recording summary version 9 stores low-level per-camera intervals while
the recorder is already walking saved tracks. The recording library resolves
those intervals into logical same-camera activity periods with a 30-second
inactivity boundary. The dashboard does not stitch track IDs, join cameras, or
infer anonymous identity. Older recordings that predate
the timing summary remain explicitly incomplete instead of being reconstructed
from track fragments. The recording month calendar uses unioned saved coverage
seconds from the existing manifest pass, so overlapping retention classes are
not double-counted.

## Access, browser security and distribution

### Two Vercel projects

Use two Vercel projects linked to the **same Git repository**. The enrollment
website and the live dashboard use different hosting models:

| Project | Root Directory in Vercel | Deployment |
| --- | --- | --- |
| Enrollment | `ui/enrollment` | `ui/enrollment/vercel.json` builds the React + Convex frontend. |
| Public dashboard | `ui/dashboard` | `ui/dashboard/vercel.json` redirects to the existing Jetson HTTPS shared viewer. |

For **Enrollment**, import the repository with Root Directory `ui/enrollment`.
Its `vercel.json` owns its pinned build and output (`dist`). Under
Vercel Project Settings → Build and Deployment → Root Directory, leave
**Include source files outside of the Root Directory in the Build Step**
enabled so pnpm can import the shared `backend/` workspace. Do not duplicate
backend code in the UI app. Set `VITE_CONVEX_URL` to the authorized
public Convex deployment URL in this Vercel project's environment settings.
Never put an API secret or deployment-admin key in a `VITE_` variable.
Keep the existing Convex deployment workflow: building Vercel frontend files
does not deploy Convex backend functions.

For **Public dashboard**, import the same repository as a second project.
Choose Root Directory `ui/dashboard`, framework Vite, and keep the build
and output from its `vercel.json` (output `dist`). Both projects pin
Node 24 and execute pnpm 12.9.1 through npm for the install/build steps,
instead of relying on Vercel's older automatic pnpm selection. Leave the
Install Command and Build Command console overrides disabled. Keep
**Include source files outside of the Root Directory in the Build Step**
enabled for both projects, so they can use the shared workspace lockfile.
The dashboard project needs no Convex or camera credentials. Assign domains such as
`enroll.example.com` and `dashboard.example.com`, in Vercel settings; these
are placeholders, not actual DNS records.

The dashboard project sends **temporary 307 redirects** for `/` and nested
paths to `https://jetsonorinnanosuper.tail8497ad.ts.net/`. The visible URL
changes to the Jetson's public HTTPS host. Live H.264 Fetch streams, saved
recording seeks and Secure SameSite viewer cookies stay on **one origin**.
Vercel does not proxy long-running camera streams or store recordings. Share
issued `/share/<token>` URLs **directly using the Jetson HTTPS origin**, not
through Vercel: a viewing token must not be passed through another service.
The Vercel domain is a public entry URL, not a replacement media host; when
the Jetson/Funnel is offline, the viewer is unavailable.

Do not serve the dashboard bundle directly from Vercel without a tested
same-origin API, stream and authentication design. Direct browser requests
to a private Tailscale host cannot serve general public visitors. A Vercel
reverse proxy would require separate continuous-video and cookie testing
before replacing the redirect. Neither Vercel project issues shared tokens;
the private operator listener on port 8765 is never published.

After deployment, confirm Enrollment opens and uses the intended Convex
deployment; follow the dashboard Vercel URL and check the redirected shared
viewer shows Health / Attendance / Recordings. Without an approved viewer
cookie, `/api/v1/status` must return 401. Authenticated playback and actual
phone decoding remain separate checks requiring an approved link and device.
Vercel can skip unchanged workspace projects automatically for GitHub
monorepos; use that setting instead of writing an extra ignore script.

The Jetson has one dashboard build and two fixed authority listeners. The private
`operator` listener normally binds to the Jetson Tailscale address on port 8765.
The `shared` listener always binds to `127.0.0.1:8766`. Both serve the same Vite
build. A small `/api/v1/bootstrap` profile removes unavailable tabs and controls
from the common React tree. The security boundary is still the server route
table: admin and control routes are not registered by the shared process.
The authenticated shared profile includes **Health**, Attendance and Recordings.
Health reuses the same dashboard card layout with a strict server-side allowlist
of read-only rates, model timings, temperatures, memory, power, services,
recorder state and storage headroom. It never forwards raw engine status,
process IDs, sensitive paths, model/registry identifiers or full resource
diagnostics. The sampler is bounded to one read per second per listener; shared
requests cannot start engine or recording work. Without a valid viewer cookie,
the public site shows a viewing-code form rather than even an empty Health panel.
The existing Recordings player is identical for both profiles: timeline scrub,
back/forward ten seconds, speed, play/pause, day selection and saved footage
remain enabled for authenticated viewers. Identity edits and storage-detail
administration remain unavailable from shared access.

The optional operator bearer token is a service credential, not a public user
session. The browser keeps it only in session storage. Static and API responses
set CSP, frame, referrer, content-type, same-origin resource and permissions
headers. Hashed Vite assets are immutable-cacheable; the HTML shell revalidates;
APIs and media remain no-store/private as appropriate.

Public sharing uses the same dashboard build and a single public HTTPS landing
URL. An unauthenticated visitor sees a code form and no live/status/history
data. The Jetson owner can configure a four-digit viewer PIN using
`smartcampus-share set-pin` in an interactive shell (or `set-pin --stdin` for
scripted setup). The PIN is **not** committed or passed to Vercel; the Jetson
stores only a salted scrypt digest. Correct PIN entry submits a same-origin
JSON POST to `/api/v1/share/unlock` and receives a 12-hour Secure, HttpOnly,
SameSite=Strict signed session cookie. The cookie is independently verified
on every protected request; it never contains the PIN. Wrong codes are limited
to five attempts per client per five-minute window (with a global limit).
Rotating the PIN invalidates existing sessions. Shared routes remain strictly
read-only **except** this one credential-exchange endpoint. The legacy
`smartcampus-share issue` token-based link still works if deliberately enabled,
but enabling a PIN replaces that credential. A four-digit code is convenient,
not strong authentication: do not use this for highly sensitive footage or
a large Internet audience. There are no accounts or separate public builds.
Long-running shared camera streams also revalidate that same cookie while
delivering fragments: revoking or replacing the link closes an already-open
stream rather than merely blocking new requests. Isolated HTTP streaming
regressions cover both cases without touching the production credential.

Both listeners allow `media-src 'self' blob:` in their Content Security Policy;
the shared H.264 player attaches its MediaSource through a blob URL.

The [October 30 deployed browser check](../../jetson/receipts/dashboard-browser-qualification-20261030.json)
confirmed exact attendance playback and ten-second skips, both live H.264
decoders, the issue explanation, Profiles and the LCD preview in Chrome.
An isolated shared-profile Jetson listener with a disposable viewer credential
also decoded both cameras, played exact attendance footage, and rejected
admin/write routes. With two shared viewers and one operator viewer, all six
camera videos decoded near 30 FPS and the media owner still produced about two
fragments per second per camera. Opening the LCD kept that camera cadence and
started the separate 4 FPS screen lane. The real public Funnel served the shared
build and denied unauthenticated access. A valid production-link browser session
and matched loaded CPU/bandwidth cost remain unverified. Quiet cgroup samples
showed media-owner CPU around 44%, 47% and 55% of one core across the one-viewer,
three-viewer and three-viewer-plus-LCD phases. The temporary shared listener was
outside the production shared-service cgroup, so those samples do not measure
its viewer transport cost. No credential or encoder setting changed during the
check. A small off-path night denoising screen found
no justified improvement over the noisy raw source; do not promote a filter from
that diagnostic alone.

The shared API keeps the useful protections proven by the retired stakeholder
access path: GET/HEAD-only handling, safe response projections, finite numeric
telemetry, short request-coalescing caches, a two-read historical-I/O budget,
newest-first 24-session recording pages, and a bounded one-worker saved-frame
lane. At most eight distinct frame jobs are admitted; excess work gets HTTP 429
instead of building an unbounded Python queue. Identical saved-frame requests
share one decode and cached result.

`smartcampus-media.service` is the one internal browser-media owner. The engine
still publishes its raw latest preview for the physical terminal. The media owner
watches short demand leases from both authority listeners, software-encodes one
H.264/fMP4 camera representation per camera only while somebody is watching, and
publishes the latest keyframe fragment through internal shared memory. Both
listeners fan those same fragments to their viewers, so adding viewers does not
add camera encoders. LCD capture stays low-rate JPEG in the same media owner but
uses a separate demand lane.

Operator diagnostics cannot be enabled while a shared live viewer is connected,
and shared live refuses to start if diagnostics were already active. This keeps
raw tracker/debug IDs out of the common pixels exposed to shared viewers without
creating a second streaming implementation.

Public ingress is replaceable plumbing. Application code knows only the loopback
shared listener. Tailscale Funnel is the first low-setup option to test when an
Internet link is needed; it is not a media or authentication dependency. If its
relay limits are unsuitable and the site has direct public reachability, direct
HTTPS can replace it without changing SmartCampus. Do not expose the operator
listener on port 8765 through public ingress, and do not add WebRTC, HLS, an SFU
or another relay stack unless measured viewer load requires it.

Distribution keeps one web application and a thin Windows shell. The
`smartcampus` command opens the configured Jetson URL in a standalone Tauri
window because the operator UX requires an app window without normal browser
chrome. The shell does not bundle a second dashboard build, API client, cache or
updater. No service worker/PWA cache is used; one Jetson-served web release path
avoids stale application/API/biometric state.

## Final qualification

The October 20 [redesign qualification](../../jetson/receipts/dashboard-redesign-qualification-20261020.json)
is historical evidence for the earlier JPEG stream, not the selected H.264 path.
Its whole-appliance run used three live viewers per camera during busy and
overload phases. Busy viewer delivery stayed around 29.4 FPS with no preview,
status or attendance client failures. Under overload, the engine itself
saturated around 24.4 processed FPS and all six viewers followed that produced
rate instead of building stale queues. The recorder wrote 1,384 pairs with zero
writer drops; all eight sessions completed and sealed.

The [October 30 matched H.264 comparison](../../jetson/receipts/dashboard-resolution-comparison-20261030.json)
uses the unchanged full-device scenario at 960x540 and 640x360, with identical
model, recording and transport settings. The selected 640px run delivered
28.92 FPS busy and 23.25 FPS overload versus 27.89 and 21.73 at 960px;
its media CPU was 51.1% versus 71.2% of one core during busy. Both runs
delivered near their engine output with no measured-phase client failures,
zero recorder drops and complete session sealing. Both **failed** strict
30 FPS loaded capacity and camera-frame coverage; no result implies a
guaranteed 30 FPS in extreme overload. Neither qualifies public Funnel
throughput or overloaded browser decoding. Do not add another stream rendition
or fixed 15 FPS fallback without evidence of a separate delivery bottleneck.

A deployed Chrome run showed both live cameras at roughly 30 displayed FPS and
first paired useful images in about 0.26 seconds on the operator laptop. Restarting
only the remote service caused roughly 0.96/1.16 second maximum live-frame gaps
without restarting engine or recorder. Restarting the engine caused roughly
15.85 second live-frame gaps while TensorRT/runtime restarted; the same page
resumed without reload and remote/recorder stayed alive. After recovery, the
Jetson health check returned both cameras to about 30 FPS and all intended
services active.

These results do **not** establish 30 FPS under overload or physical-phone
thermal/battery behavior. Phone qualification used a 390x844 Chrome layout/input
check because no physical Android/iOS device was connected.
