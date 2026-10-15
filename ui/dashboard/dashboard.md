# Dashboard

The dashboard shows the existing Jetson UI. Its redesign is later work. [Pipeline](../../pipeline/pipeline.md) owns live models, attendance meaning and recording evidence. [Jetson](../../jetson/jetson.md) owns service operation.

A read-only October 13 system/Python trace localized a slow current-day attendance
request to `RecordingLibrary._day_snapshot` and manifest loading, with JSON decoding
and path handling prominent. The request took 30.09 seconds; this is a measured
code-investigation lead, not proof of the separate preview reconnect cause.
[Tracing evidence](../../jetson/receipts/whole-jetson-agent-harness-20261013.json)
retains the raw captures and observer cost. UI redesign should address query scope
and repeated metadata work before adding loading messages or broader retries.

On Oct 14 the recording library stopped reopening unchanged manifests whenever
the live recorder changed the current-day revision. A read-only Jetson probe over
2,858-2,859 selected manifests cut a warm catalog refresh from 1.27 s to 0.48 s
and the attendance fallback from 0.95 s to 0.36 s; the candidate re-decoded zero
unchanged catalog manifests and only one actively changing attendance manifest.
Payloads and invalidation semantics are unchanged. This isolates and removes the
repeated metadata work identified by the trace; it does not claim that every part
of the earlier 30-second traced request was manifest parsing. Evidence:
[manifest reuse](../../jetson/receipts/dashboard-manifest-reuse-accepted-20261014.json).

Service CPU needs two readable counters from the same sampling period. A missing
counter clears its history; recovery starts with unknown CPU rather than a spike
from an older interval. Unknown is not zero utilization.
The remote owner samples host resources at most once per second on demand.
Viewers share that read-only snapshot and its source timestamp, so another viewer
does not repeat kernel reads or change the CPU sampling window. No extra worker
or timer is needed.

## What runs

One React/Vite app runs in the browser. The existing Jetson remote service uses Starlette for routes and static files, and Uvicorn for HTTP. The Jetson runs no Node server or desktop wrapper.

The laptop can open that same URL in the small Tauri wrapper under `desktop`. It owns no API, authentication, camera transport, state or frontend assets. The installed `smartcampus` command opens that window.

The engine owns cameras and models. The dashboard reads IPC and owner APIs. Its attendance route calls `pipeline.production.attendance.store.read_attendance_day`; the attendance owner resolves the evidence and footage links. The browser does not merge another ledger. Saved recording overlays use exact-frame observations and timing, not slower live status.

Saved-footage frame requests have a ten-second timeout. A stalled decode or
connection releases playback's one pending request so its existing retry logic
can recover instead of leaving the viewer waiting indefinitely. When neither
requested camera has a saved frame, the viewer reports unavailable footage
instead of advancing a blank frame as successful playback.

Attendance and recording dates use the campus `Asia/Phnom_Penh` day, not the browser's local timezone. A remote viewer therefore sees the same day boundary as the Jetson.

## Streaming

Each camera preview is JPEG-encoded once at the selected rate. Viewers share the encoded frames. Another viewer adds socket and network work; it does not add a model or encoder. `pipeline/production/config.json:preview` owns rate, JPEG quality and size. Server startup and the device benchmark read that same selection. The current selection retains 30 FPS and JPEG quality 72; delivered rate follows available processed frames. These settings do not change camera capture FPS.

On Oct 11, framed camera delivery was simplified from two ASGI body chunks per frame (protocol header, then the already-shared JPEG) to one contiguous body chunk. The byte stream is unchanged and the client still uses exact-length reads; JPEG encoding, quality, dimensions and cadence are unchanged. In the matched short Jetson A/B, `ui/dashboard/server/server.py` was the only source difference: remote-process CPU fell from about 36.9% to 33.3% of one core in busy and 28.4% to 27.2% in overload, while processed throughput rose from about 25.25 to 25.59 FPS/camera busy and 18.56 to 19.09 overload. Recording-pair drops stayed zero. Keep the change as a small protocol-delivery work reduction; it does not remove the remaining overload misses/replacements. Evidence: [remote-onechunk-20261011.json](../../jetson/receipts/remote-onechunk-20261011.json).

The installed NVIDIA `nvjpegenc` preview path is also closed by whole-process
evidence. A persistent hardware pipeline can reduce the Python calling-thread
time, but that hides native plugin-worker CPU. After correcting JPEG/video range
and raising hardware quality enough to approach the current q72 decoded fidelity,
an eight-frame live/synthetic suite used about 1.39x the reference process CPU
and produced JPEGs about 1.16x as large on average; one live frame still missed
the strict PSNR parity gate. Keep libjpeg-turbo. Native/hardware encoder trials
must compare process/cgroup CPU rather than `thread_time` alone. Evidence:
[remote nvjpeg rejection](../../jetson/receipts/remote-nvjpeg-preview-rejected-20261014.json).

Browsers read the framed HTTP stream with Fetch/ReadableStream. Status uses serial 1 Hz requests. Hidden pages stop page-specific polling.

Live cameras display their latest frames independently; browser arrival does not
make them a synchronized pair. The stream preserves device timestamps as integer
strings. Source age is measured on the Jetson when sending, so it excludes later
network and browser delay. Do not subtract a Jetson monotonic timestamp from a
laptop or browser clock, or call stream duration frame latency.

A stream reconnects after five seconds without a complete frame. A stalled GET expires after ten seconds. Mark the last image as reconnecting so an old frame does not appear live. Compare delivered gaps with engine frame counters before blaming inference.

Physical-screen viewing reads the X11 display only while requested. One worker captures and encodes each image for all viewers. Closing the page ends demand after a short lease. It does not run inference or rebuild the terminal. [Device evidence](../../jetson/receipts/lcd-stream-20261005.json) records readability and simultaneous camera/screen delivery.

The terminal disables X11 blanking at startup. The appliance session also disables dimming and idle suspension. Screen viewing does not keep the display awake.

The physical terminal now presents the two live camera panes through one Qt OpenGL surface while keeping the attendance canvas and waiting/offline labels on the existing raster widgets. On the production 1080x1920 Xorg/xcb display, direct framebuffer comparison matched the prior raster camera pixels exactly. A seven-phase A/B and an interleaved live repeat reduced combined terminal+Xorg CPU from about 32.1% to 17.6% of one core in the repeat (about 45%) without changing preview cadence, image content, recording policy, or model work. GL is the default; `--renderer raster` / `SMARTCAMPUS_TERMINAL_RENDERER=raster` remain explicit overrides, and startup automatically falls back to the raster view if the OpenGL surface is unavailable. Evidence: [terminal OpenGL acceptance](../../jetson/receipts/terminal-opengl-accepted-20261014.json).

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
| Live camera pixels | Shared framed `/api/v1/stream/{slot}` | Source identity/freshness; independent camera arrival is not synchronization. |
| Camera/model state | `/api/v1/status` | Capture and processed rates, tracks, recognition decisions/quality/PAD, exposure, model and queue health; latest state, not complete history. |
| Current presence | `status.presence` from usable inside tracks | Availability, named/anonymous counts; not an entry-minus-exit ledger. Unavailable is not empty. |
| Named attendance | Journal plus recording recovery through `/api/v1/attendance?date=...` | Sighting times/camera/source/certainty and exact covered footage links. Outside sightings do not establish entry. |
| Month calendar | `/api/v1/attendance/calendar?month=...` | Distinct inside-evidence labels per day; no formal schedule or historical roster. |
| Saved footage coverage | `/api/v1/recordings?date=...&include_days=false`; optional `view=review` | Sessions, source coverage, gaps, video availability, acquisition reasons and predictions. Compact view reduces payload after full catalog construction. |
| Saved moment | `/api/v1/recordings/{session}/frame/{slot}?at=...` | Jetson MP4 decode/overlay/JPEG; source-indexed timing and skew headers. Current output is at most 640 pixels wide, JPEG 70. |
| Saved frame evidence | Recording owner's `samples.jsonl` and `timing.jsonl` | Detector rows, tracker membership/association, pose, identity/candidate/quality/PAD facts and availability for saved frames; no generic raw-observation endpoint. |
| Passage and review | Runtime/recording predictions; canonical Passage review state | Predicted crossings, operator identity corrections and visually reviewed truth remain separate. `needs_review` is unconfirmed recorded crossings, not unknown people. |
| Enrollment | Local registry, hosted sessions/source media; current status identity list | Labels, enabled state, roles, template/sample provenance and source integrity. Desktop list exposes embedding count, not bucket progress or per-person update time. |
| Unnamed profiles | `/api/v1/face-gallery/review`, exact capture images and explicit corrections behind the existing dashboard access boundary | One anonymous collection includes known and unknown visitors alike. A dedicated page shows provisional profile cards, best coarse face views, native pixel size, selection scores and defects. Cross-visit groups are suggestions against fixed seed samples; vectors and identity similarity scores stay server-side. Selecting a profile freezes its source snapshot for review. An administrator includes/excludes encounters, supplies a real name, and enrolls the exact approved sources through the existing enrollment owner; existing named identities cannot be overwritten by this action. Separate, clear separation and Same person correct grouping; earlier incomplete alignment crops require fresh capture. `RemoteClient` reads the same evidence and correction contract. |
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

## Measured query limits

Read-only Jetson checks on 2026-10-13 found the following local HTTP times.
These exclude laptop transit/rendering, use small samples and are not guarantees.
Services were not restarted and OS caches were not cleared.

| Query | First observed | Repeats | Scope |
| --- | --- | --- | --- |
| October calendar | 3,009 ms | 14 / 7 ms | Requested month |
| October 5 attendance | 223 ms | 28 / 26 ms | 23 events |
| October 5 catalog | 145 ms | 15 / 16 ms | 234 sessions, about 367 KB |
| October 13 attendance | 30,374 ms | 15,967 ms | Zero events, 207-byte reply |
| October 13 catalog | 20,326 ms | 23,568 / 21,924 ms | About 2,090 sessions, 2.81 MB |

Fresh separate reader caches with warm OS cache measured month 1,835 ms then
under 1 ms, and October 5 day 180 ms then 20–21 ms. This is application-cold,
not cold storage. The current-day paths exceeded the client's 10-second GET
deadline, including attendance with a tiny response. Before changing UI loading,
profile answer preparation and avoid constructing full detailed catalogs for
simple coverage. Raising a timeout alone does not remove that work.

An owner-derived compact coverage projection could share the selected-day
response. This is a proposal, not an implemented field. Unknown history also
needs a projection if the UI requires it: a metadata-only scan of 234 October 5
sessions/42,691 pairs took 4.75 seconds and found 800 unnamed track fragments,
not 800 distinct people. Do not repeat a full scan on every UI poll.

## State boundaries to preserve

- No metric observations means count zero and null duration; a measured zero has a positive sample count. Missing/stale is different. Some bookkeeping metrics sample zero per cycle; those counts are not model calls.
- The dashboard service count currently uses cgroup-directory existence for five services, not full systemd/runtime health. Strengthen the source before promising more than process-group presence.
- A controller query exception currently clears both AC/lights sections and sets `lights_online=false`; that does not prove both independent paths are offline. Automation/door snapshots remain separate.
- `room.updated_at` is query completion time, not device transition time or physical AC confirmation. Failed queries may omit it.
- Saved playback currently offers 1×/2×/4× with at most eight frame-pair requests per second and one pair in flight. It skips obsolete display moments to preserve playback speed; that is not exhaustive frame review.
- Indexed A/B playback shares sample/index/time while retaining individual camera times/skew. October 5 skew was p50 8.82 ms, p95 22.86 ms, max 57.548 ms across 42,691 pairs; no universal bound is established.
- One active-session check read a pair 0.56 seconds old successfully. Catalog discovery can lag playable source data. This is not a guaranteed live edge.
- The reported preview reconnect cause remains unproved. Slow queries exceed their own deadline; they do not alone establish why a separate preview stream stalled.

## UI review direction

Keep the minimal visual style and persistent paired preview. Make calendar and
student status central to attendance, with person → moment → evidence detail
inside that task. Show recognized people first and make unknown/review cases
optional with precise definitions. Remove repeated errors and unnecessary copy.
Data/API correctness and loading costs need attention before presentation work.
Final views, policy changes and any desktop capture flow remain to be decided.
