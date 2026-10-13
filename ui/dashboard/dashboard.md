# Dashboard

The dashboard shows the existing Jetson UI. Its redesign is later work. [Pipeline](../../pipeline/pipeline.md) owns live models, attendance meaning and recording evidence. [Jetson](../../jetson/jetson.md) owns service operation.

Service CPU needs two readable counters from the same sampling period. A missing
counter clears its history; recovery starts with unknown CPU rather than a spike
from an older interval. Unknown is not zero utilization.
The remote owner samples host resources at most once per second on demand.
Viewers share that read-only snapshot and its source timestamp, so another viewer
does not repeat kernel reads or change the CPU sampling window. No extra worker
or timer is needed.

The [dashboard review brief](dashboard-review-brief.md) combines the user goals, review prompt and audited data inventory for a reviewer without repository access.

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

Browsers read the framed HTTP stream with Fetch/ReadableStream. Status uses serial 1 Hz requests. Hidden pages stop page-specific polling.

Live cameras display their latest frames independently; browser arrival does not
make them a synchronized pair. The stream preserves device timestamps as integer
strings. Source age is measured on the Jetson when sending, so it excludes later
network and browser delay. Do not subtract a Jetson monotonic timestamp from a
laptop or browser clock, or call stream duration frame latency.

A stream reconnects after five seconds without a complete frame. A stalled GET expires after ten seconds. Mark the last image as reconnecting so an old frame does not appear live. Compare delivered gaps with engine frame counters before blaming inference.

Physical-screen viewing reads the X11 display only while requested. One worker captures and encodes each image for all viewers. Closing the page ends demand after a short lease. It does not run inference or rebuild the terminal. [Device evidence](../../jetson/receipts/lcd-stream-20261005.json) records readability and simultaneous camera/screen delivery.

The terminal disables X11 blanking at startup. The appliance session also disables dimming and idle suspension. Screen viewing does not keep the display awake.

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

Keep the existing appearance and behavior during the repo overhaul. Use normal package tools for frontend work. Check shared transport changes with the client/server behavior tests. Measure streaming under the complete Jetson workload before selecting rate, size, quality or codec changes.
