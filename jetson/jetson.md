# Jetson operations

This is the operational runbook for the SmartCampus Jetson. Keep it short. Architecture belongs in [`../pipeline/pipeline.md`](../pipeline/pipeline.md), camera behavior in [`../pipeline/production/cameras/cameras.md`](../pipeline/production/cameras/cameras.md), and Passage work in [`../pipeline/passage/passage.md`](../pipeline/passage/passage.md).

## Normal workflow

Connection settings live in ignored `.codex/jetson.env`; start from `jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

Use `deploy` for a normal update. It syncs the payload, builds selected device engines, refreshes services, then checks running state and deployed bytes. Full camera and environment diagnostics are separate checks. Throughput is reported, not used as a model-promotion step. The benchmark establishes performance.
Candidate naming uses the Convex source-session completion and sample-metadata contract. Deploy its matching backend schema/functions before a worker that sends those fields; the Jetson deploy command updates device services, not Convex. Candidate capture/quality audits belong to `pipeline.production.recognition.pilot_gallery_eval candidates`; native current-contract evidence and independent visit labels remain necessary for identity claims.

The [October 15 unnamed-profile pilot check](receipts/face-profile-pilot-20261015.json) verifies the corrected full-source face alignment and the dashboard review flow. The standard loaded run completed all 176 enrollment images, sealed eight recording sessions and dropped no recording pairs; busy/overload reached 29.49/26.75 FPS per camera. Capture losses and dense recognition admission limits remain visible. The retained morning crops predate the correction, so natural current-contract captures, independent return-visit labels and authorized naming acceptance remain open.

The same receipt's all-people update covers the later collection change: known and unknown people now use one anonymous gallery, and `pilot_gallery_eval compare` checks it against saved named enrollments and source-bound attendance context. The device accepted-person smoke retained two samples and compared them without changing enrollment. The subsequent standard run completed all 176 images and eight sealed sessions with zero recording drops at 29.52/27.13 busy/overload FPS per camera. Its forced ambiguous PAD results retain no gallery samples, so that run does not establish collection-write capacity under saturation. [Pipeline](../pipeline/pipeline.md#candidate-review-and-promotion) owns the private comparison command.
`sync <file> ...` and `plan <file> ...` include explicitly selected work files,
including owner experiments. Normal full sync still excludes experiments and
generated output. Keep a trial in its owner; remove it after the decision.

Exclusive Jetson actions share one Windows mutex. The front door writes ignored
`.codex/jetson-operation.json` metadata after acquiring it and reports a live
holder PID, action and start time on contention. The mutex remains authoritative;
stale or malformed metadata never blocks an operation. Contention still fails
immediately by default. For coordinated agent work, set
`SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS` to a bounded `0..600` value to wait
for the same mutex before failing; no operation runs concurrently and no lease is
bypassed.

Streamed SSH commands run in a supervised remote process group. If the local SSH
connection disappears, the supervisor terminates that command group instead of
leaving long model builds or probes orphaned on the Jetson. Payload TERM/EXIT
traps still run, so qualification scripts can restore services; services launched
through systemd remain owned by systemd and are not tied to the SSH process group.

Compute reports keep PID/start-time process identity and link model-batch frame
IDs to preview delivery and recorded selections. Outputs can arrive in a later
phase; recording deliberately selects fewer frames. These IDs describe frames
admitted to the engine, not every physical exposure. Short scenarios warm up in
the named normal scene, or the first scene when normal is absent. Older short
runs could warm up in busy mode and leave event recording active during normal.

Model preparation reads only the selected sources in the current detection, pose and recognition owner folders. The old one-time source migration is retired after confirming that all four selected files exist on the Jetson and none remains at its old path. A missing source must stop preparation before any build starts. Device-local and alternative model inputs remain protected data; generated TensorRT engines can be rebuilt.

Failed model promotion restores only files actually moved. If restoration fails,
the `.previous` engine or manifest is retained; recover that backup before another
build. Preparation must never delete an untouched selected artifact.

For a narrow change, use the owner-specific path instead of a full deploy:

```powershell
.\dev.ps1 jetson engine-deploy <engine-owned paths...>
.\dev.ps1 jetson recorder-deploy <recorder-owned paths...>
```

These selective deploys verify remote hashes and restart only the owning service. Use them when preserving the rest of the live appliance matters.

An optional research-audit schedule is not a deployment requirement. Recorder
code owns its persistence. Engine-only deployment still refuses an active audit
and checks that the recorder was not restarted.

Recorder deployment accepts runtime Python files directly under `pipeline/production/recording`, including its policy reader. It follows the owner folder rather than a second filename list. Use normal `deploy` when changing the shared production config.

`pipeline/production/recording/ipc.py` is shared by the engine writer and recorder reader. Its v2 reader accepts legacy v1 JSON metadata. For a selective IPC protocol rollout, deploy the backward-compatible recorder reader first, verify health, then deploy the engine writer. A normal full deploy can update both together.

For read-only investigation:

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson readiness
.\dev.ps1 jetson alignment
```

`health` is the normal first check. `diagnose` is the larger resource snapshot. `alignment` verifies deployed bytes. `check` is more disruptive because it temporarily restarts the engine for exclusive camera diagnostics.

Benchmark startup reserves estimated output space above the recorder's early cleanup trigger. Complete default runs used about 0.5 GiB; the estimate allows 1 GiB and scales with scenario duration. It is a storage estimate, not a workload-capacity claim. Use `benchmark collect` for closed runs rather than deleting real footage to make space.
An explicit local `benchmark run --scenario <path>` stages that one scenario to a unique temporary Jetson path for the run, including owner experiments excluded from normal sync. The temporary file is removed afterward. This keeps scenario bytes intentional without broadening deployment or experiment sync.

Jetson actions that mutate the appliance or allow arbitrary remote commands are serialized by the Windows front door. A concurrent deploy, selective deploy, sync, soak, device benchmark, restart check, Passage benchmark, or `exec`/`script`/`run`/`shell` command fails fast by default instead of interrupting another operation or stealing benchmark camera/service ownership. Set `SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS` only when a caller intentionally wants a bounded queue behind the same exclusive mutex. Read-only `health`, `diagnose`, `readiness`, `alignment`, and evidence pulls remain available without taking that exclusive lease.

Run `.\dev.ps1 jetson help` for the current command list instead of copying every helper into this file.

## Service ownership

The appliance normally runs:

| Service | Owns |
| --- | --- |
| `smartcampus-engine.service` | cameras, live models, tracking/recognition state, IPC |
| `smartcampus-recorder.service` | automatic recording from engine IPC |
| `smartcampus-remote.service` | Tailscale dashboard, API, preview transport, and room control |
| `smartcampus-terminal.service` | physical terminal UI |
| `smartcampus-telemetry.service` | bounded engine health history |

Only the engine may open production cameras or own live inference models. Everything else is a client.

### Whole-appliance performance budget

Do not optimize only the inference thread. The October 9 [whole-appliance runtime audit](receipts/whole-appliance-runtime-audit-20261009.json) sampled the complete Jetson and the accepted full workload. Under busy/overload the largest non-engine costs are the event recorder and its software FFmpeg encoders, the demand-active remote preview encoder, the two camera capture/decode processes, and the physical terminal/X11 display stack. The terminal contract is `DISPLAY=:0`/`xcb`, not a GNOME Shell API.

Orin Nano has no NVENC video encoder. An OS or package change cannot enable it.
Recording uses software encoding; preserve quality and cadence when comparing
changes. See [NVIDIA's device guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/Multimedia/SoftwareEncodeInOrinNano.html).

The same audit keeps resource use distinct from critical-path time. The overload engine still spends about 43.6 ms p50 in the model batch, including roughly 24.1 ms detector and 9.4 ms pose, while the whole system averages only about 59% CPU and 29% GPU. Background CPU reduction may improve contention, power and determinism, but it is not a 30-FPS claim by itself. Test each subsystem against the unchanged full appliance before retaining it.

Benchmark timing must distinguish **elapsed wait**, **aggregate resource cost**, and
**critical-path compute**. Camera `read_ms` includes waiting for the next source
frame; capture-process CPU includes parallel native decode/color-conversion threads.
Neither should be presented as an additive camera-to-YOLO latency. Report source
cadence, capture CPU, parent resize/letterbox, GPU input conversion and model
execution as separate overlapping lanes, and use end-to-end processed FPS to validate
the appliance. Stage measurements exist to locate removable or overlap-friendly work,
not to manufacture a corrected FPS number by subtraction.

Use current full-device measurements to choose the next cost to reduce. Inspect
recording, preview, capture, inference and desktop work; do not repeat rejected
trials without new evidence. Preserve camera pixels, recording evidence,
30-FPS preview policy and existing correctness contracts.

Terminal setup hides the desktop power indicator and stops its existing
application groups. Hiding autostart alone left 34 old groups with hundreds of
event-waiting children. The [cleanup check](receipts/desktop-indicator-cleanup-20261011.json)
reduced process count from 968 to 326 and freed about 897 MiB of available RAM.
Clocks and OC3 count were unchanged; SmartCampus's own protection remains active.
The full clean-session reference reached 29.84/25.19/15.88 FPS per camera in
normal/busy/overload. It completed 176/176 enrollment images without recorder
drops or measured client failures; source losses remain. Status-sampler CPU
averaged about 25 ms per call. Models and settings matched the earlier run;
this single follow-up is not an isolated or repeatable FPS improvement claim.

The [October 12 appliance receipt](receipts/whole-appliance-optimization-20261012.json) retains the earlier measurements. The October 11 handoff is retired in Git history. Direct MJPEG-to-BGR decode and one-chunk remote delivery remain selected. Recorder priority/codec substitutions, native exposure metering and terminal paint changes remain rejected. The old minimal-X rejection depended on graphical recorder state; the headless recorder allowed the qualified display session below. Sustained overload still has visible capture misses and scheduler replacements.

An October 13 [remote async-stream screen](receipts/remote-async-stream-handoff-20261013.json) also keeps the existing one-chunk delivery. Per-viewer and shared-slot async wakeups reduced the remote service by only about two CPU percentage points of one core. In the matched seven-phase run, busy throughput moved 28.61 -> 28.37 FPS/camera and overload 21.89 -> 21.84 while remote CPU fell about 2.39 / 1.81 points; viewer delivery stayed faithful but there was no appliance capacity gain. The async runtime variants were removed; their CPU attribution support remains in the benchmark harness.

Recorder-side OpenCV BGR-to-I420 conversion is also rejected by the October 13 [I420 screen](receipts/recorder-opencv-i420-20261013.json). It shifted color-conversion CPU from FFmpeg into the recorder, saved only about 0.09 ms combined CPU per encoded frame (about 0.27% of one core for both 15-FPS streams), and the decoded output was not exact. The selected recorder therefore still feeds BGR24 to the fragmented MPEG-4 Q3 FFmpeg writers.

The final October 13 [system residual-process audit](receipts/system-residual-process-audit-20261013.json) also samples CPU outside the SmartCampus service cgroups. On a fresh minimal-session boot, Xorg was the only material external user-space cost at about 10.3% of one core; the next entries were low-single-digit UVC camera kernel workers, `systemd --user`, NVIDIA GPU work and Tailscale. GNOME Shell was absent and both AccountsService session selectors were `smartcampus-terminal`. There is no remaining hidden desktop/daemon consumer large enough to justify another platform rewrite.

The October 13 [minimal display-session qualification](receipts/minimal-display-session-accepted-20261013.json) removes GNOME Shell and the desktop compositor while keeping GDM, Xorg and the existing xcb terminal. The matched full 1728 MHz run used identical benchmark/source inputs, completed all intended work, kept OC3 unchanged at 170 and recorded zero writer drops. Busy processing improved from 27.60 to 28.99 FPS/camera and overload from 21.28 to 21.83; busy scheduler replacements fell 82 to 29, overload capture misses fell 363 to 318, and memory use dropped about 0.5 GiB. This is a desktop-work reduction, not a claim that saturated operation is lossless. The custom session adds no window manager or compositor: GDM/Xorg starts, the existing `smartcampus-terminal.service` remains the sole UI owner, and the session stays alive behind it. Direct EGLFS/DRM remains rejected on the installed Qt/NVIDIA stack.

The October 14 [terminal OpenGL qualification](receipts/terminal-opengl-accepted-20261014.json) keeps that same minimal Xorg/xcb session but moves only the two camera-pane scaling/composition steps into one `QOpenGLWidget`. Direct framebuffer comparison is byte-exact against the raster camera panes. An interleaved live repeat reduced combined terminal+Xorg CPU from about 32.1% to 17.6% of one core; the saved seven-phase A/B shows the same direction across normal, busy, overload and recovery with zero recorder drops. GL is the terminal default, with the previous raster view retained as an explicit override and automatic startup fallback if the OpenGL surface is invalid.

The October 12 [verified closeout](receipts/whole-appliance-optimization-20261012.json) records the later detector/recognition/sampler/recording-IPC work and qualified native YUYV ingest for Camera B. The final unchanged loaded repeat reached about 29.83 normal / 27.16 busy / 18.49 overload FPS per camera, restored services, and kept overload misses/replacements visible. Deployment alignment matched all 604 runtime files at commit `0b300b06dc20`; the following health probe passed with all five services active and zero restarts. Treat this as the close of the current optimization pass, not as a 30-FPS loaded guarantee or a reason to hide the remaining capacity limit.

The **current October 14 closeout** supersedes those older throughput references for the selected runtime. The [final whole-appliance audit](receipts/whole-appliance-final-audit-20261014.json) completed the standard 20-second warmup plus seven 30-second phases, all 21 enrollment requests / 176 images, eight sealed recording sessions, and zero recording drops while keeping real overload misses and scheduler replacements visible. The subsequent [Camera B YUYV startup qualification](receipts/camera-b-yuyv-startup-reopen-accepted-20261014.json) kept native YUYV active in every sampled phase, wrote 1,385 recording pairs with queue high-water 1/8, and reached about 29.56 busy / 26.86 overload FPS per camera. The bounded reopen is startup-only; it does not skip frames, change pixels, loosen thresholds, or add steady-state work. Benchmark reporting now also separates warmup client retries from measured-phase failures and refuses to certify a requested native-YUYV workload if the camera silently fell back to BGR. Loaded 30 FPS remains a goal, not a correctness requirement.

For a blank physical display with healthy services, check `xset q` in the terminal's
X11 session. `configure_terminal_session.sh` owns the selected minimal GDM session
and idle behavior; the fullscreen terminal disables X11 blanking on startup.
Opening dashboard LCD only reads the display and should not be needed to wake it.
If the custom session itself must be recovered over SSH, set both AccountsService
`Session` and `XSession` back to `ubuntu`, then restart `gdm3`. Both properties are
required on this image; changing only `XSession` did not change the GDM login in
qualification. Re-running `configure_terminal_session.sh --activate` selects and
checks the SmartCampus session again.

For dashboard freezes with advancing engine frames, inspect NetworkManager's
supplicant transitions. The installed Realtek driver repeatedly roamed to another
AP and disconnected even with a NetworkManager BSSID lock. Service installation
disables its proactive roaming on interface-up, retaining expired-link/resume
recovery. This is a fixed-appliance setting, not a reconnect watchdog or AP pin.
`roam_flags` under `/proc/net/rtl88x2ce/<interface>/` should keep bit 2 clear.

Wi-Fi power saving is also disabled on the current stationary appliance's active
NetworkManager profile (`802-11-wireless.powersave=2`), with `iw` applying it to the
live interface. Check `iw dev <interface> get power_save` after reconnecting.
Roaming suppression alone did not stop the October 6 disconnects. The device also
went offline with power saving off while the physical terminal kept updating.
Power saving off is a reversible trial, not a confirmed fix. Compare supplicant
transitions and delivered frame gaps; a short smooth stream does not prove stability.

Service installation enables persistent systemd journals with a 128 MiB disk
budget, 32 MiB runtime budget and seven-day retention. This preserves failure
evidence across reboot without an extra logger. Writes sync every 30 seconds;
an abrupt power loss may lose the final unsynced messages. The October 6 outage
before this change cannot be diagnosed retrospectively because its journal was
volatile. After a recurrence, inspect both the previous boot's NetworkManager /
supplicant messages and kernel journal (`journalctl -b -1 -k`), alongside engine
frame freshness. Keep the network cause unconfirmed until those records show it.

Useful service commands:

```bash
systemctl --user status smartcampus-engine.service
systemctl --user status smartcampus-recorder.service
journalctl --user -u smartcampus-engine.service -n 100 --no-pager
journalctl --user -u smartcampus-recorder.service -n 100 --no-pager
```

## Device-local engines

Deployment builds the artifacts selected by `pipeline/production/config.json`. Stage builders own their model formats. Paths are relative to the config folder. Rebuild device artifacts when their manifests are stale. Do not edit manifests to hide a mismatch.

Full tracked sync and deployment save their file manifest in
`jetson/deploy/output/source_manifest.json`. The alignment command checks those
exact bytes. A narrow sync keeps the previous receipt only so alignment can
show which recorded bytes changed or disappeared; it does not create a new
full-deployment receipt.

Inspect installed manifests with:

```bash
cat pipeline/production/detection/models/yolo26n.engine.json
cat pipeline/production/pose/models/yolo26n-pose.engine.json
```

## Automatic recording

The recorder reads the paired 960x540 recording IPC stream. It does not open cameras or load models.

The recorder uses one root, `pipeline/production/recording/data`, and one free-space reserve (24 GiB by default). All behavior settings come from `pipeline/production/config.json:recording`; the recorder and benchmark use the same reader. The old `recorder.env` selectors and audit mutation commands are retired. [Recording](../pipeline/pipeline.md#recording-and-telemetry) owns timing, protection and retention. The Jetson has one NVMe filesystem; separate mount selection and storage quotas add work. The reserve leaves operating and deployment space.

Recorder shutdown lets the parent drain and close its encoders before forced cleanup (`KillMode=mixed`, with the existing 10-second timeout). Benchmark clients copy these installed stop settings. A zero service exit does not prove each video closed successfully; reports inspect session state and errors. See the [Jetson shutdown check](receipts/recording-shutdown-20261008.json).

Change recording policy in that config and use normal deployment. Research audits remain paused (`validation_audit_interval_seconds: 0`); their saved duration, weekday scope and dimensions are retained. Before starting a research collection, bind its declared policy to the selected settings and collector source. An ordinary deployment does not require that research step. Persisted audit counters and schedules are data, not another policy source.

Check recorder state with:

```bash
cat ~/.local/state/smartcampus/recorder/status.json
systemctl --user status smartcampus-recorder.service
```

A `storage_pressure` suspension means retention could not restore the configured reserve. Do not lower the reserve as the first fix. Check disk usage and retention behavior first.

Historical device profiles stay under `benchmark/output`. Large text traces may use gzip; decompress them before using an older reader. These files preserve research evidence, not current full-device capacity.

### Whole-device tracing

Use a short trace when capacity results show a delay that stage timers cannot
explain. It observes all processes, including capture, recording, streaming,
desktop and kernel workers. It does not change production settings or stop
services. A launched command can manage its own services.

```powershell
.\dev.ps1 jetson benchmark trace record --seconds 15 --output jetson/benchmark/output/system-check
.\dev.ps1 jetson benchmark collect system-check
.\dev.ps1 benchmark trace inspect jetson/benchmark/output/system-check --start 3 --seconds 0.1 --pid 1234 --limit 8
.\dev.ps1 benchmark trace query jetson/benchmark/output/system-check/system.sqlite "select pid,name from process" --limit 8
.\dev.ps1 benchmark trace report jetson/benchmark/output/system-check
.\dev.ps1 benchmark trace inspect jetson/benchmark/output/system-check --events --start 3 --seconds 0.033 --pid 1234 --limit 40
```

The Jetson needs the official [Perfetto tools](https://perfetto.dev/docs/getting-started/linux-cookbook).
Install the Perfetto launchers as `~/.local/bin/tracebox` and `~/.local/bin/trace_processor`
from `https://get.perfetto.dev/tracebox` and
`https://get.perfetto.dev/trace_processor`, then make them executable. These
launchers download the matching native binaries. Do not upgrade the OS/driver
just to install a profiler. Captures save tool versions and the exact native config.
For native queries on Windows, save the same official `trace_processor` Python
launcher under `~/.local/bin/trace_processor`. The CLI invokes it with the repo
Python, handles its first download before reading CSV and reports the parser version.
Collect verifies closed trace files even when capture checks mark them incomplete.
Inspect shows closure, completeness and collector health; loss evidence stays usable.
Hardware samples prefer the recorded monotonic clock so a UTC clock adjustment
does not move them into a different CPU/GPU time window.

Launched commands have a three-second observation buffer before and after them;
change it with `--buffer-seconds`. This is separate from benchmark warmup and
measured phases. Command start/end and phase clocks stay in the saved evidence.
Twenty seconds of workload warmup and the standard thirty-second phases remain
the capacity default. Shorter phases are diagnostic screens and may not finish
enrollment or recorder transitions.

After collection, start with `trace report` on the laptop. The same compact JSON
is saved in `brief.json`. Columns appear once per table. It shows phase costs,
delivered FPS, missing frames, queue age, clocks, OC3 and typical call costs.
The CPU tables keep process demand, top threads and per-core running time separate.
Core rows also show observed scheduling coverage: missing coverage is not idle.
The process/thread rankings are bounded; `diagnosis.json` and scheduling events
retain the wider view. "Percent of one core" is demand, not core placement.
Process IDs link cost rows to names and sampled memory. CPU cost is per phase;
memory sample peaks cover the whole capture. Each call's mean, median and p95
remain separate from the largest outliers. Repeated frame-loss sentences are
replaced by complete per-camera counts; original reasons stay in the workload
summary. Missing work, capture loss and unmeasured values remain visible.
Passive captures also show whole-capture CPU threads. Without camera calls, the
default zoom selects a p95 active CPU bin inside the launched command, excluding
its observation buffers. A requested stack PID takes priority; otherwise the
largest CPU owner is selected. This is a useful starting point, not proof of a
delay's cause. Wait rankings follow that owner; `inspect` without `--pid` keeps
the system-wide view. Command duration includes startup; its log retains any
application-specific timings.

Use the printed zoom command for ordered text events. `inspect --events` requires
`--seconds` and accepts `--pid` and `--limit`. It keeps original integer
nanosecond starts/durations, owners, streams, slice IDs, recorded CUDA links and
saved application calls. CPU, states, CUDA APIs, GPU work and links each have
their own row limit and truncation notice. It omits dormant sleepers from this
view; all runnable threads and threads doing CPU/CUDA API work in the window
remain eligible. Linked application calls also show their caller states. Narrow
the time/PID or increase the limit when a table is truncated. Negative starts
mean an interval began before the window. Timestamp precision is not a claim of
nanosecond measurement accuracy.

A **launched benchmark trace** also enables unsampled deferred-job evidence in
the benchmark child. Normal untraced benchmark runs do not install these observers.
`deferred_jobs` counts individual face crops, not track IDs: a better crop can
replace a queued one; admission failures, PAD/identity submission and results,
and late retirement stay separate. Cohorts use the job's first queue phase, so
later-phase submissions or terminals do not distort the original phase demand.
Cross-phase terminals are counted explicitly. Exact submitted crop objects link
to PAD and AdaFace call rows. `enrollment_gpu_jobs` similarly uses request
admission phase and follows partial GPU batch claims, caller timeout and terminal
request outcome. One completed
GPU batch is not a completed enrollment request or stored identity. Raw point
records remain in `workload/stages.jsonl` (or the explicit `--work` path).
Each benchmark enrollment request also has its own request ID. GPU queue jobs
and enrollment-only pose/AdaFace calls carry that owner ID exactly. The terminal
`enrollment_requests` row is written after local registry save returns, so it
separates produced embeddings from committed embeddings. This is request-level
persistence, not per-image identity accuracy or cloud enrollment delivery.
The report shows phase counts, observed first-claim wait distributions and
unresolved jobs. Its bounded `zoom` includes selected job events; use `trace
report <trace-run> --start <seconds> --seconds <duration>` for another window.
Native SQL reads Perfetto, not these separate application records. Stage-writer
loss, missing events and capture boundaries prevent complete lineage claims.
These diagnostic observers add work. Two matched job-observer on/off screens
showed small, mixed effects rather than a repeatable throughput penalty. The
first changed raw normal/busy/overload FPS about **+1.14% / -1.60% / -1.46%**.
The repeat changed normal/enrollment/busy/overload/recovery about
**-0.62% / -0.98% / -0.03% / +2.14% / -2.51%**. Both controls used the same
scenario within each pair and had zero benchmark trace drops; the repeat added
3,979 application stage rows (about 2.4 MB JSONL) while its Perfetto file grew
by about 0.56 MB. The repeat also completed more enrollment work with links on
(60 embeddings versus 48), so its FPS deltas are not an isolated observer-cost
estimate. The effect is not a correction factor. Use `--no-job-links`
only for matched observer-cost controls; normal launched diagnostic traces keep
job/output lineage enabled. Use untraced comparisons for capacity and changes.

`output_lineage` checks loopback viewer receipt and sampled preview/recording
IPC publication against model dispatch using exact slot, source-frame index
and capture timestamp. Unlinked rows remain unknown. Loopback receipt is not
external display; recording IPC publication is not completed encoder/disk work.
`output_delivery` separately reads the recorder's existing timing rows. Its
`completed_recorded_*` fields also require the existing `recording.complete`
sentinel written after the writer drains and media handles close. This proves
completed-session membership, not a per-frame fsync timestamp. Recorder delivery
and placeholder counts remain separate. Older captures with
no source timestamp cannot acquire the links retroactively. Passive tracing
of existing services does not install application job observers. Original
timestamps retain integer nanoseconds; clock-anchor uncertainty and observer
timing are separate from timestamp precision.

The first [job-lineage screen](receipts/job-lineage-tracing-20261013.json)
qualified the event/zoom path on a collected Jetson capture: all observed
loopback receipts and sampled IPC writes had exact source-frame joins. It also
exposed multi-second deferred PAD queue waits in busy/overload. This measured
wait is not a proved I/O, GPU or scheduler cause. Enrollment completed 48 of
60 requested images within the short screen, so this is not workload acceptance.
The matched observer-control screen above measured its incremental diagnostic cost.
A second short screen qualified enrollment ownership: all 15 observed GPU requests
had exact owning request IDs, and local terminal rows distinguished produced from
registry-committed embeddings. Both recorder sessions in that screen were sealed;
none were unsealed.

The [wait/I/O and stack qualification](receipts/wait-io-stack-tracing-20261013.json)
used passive live-service traces. A 10-second native I/O capture retained 85,037
syscall intervals with no Perfetto loss. Long `ppoll` and `futex` intervals were
visible, including in engine threads, but remain sleep/contention evidence rather
than a proved disk, lock or driver cause. An 8-second engine-targeted stack capture
retained 1,039 samples. Its CPU samples reached OpenCV YUV conversion/resize and
its switch-out samples reached futex/condition waits. The default text keeps a
bounded callchain summary; full callsite IDs and native SQL remain available.
The same qualification includes a 5-second memory-detail capture with 702 PSS
samples. The engine's sampled peak in that window was about 2.24 GB RSS versus
1.21 GB PSS, demonstrating why shared RSS is not exclusive ownership. These
paths support targeted follow-up without adding another collector.

Text zoom also links recorded CUDA launch flows to wrapped production calls.
It requires the same caller PID/TID, complete API enclosure within the call,
verified boot identity and the saved clock-anchor margin. This enclosure is a
derived call relationship; the API-to-GPU flow is recorded. Detector and pose
rows carry their dispatch context. Pose input links use the actual selected
camera indices or a verified view of the shared camera tensor; enrollment-only
pose has no camera input IDs. Mixed pose keeps its full model item count.
Unknown mappings remain null, and camera input context is not an enrollment job
ID or a sensor-exposure timestamp. Truncated windows cannot establish all links.

The default zoom covers 100 ms around a p95 overload camera call; the largest
outliers are listed separately. `--start <seconds> --seconds 0.033` selects a
different window. `diagnosis.json` retains full rankings and phase details;
`timeline.jsonl` retains sparse 100 ms totals and original sampled counters;
`detail.json` retains original events for the chosen window. Use native
Perfetto/SQL for deeper reads. Add `report --html` for the human graph. Text,
joins and graphs run offline and add no Jetson collection work. Shared readers
serve text and human views. Recorded CUDA span time is a union of intervals, not a sum of concurrent
streams. Graph envelopes can include internal gaps or host work. Span coverage
is not SM utilization or proof of full-device idle time.

Choose evidence by the question, not one universal polling rate:

| Question | Evidence | Timing |
| --- | --- | --- |
| What used or waited for CPU? | Whole-device scheduling/wakeups, process/thread epochs | Every recorded event; drain period is not sampling |
| Which GPU operation ran or blocked its caller? | CUDA APIs, graph envelopes, other kernels/copies and recorded links; `--gpu-nodes` for graph internals | Every recorded event; diagnostic cost |
| Is model execution or completion wait costly? | Compute `run --gpu-timing` | Sampled detector/pose CUDA event timing; not all GPU work |
| Did protection or clock selection change? | OC1/2/3 latched counts; GPU selected min/max and observed frequency | 10 Hz, with read-start/end bounds |
| Did load, power or temperature change? | GPU load; INA module power, CPU/EMC clocks and temperature | Load at 10 Hz; other counters at 1 Hz |
| What holds memory? | Process RSS; optional `--detail memory` PSS | 1 Hz samples, not exact allocation peaks |
| Which syscall or stack can explain a wait? | `--detail io` or targeted `--detail stacks --pid` | Recorded syscall events or sampled stacks; preserve limits |

Keep the raw capture. Faster polling cannot replace event evidence, prove a wait
cause or give exact physical memory ownership. The installed Perfetto version
already uses [compact scheduling encoding](https://perfetto.dev/docs/reference/trace-config-proto#ftraceconfig.compactschedconfig)
by default; a duplicate encoder or custom kernel collector adds no established
benefit. Prefer native sources and offline analysis before adding collector code.

Use `--detail` only for the evidence needed:

```powershell
.\dev.ps1 jetson benchmark trace record --seconds 15 --detail memory io --output jetson/benchmark/output/system-io
.\dev.ps1 jetson benchmark trace record --seconds 10 --detail stacks --pid 1234 --output jetson/benchmark/output/system-waits
```

`memory` adds one-second proportional resident memory (PSS), including shared
page attribution. It is sampled usage, not exact peaks or exclusive ownership.
`io` adds selected read/write, socket, polling, synchronization and device calls,
plus block and network events. Syscall wall time can include sleep; packet and
block events do not establish application byte ownership. Their original fields
remain queryable in the native trace. `inspect --events` includes the selected
syscall intervals beside CPU and scheduler states, with a separate row budget
and truncation notice. The I/O export also retains raw events.

`stacks` targets an existing process: 49 Hz CPU sampling and every eighth
switch-out of its threads present at capture start. New threads still get CPU
samples, but are outside that switch-out filter. Inspect shows sample counts,
partial unwinds and caller chains. Join switch-out samples to thread states to
separate sleep from preemption. Stack samples are not wait durations; symbols
and unwinding can be incomplete. Whole-device scheduling remains recorded.
These details add observer cost; use them for diagnosis, not capacity claims.
Use either built-in detail or a native config. Missing requested evidence and
lost events prevent a complete capture claim.

When native stacks cannot name Python functions, use the same command with
`--detail python --pid <live-Python-PID>`. Install the optional ARM64 profiler
once on the Jetson with `python -m pip install --prefix "$HOME/.local"
--only-binary=:all: py-spy==0.4.2`. [py-spy](https://github.com/benfred/py-spy)
reads one selected process at 49 Hz without pausing it; default traces do not
launch it. The diagnostic reader uses sudo, does not collect locals and stops
only its own process group. Production service identity and scheduling stay unchanged.

The laptop report shows bounded project callers, their leaf functions and all
leaf functions separately, with truncation and read-error counts. Classification
uses the captured source root; framework and out-of-project observations remain
visible. `python.speedscope.json` and `python-collector.log` retain the wider view.
These are stack observations, not CPU percentages or exact call durations.
Nonblocking reads can be inconsistent; Speedscope does not retain individual
source timestamps and its thread labels can be pthread IDs rather than native
TIDs. Do not join them to scheduler intervals or invent a Python call timeline.

The October 13 read-only attendance-query capture retained 3,612 Python stack
observations with zero reported read errors and zero Perfetto errors. It exposed
day-manifest loading, JSON decoding and path handling in a 30.09-second request.
The Python collector used 8.49% of one core over that capture. This is measured
collector CPU, not total timing perturbation or an FPS correction. Live query
durations varied between runs; they do not isolate observer overhead. The normal
collector remains unchanged, and analysis runs on the laptop. See the existing
[worker-harness receipt](receipts/whole-jetson-agent-harness-20261013.json).

CUDA evidence is explicit because it adds diagnostic cost:

```powershell
.\dev.ps1 jetson benchmark trace record --gpu --output jetson/benchmark/output/system-gpu-check -- .venv/bin/python -m jetson.benchmark run --phase-seconds 1 --warmup-seconds 1 --allow-oc3-fallback --output jetson/benchmark/output/system-gpu-check/workload
```

Use `--gpu` first: it records each CUDA graph as one execution envelope and
keeps kernels/copies outside graphs. All launch links, API spans and allocation
lifetimes remain available. Use `--gpu-nodes` instead to record graph internals.
A graph envelope does not reveal internal idle gaps, node copies or host work.
Neither mode measures SM utilization.

Both paths need a launched command and end when that command exits;
do not combine it with `--seconds`. It uses the pinned open
`perfetto-gpu-compute-injection` producer recorded in
`jetson/benchmark/perfetto_cuda_producer.json`. Install or verify the exact
qualified binary with `bash jetson/benchmark/install_perfetto_cuda.sh`.
That installer accepts the qualified installed bytes immediately; rebuilding
needs Rust/Cargo and refuses a binary whose hash differs from the qualified
manifest.

Perfetto owns scheduling, wakeups, process lifetime, CPU frequency/idle and
one-second memory counters. Ordinary sysfs readers collect GPU load every 100 ms
and selected/observed GPU clocks plus OC1/2/3 counters every 100 ms. INA power,
CPU/EMC clocks and temperature remain once per second. CUDA mode adds graph
envelopes or individual nodes, other kernels/copies, runtime/driver API
intervals, streams/contexts, recorded launch-to-GPU
flows and logical CUDA allocation/free events to the same Perfetto clock.
Runtime/driver callbacks are enabled across their full domains. Graph launches
and synchronization calls belong in the default API categories. Native categories
control displayed detail; a custom config can enable `cuda_runtime.debug` and
`cuda_driver.debug` to expose queries and other normally hidden APIs.
Keep `system.pftrace` for the native viewer; `system.sqlite` supports bounded
offline reads on the laptop. The SQLite export omits duplicate typed ftrace
fields; the original trace keeps them.

The default CPU/sysfs trace is the low-overhead first diagnostic. On the same
10-second normal/busy/overload scenario and service settings, its measured
processed-FPS deltas versus the untraced control were about **-0.69% / -2.09% /
-3.43%**, with no Perfetto loss rows. This is one screen, not a fixed overhead guarantee. Do not correct FPS from these measurements.
Collect verifies laptop copies before releasing duplicate collector trace/export
files and known synthetic-workload media/time rows. It retains device summaries
and does not infer that an arbitrary launched program's media/JSONL are disposable.

The default read shows busy processes, core time, runnable delay and sampled
memory. Select a PID for its thread states and recorded wakers. Select a time
window to zoom. All queries clip intervals to that window; PID reuse stays
distinct through Perfetto's process IDs. Deep GPU data needs no inferred
cross-profiler offset because CPU and GPU evidence share one Perfetto trace.
`query` returns original SQLite columns with a row limit and a truncation flag.
The limit bounds output, not query cost. Some exported views require native
Trace Processor functions; use that tool on the original `.pftrace` for those.

To link a compute call to scheduling, use `trace inspect <trace-run> --work
<compute-run>`. New stage rows record caller PID/TID and a call ID; saved
monotonic anchors align them with Perfetto. Inspect shows the longest overlapping
calls and their caller states. IDs describe calls, not source frames or complete
output lineage. Older rows without IDs, trace drops and clock anchor bounds remain
explicit. A sampled interval is not all work; GPU ownership needs recorded flows.
New runs also save the device boot ID: different boots cannot share a monotonic
timeline. Older pairs report unverified boot identity instead of implying proof.

For a targeted kernel diagnosis, `record --config <file>` accepts a native
Perfetto config and saves its exact contents. A custom deep-GPU config must keep
`gpu.renderstages.nv` and `gpu.track_event`; add signals instead of adding a
new collector.

These are **diagnostic measurements**, not normal capacity FPS. Launched-command
deep GPU traces are deliberately observer-heavy. Matched screens show material cost; exact runs, completed-frame counts and
comparison limits belong in the [tracing receipt](receipts/system-tracing-20261012.json). Do not correct those numbers
or use a deep trace as capacity evidence. NVIDIA CUPTI tracing on Tegra requires
root/sudo, so the harness runs only the diagnostic child privileged while
targeting the installed `jetsonnum` user manager for service policy. This is
not normal application identity.

CUDA capture uses the installed Perfetto v58.2 `TRACE_BUFFER_V2` setting. Its
older V1 streaming buffer lost three packet sequences in the October 13 screen;
the same seven-phase V2 screen had zero Perfetto/CUPTI loss. Tool version and the
native config are saved per run. See [timeline qualification](receipts/system-trace-timeline-20261013.json).
CUDA activity arrives in batches. An explicit one-second flush keeps new
records moving; full timestamp sorting prevents the importer from dropping
delayed packets outside its streaming window. Native queries also use full
sorting. This happens after measurement; it can use more importer memory.
The producer keeps the original GPU bounds instead of clamping overlaps.

The [October 13 graph-tracing comparison](receipts/gpu-graph-tracing-20261013.json)
retained all 3,992 graph launch links with zero Perfetto/CUPTI loss. It reduced
GPU intervals from 798,802 to 81,944. A final public-command comparison against
a matched untraced control measured FPS changes of **-1.62% / -4.92% / -9.39%**
in normal/busy/overload. These are short-screen observations, not a constant
correction factor. Kernel detail remains more expensive.

Use this workflow: untraced compute run for capacity; low-cost system trace for
CPU/process/clock questions; `--gpu` for CUDA execution and waits;
`--gpu-nodes` only when graph internals matter. Make a change from diagnostic
evidence, then compare untraced runs to judge its value. Compare source, models,
settings, clocks and delivered work. Saved CPU load includes different amounts
of completed work and is not isolated profiler CPU cost. Never subtract trace
overhead from FPS or treat a profiler-created stall as a production bottleneck.

Capture completeness is separate from workload completion. Phase FPS must retain
GPU clock steps and OC counters: a protection fallback changes capacity, so it
cannot establish collector overhead against a run at different clocks.

The accepted full-detail qualification had zero Perfetto loss rows and CUPTI
`dropped_records=0 query_errors=0`, while retaining 417,867 GPU slices, 3,493
copy slices, 42,212 causal flows and logical allocation/free events. The
producer uses a 32 MiB Perfetto shared-memory staging hint and the deep trace
uses a 256 MiB central ring; these solve different loss points. Every closed
trace rechecks Perfetto and CUPTI loss counters and recorded producer warnings.
`complete` describes capture closure and these checks; it does not prove that
every requested application task, GPU process or data source was covered.

Memory samples can miss physical peaks and shared pages overlap. CUDA logical
allocation lifetimes are not RSS/PSS. GPU/API intervals can overlap and must not
be added. A recorded flow links operations; mere time overlap does not. Signed API-to-GPU
time differences can be negative when GPU work starts before the API returns;
these differences are not isolated queue delay. Sleep
state and a waker do not by themselves identify a lock or driver cause. Kernel
stacks and exact physical memory ownership remain targeted follow-ups when a
specific question needs them.

Known limits are physical-exposure-to-output lineage, deferred-job lifecycle in
ordinary uninstrumented services, per-image enrollment correctness/cloud
transport, per-frame recorder fsync completion, partial native/Python symbols
and exact application byte ownership for every packet/block event. The diagnostic
job/output, wait/I/O, stack, bounded zoom and raw-query paths are qualified on
real Jetson captures with capture-loss checks and measured observer cost. Extend
the existing collector only when a concrete diagnosis needs one of the remaining
limits rather than inferring around it.
Keep raw traces, clock origin, missing fields and observer cost beside
the compact results; time overlap alone does not establish cause.

The worker harness is qualified against these finish conditions. They remain the
review checklist for future changes; a graph or a single trace is never enough:

| Worker question | Required answer |
| --- | --- |
| What work did the device actually deliver? | Per-camera processing, recording and viewer delivery; losses, queue age and frame age; declared synthetic replacements and omissions |
| Which resource costs time? | Phase-scoped process/thread CPU, runnable/sleep intervals, CUDA execution/copies/APIs and recorded links; overlapping time kept separate |
| Which work owns that cost or wait? | Caller/dispatch/frame or job IDs through submission, execution and publication; distinguish recorded ownership from inferred enclosure |
| Is it queued, executing, blocked or finished? | Job lifecycle times, resource waits and terminal outcomes; unresolved causes must have a useful targeted query/capture path |
| Did protection or device conditions change? | Hardware OC counts, software clock selection, observed clocks, module power and temperature with their observation bounds |
| Does memory or I/O explain the delay? | RSS/PSS and logical allocations; syscall/backpressure evidence and targeted stacks; shared ownership and missing symbols explicit |
| Can another agent reproduce and trust the answer? | Raw evidence, source/settings/model provenance, one clock, loss checks, completed-work checks and observer cost; matched capacity comparison |
| Can an agent use it without a graph or a data dump? | Compact default diagnosis, bounded text zoom and raw SQL; one reader per evidence path; analysis off the Jetson |

The current worker workflow is: use the compact report for normal questions,
bounded event/job zoom for the selected interval, targeted native I/O/stacks for
an unexplained wait, and read-only SQL for deeper source evidence. Power observations now
separate hardware protection from software clock response; they do not prove
the peak electrical waveform. A custom collector or kernel change must provide
missing evidence or lower measured cost; it is not an upgrade by itself.

This is intentionally worker-first. `benchmark trace report` is the normal agent
interface for one device/run and keeps uncertainty, truncation, missing work and
capture loss beside the answer. `benchmark compare` is the manager layer for a
candidate versus a reference: it checks scenario/workload comparability before
reporting deltas instead of aggregating incomparable runs. HTML remains a
secondary human view; neither manager operation replaces the raw trace, saved
workload evidence or bounded worker readers. The October 13
[agent-harness closeout](receipts/whole-jetson-agent-harness-20261013.json)
maps these finish conditions to qualified Jetson captures and verification.

If the wrapper is killed before cleanup, `result.json` retains its collector
PID and original kernel settings. Stop that Perfetto PID with `sudo kill -TERM`,
then restore the saved settings before another trace. Normal completion restores
the kernel buffer size, clock and tracing state.

```bash
df -h /
du -sh pipeline/production/recording/data
```

## Health

Start with:

```powershell
.\dev.ps1 jetson health
```

A healthy production runtime means more than systemd saying `active`. The check covers current engine IPC, camera freshness/throughput, required accelerated runtimes, recorder attachment, telemetry freshness, and service state.

For exact live state:

```powershell
.\dev.ps1 jetson exec "cat /dev/shm/smartcampus/status.json"
```

For a deeper resource snapshot:

```powershell
.\dev.ps1 jetson diagnose
```

Telemetry history lives at `~/.local/state/smartcampus/telemetry/engine-health.jsonl`. It is health data only, not a second event or identity store.

## Runtime and hardware boundary

`jetson/runtime-contract.json` defines the qualified Jetson software boundary. Do not repair a mismatch by installing arbitrary PyPI OpenCV, ONNX Runtime, CUDA, or TensorRT packages. The Jetson relies on platform-specific NVIDIA components.

The root `pyproject.toml` prototype extra describes laptop development packages; it is not the Jetson package lock. The runtime contract owns the installed Jetson versions. A 2026-10-07 read-only package check matched that contract, including Python 3.10.12, Ultralytics 8.4.173, NumPy 1.26.4, OpenCV 4.8.0, PyTorch 2.8.0, TensorRT 10.3.0 and ONNX Runtime 1.24.0.

Performance clocks and power handling are owned by the runtime performance helper and service setup. Diagnose them with `jetson diagnose`; do not duplicate clock values into new startup scripts.

The deployed Orin Nano runs L4T 36.5.2 with the **25W Super** configuration.
Production selects **816 MHz GPU, 1728 MHz CPU and 3199 MHz memory** through
its reversible performance helper. A current-pipeline clock sweep on October 10
qualified the higher CPU cap with three matched complete seven-phase runs. All
1728 MHz runs completed coverage and enrollment, restored services, recorded
zero writer drops, and held OC3 unchanged. Their busy rates were 26.30/26.20/26.19
FPS per camera and overload rates were 18.88/18.98/18.80, versus 24.89/17.77 at the
matched 1574.4 MHz control. The 918 MHz GPU profile did not earn promotion:
918/1497.6 raised OC3 and fell back, 918/1420.8 was stable but slower, and the
816-918 adaptive screen remained at 816 throughout the measured workload. The
helper still checks the active
frequency table and retains power, temperature and overcurrent protection. An
OC3 event at the selected 816 MHz production profile steps the GPU down to
612 MHz while leaving NVIDIA's electrical protection in control. After a quiet
cooldown, recovery to 816 MHz requires an unchanged OC3 counter plus power and
temperature margin; repeated events extend the cooldown. Higher turbo/adaptive
profiles use the same bounded step-down/recovery policy. Do not raise or disable
the hardware OC limits. Inspect actual clocks and the OC3 counter during a run.

OC1 is under-voltage, OC2 is average overcurrent and OC3 is instantaneous
overcurrent. These are hardware protection signals; a count increase alone
does not prove damage. NVIDIA's hardware throttle normally recovers shortly.
Our software lease adds a separate clock reduction and a 30-second initial
cooldown, increasing to 300 seconds after repeated events. Keep these two
responses separate when measuring their cost. The current profile already
steps down and recovers automatically. A faster retry or higher clock needs
matched work/latency and event-rate evidence; average power below the limit
does not prove that there was no brief spike.

New system captures record latched OC counters and selected/observed GPU clocks
at 10 Hz without increasing slow I2C power polling. `power_transitions` in the
text report gives observation brackets and distinguishes counter resets from
increases. It does not claim electrical spike time, amplitude or duration. Old
rows without a read-end timestamp have an unknown upper bound. Read-only
inspection on October 13 found the 25W profile, enabled OC1/2/3 protection and
5064 mA VDD_IN average/instantaneous limits. `board_power_w` is the existing
field name for the sensor's **module VDD_IN power**, not whole-board or adapter
input power. The sensor/sysfs path can miss much shorter hardware-detected
spikes. See [NVIDIA's power guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html#overcurrent-event-status)
and [NVIDIA's transient explanation](https://forums.developer.nvidia.com/t/oc3-raised-at-current-lower-than-critical/321989).

The older pre-TrackTrack/Passage-isolation CPU sweep selected 1574.4 MHz because
1651.2 and 1728 MHz had poor marginal return and could raise OC3 in that older,
more CPU-heavy pipeline. Re-measuring the current workload changed that result.
The current 1651.2 MHz full run improved loaded FPS but raised OC3 during
enrollment-only and temporarily forced the GPU to 612 MHz, while the three 1728
MHz qualification runs did not raise OC3 and produced a repeatable roughly
5.4% busy and 6.3% overload gain over the current matched 1574.4 MHz control.
Keep the qualified 816 MHz GPU profile and bounded automatic fallback/recovery;
do not raise or disable electrical limits. The matched run names, OC3 counters,
power/thermal peaks, and rejected GPU screens are preserved in
[the current clock-sweep receipt](receipts/clock-sweep-current-20261010.json).

The October 14 post-optimization re-check also rejects making 612 MHz the
normal operating point. On the deterministic current workload, 612 MHz saved
only about 0.28 W in busy and 0.43 W in overload versus 816 MHz, while busy
processed throughput fell about 5.6% and overload about 8.9%. Visible
capture-miss plus scheduler-replacement counts rose from 33 to 127 in busy and
386 to 507 in overload. Both runs completed the same 176 enrollment images
with zero recorder drops and held OC3 flat during busy/overload, so the loaded
comparison is not explained by different enrollment work or a protection
event. Keep 816 MHz; see
[the balanced-profile re-check](receipts/gpu-balanced-recheck-rejected-20261014.json).

The qualified user systemd manager exposes only the `memory` and `pids` cgroup
controllers. `CPUQuota`, `CPUWeight`, and `IOWeight` are therefore not installed
on SmartCampus user units: systemd accepts those properties but cannot create
the corresponding kernel controller files on this image. The recorder's real
contention policy is `SCHED_IDLE`, nice 19 and idle I/O scheduling; remote,
terminal and telemetry use their installed nice levels. Memory and task limits
remain cgroup-enforced. Verify controller delegation before adding cgroup CPU or
I/O policy instead of assuming a successful `systemctl show` value is active.

The October 6 package update installed the standard board firmware and lowered
the available clocks. On October 8, the matching installed **Super firmware
capsule**, Super platform selector and module-specific kernel DTB restored the
higher table through one online reboot. No USB host, OS downgrade or NVMe
reimage was needed. Changing `nvpmodel` alone had failed because it did not
replace the standard firmware. The earlier USB-only conclusion was incorrect.

The inspected payload preserved the early boot and memory configuration and
partition layout. Firmware moved from slot B to slot A; both slots report normal.
The temporary recovery service was removed. Keep the verified recovery copies in
ignored `.codex/clock-restore-20261008` on laptop and device. Exact procedure,
payload hash and measured clocks: [recovery receipt](receipts/clock-restored-20261008.json).
Use that evidence for this module and release; inspect a new release before
repeating firmware work. Preserve the Super board selector during future updates.

The historical [612 MHz run](benchmark/output/clock-baseline-612-20261008/report.html)
measured 18.75/12.52/7.19 processed FPS per camera in normal/busy/overload.
It describes the reduced-clock configuration. Compare the unchanged full workload
at restored clocks before selecting runtime settings or claiming capacity.

For hardware-specific checks:

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config pipeline/production/config.json
```

## Models and enrollment

Production model paths come from the selected config. Compatible names and thresholds can change there. Device TensorRT artifacts are build products, rebuilt when their manifests are stale.

Guided enrollment uses the engine's resident pose model and AdaFace queue. Live AdaFace stays capped at B2; enrollment may use B3/B4 only when measured deadline admission says the batch fits. Earlier 612 MHz timing evidence is in `jetson/receipts/adaface-batching-20261007.json`; it does not describe the selected 816 MHz profile.

After detector inference completes, camera-only pose CUDA-graph work is launched immediately from the detections-ready callback, before same-frame TrackTrack CPU association. The existing pose worker still owns completion and decoding, and both paths join before recognition or publication. This keeps one-frame freshness while moving the GPU launch off the worker handoff; enrollment retains its mixed-input worker preparation. `batch_model_overlap_ms` and the benchmark's `pose_prelaunch` stage keep the overlap visible.

Do not add a new live model owner to solve an enrollment problem.

## Validation

### Compute benchmark

The current accepted full measurement is
`benchmark/output/native-yuyv-fixed-candidate-full-20261014`: 20 seconds of
warmup and seven 30-second phases with the minimal display session, current
service policy and deterministic enrollment demand (21 requests / 176 images).
Normal / busy / overload reached about 29.94 / 29.35 / 23.27 processed FPS per
camera. All 176 scheduled enrollment images completed; 1,381 recording pairs
were written with zero recorder drops and all eight sessions sealed. Busy /
overload event recording reached about 14.73 / 14.80 FPS against the 15 FPS
target. The matched deterministic control
`native-yuyv-fixed-control-20261014` reached 30.02 / 29.38 / 23.13 FPS and
wrote 1,380 pairs with the same enrollment and recording completeness.

The difference is narrow and exact: Camera B's qualified raw-YUYV detector
preparation converts only the pixels that survive the 3:1 mapping. Busy /
overload preparation fell from about 6.07 / 5.66 to 1.64 / 1.63 ms. Busy
processing was flat (-0.12%); overload improved about 0.62%. Overload visible
capture-miss plus scheduler-replacement counts fell 399 -> 386, and Camera B
frame-age mean/p95 fell about 32.0/59.4 -> 25.0/54.8 ms. The detector canvas
remains byte-exact and all unsupported/non-contiguous cases retain the OpenCV
fallback. The one-pair recording difference is not presented as an improvement;
zero drops and sealed sessions are the acceptance requirement here. The
candidate observed one OC3 event during enrollment-only and the existing safety
policy briefly selected 612 MHz, but busy/overload were measured at the same
816 MHz as the control with a stable OC3 count. An earlier `full3` run retained
the roughly 1.6 ms preparation cost and completed safely, but a new OC3 event
triggered the runtime fallback and only 168 enrollment images were
started/completed, so its FPS is excluded from causal performance evidence.
That under-requested run also motivated exposing enrollment request/image
throughput directly in the benchmark summary/comparison.

A second matched A/B pinned both runs to the 612 MHz balanced GPU profile and
completed the same deterministic 21-request / 176-image workload without an
OC3 transition. Camera B preparation again fell from about 5.04 / 5.31 to
1.56 / 1.63 ms in busy / overload. Busy throughput moved 27.47 -> 27.71 FPS
(+0.89%); overload was effectively flat at 21.15 -> 21.20 FPS (+0.20%).
Camera B overload frame-age mean/p95 improved 31.3/61.3 -> 20.6/58.1 ms,
visible busy losses fell 144 -> 127, overload losses were essentially flat
510 -> 507, recognition evictions remained zero and both runs had zero
recording drops. Recovery loss counters moved the other direction and are not
used for the claim. This stable-clock repeat strengthens the conclusion that
the helper is an exact CPU-work/freshness improvement, not a clock or OC3
artifact and not a large whole-appliance FPS optimization.

[Camera B direct conversion evidence](receipts/outside-native-yuyv-detector-direct-accepted-20261014.json),
[detector preparation evidence](receipts/detector-warp-accepted-20261013.json),
[pose evidence](receipts/pose-prelaunch-accepted-20261013.json), and
[recorder evidence](receipts/recorder-prerequest-accepted-20261013.json) retain
the matched decisions. **30 FPS is a goal, not a deployment gate.**
Compare the same inputs, clocks and measurement method before claiming a
production gain; short or profiled runs are diagnostics.

Camera A hardware MJPEG decode is now closed by semantic evidence: the installed
hardware path saves substantial CPU but changes production detector/pose results,
so software `jpegdec` remains selected. The next matching questions are remaining
detector host/GPU input work, recognition queue age under dense load, occasional
exposure CPU bursts, and then remote/UI/OS residual costs. Recorder
source-pair/request work is already reduced without moving its anchored periodic
deadline; software encoder pressure remains real, but prior hardware/VIC,
I420/GStreamer, priority and quality-preserving codec alternatives did not earn
their tradeoffs. An Oct 14 MPEG-4 slice-threading screen also rejected
`-threads 2/4`: wall time fell, but total encoder CPU increased and decoded
quality moved slightly backward at the same Q3 setting. Keep one encoder thread;
do not trade extra CPU or pixel quality for lower pipe latency. Evidence:
[recorder-mpeg4-threading-rejected-20261014.json](receipts/recorder-mpeg4-threading-rejected-20261014.json).
Keep profiler FPS separate from capacity and require materially new evidence
before reopening those branches.
[Overdue PAD B2 evidence](receipts/pad-overdue-b2-accepted-20261014.json) keeps
the existing MiniFAS model/crops/thresholds and changes only forced-service batch
width when two PAD faces are already waiting. In the deterministic overload
phase it completed 82 PAD tracks versus 52 in reference and reduced oldest queue
mean/p95 from about 5.42/8.48 s to 4.26/6.99 s, while processed throughput moved
23.27 -> 23.19 FPS/camera, visible losses stayed effectively flat and recording
drops stayed zero. Keep it as a freshness improvement, not an FPS claim. A more
complex async MiniFAS prelaunch did overlap about 2.9 ms per firing but restored
the worse long-tail backlog; it is rejected and removed. Evidence:
[PAD prelaunch rejection](receipts/pad-prelaunch-rejected-20261014.json).
[Dashboard manifest-reuse evidence](receipts/dashboard-manifest-reuse-accepted-20261014.json)
also removes a separate user-visible metadata cost: current-day refreshes now
reuse same-signature parsed recording manifests instead of reopening thousands
when only the live session changed. On the live Oct 14 store, catalog refresh
fell 1.27 -> 0.48 s and attendance fallback 0.95 -> 0.36 s without changing
returned evidence or cache invalidation semantics.
[Review evidence](receipts/appliance-compute-review-20261013.json) retains the
original host-wait measurements and bounded native zoom.

The compact CLI report includes the largest measured caller-CPU and wall costs
per call, their sample scope/counts, and service CPU including children. Nested
stages overlap; these costs are not an additive device budget. Workload omissions
and visible saturation losses are separate. Full source measurements stay saved.
Sampled `exposure_decision` trace rows retain the camera `slot_id` plus the
metering source, final control source, ROI count and close-face count. Post-call
context is collected only for sampled rows and after the timed interval, so a
large exposure tail can distinguish room/face metering from the controller's
final decision without another timed wrapper. The Oct 14 diagnostic showed why
that distinction matters: dense Camera A frames metered 20 close faces even
when the final controller source remained `scene`; see
[exposure attribution evidence](receipts/exposure-meter-attribution-20261014.json).
The benchmark also traces Camera B's qualified raw-YUYV detector derivation as
`input_prepare_yuyv` separately from the BGR `input_prepare` stage, so CPU
work removed from native-camera preprocessing is visible even when scheduler
preemption stretches capture-thread wall time.

```powershell
.\dev.ps1 jetson benchmark run
.\dev.ps1 jetson benchmark collect <saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark compare <reference-run> <candidate-run>
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
```

For `run`, `video`, and `trace record`, a bare `--output <name>` is stored under
`jetson/benchmark/output/<name>`. An absolute path or a relative path with a
directory remains explicit. This keeps named runs compatible with
`benchmark collect <name>` and prevents generated runs from escaping the owner.

The runner pauses the pilot and restores its prior service state. It calls
`ProductionEngine.run()` with real capture/decode, selected models, recording,
enrollment, previews and local viewers. Moving texture replaces captured pixels.
Controlled detector/pose rows pass through production filtering and PAD outcomes
control downstream demand. Identities and recordings use isolated files.
This measures compute and completed work, not accuracy. Cloud transport,
classroom actuation, physical exposure-command I/O and engine systemd resource
controls are outside the run.

`benchmark/scenarios.json` selects the fixed workload. Counts are per camera.
Warmup uses the named normal phase, or the first phase when normal is absent.
Before this correction, short scenarios without quiet could warm up with busy
and carry event recording into the declared normal background phase. Retain those
runs, but check actual recorder mode before interpreting their normal-load costs.
Short runs check a candidate; unchanged full runs establish acceptance. Runs save
settings, source/model hashes, recording manifests, service state, stage counts
and resource samples. `workload_complete` means the requested benchmark work and
loss accounting completed. `coverage_complete` is stricter: it is false when
the run also observed camera-ring loss, capture-sequence misses or scheduler
replacement. Those losses remain capacity results, not hidden exclusions, and
matched saturation runs can still be compared when `workload_complete` is true.
`loaded_30fps_met` measures capacity; `compute_target_met` requires strict
coverage and the loaded rate target.
Recorder workload coverage uses the recorder's session-start monotonic timestamp.
Polling delay does not move that timestamp. Older runs estimate the transition
from session age and saved status age; `transition_basis` identifies that estimate.
The transition must stay within its bounded grace. Service CPU samples use the
installed service-user manager during privileged diagnostics and discard counter
decreases after a cgroup reset instead of reporting negative CPU.
Completed recorder manifests retain the bounded writer queue's capacity,
high-water mark and full-event count. Benchmark summaries keep older manifests
without those counters explicitly unknown, so zero recorded drops is never
silently treated as proof of unused queue headroom.
Those qualification fields are benchmark results, not shell status: a completed
short diagnostic exits successfully even when coverage is false; operational,
recovery and report failures still fail the command. Neither proves correct
names. Inspect unknown-track admission, queue age,
completed PAD/ID work and recording/client failures, not just crop counts.

The saved report shows stage wall/caller CPU/off-CPU costs and process CPU by
phase. Extra detector timing also exposes CUDA and host waits when requested.
These tables reuse saved measurements; rebuilding a report adds no device
sampling. Per-call stage costs are not a total CPU budget. Process means include
only observations retained in the top-20 sampler, so an omitted process is
unknown rather than idle. Off-CPU time includes blocking and scheduling; it does
not identify a driver, lock or GPU cause by itself.
Process tables now retain PID and available start-time identity. They do not
combine separate Python workers into one cost. Older samples without IDs still
group names; older samples without start times cannot resolve PID reuse.

Compare active work before comparing live and benchmark FPS. A camera can
dispatch 30 frames per second while low-light protection disables its inference.
Reports now show each camera's usable and disabled status samples; observed
disabled inference prevents a complete-work claim. Older runs without these
fields report unknown. One-second samples do not prove every individual frame.
Normal demand is four people and two eligible faces **per camera**, not per room.
Confirmed live identities request only sparse rechecks; random synthetic faces
usually remain unknown. These are different workloads even with similar visible
counts.

Capacity FPS now uses completed-frame counter changes between published status
snapshots inside each phase. Reports retain the frame count, observed seconds
and gaps at the phase edges. This is an observed interval, not an exact count
over the entire phase. Repeated reads of one snapshot do not add frames. Rolling
two-second FPS remains a diagnostic; it can mix work across phase boundaries.
Old runs without a usable counter interval use that rolling rate and identify
the fallback. Comparison identifies different FPS methods.

The CLI shows demand, FPS basis, recording rate and PAD/identity item counts for
each phase. Enrollment counts are images per repeated request, using the selected
retry interval. Model items can include enrollment and pending work from a prior
phase. The scenario preserves production queues at transitions; it does not reset
them to make each scene an isolated model test. Inspect the saved recognition and
client results before treating a throughput gain as more completed useful work.

The October 11 review corrected pose item counts for shared input tensors.
Earlier runs could count a multi-image pose batch as one image. Keep those runs
unchanged, but do not use their pose item totals as complete workload evidence.

Standard capacity runs sample stage intervals; counts remain complete and
model stages stay fully traced. Detailed tracing is diagnostic. A matched short
normal comparison measured 25.35 FPS/camera with detailed tracing and
27.59-27.62 with reduced event writes. See
[measurement cost](receipts/benchmark-measurement-cost-20261008.json).
Synthetic texture also changes encoding cost. Raw FPS includes these costs;
never subtract CPU measurements to invent corrected live FPS.

The October 14 [synthetic-enrollment generator cleanup](receipts/benchmark-enrollment-frame-reuse-accepted-20261014.json) removes a different source of harness self-interference. Guided-enrollment demand still submits the exact configured 21 requests / 176 images through production pose, AdaFace, admission and registry-save code, but the benchmark no longer allocates and fills a fresh random 384x640 image for every item while phases are running. Four seeded lane textures are allocated once and later batches use distinct C-contiguous rolling row views. The direct Jetson generator probe reduced that synthetic helper from about 2.28 s to about 54 ms thread CPU over the default schedule, using 5.625 MiB of reusable memory. The full seven-phase validation completed all 176 images, sealed all eight recording sessions, restored services and kept capacity losses visible. Treat this as a **measurement-method improvement**: runs before and after it are not matched production-throughput comparisons, and no FPS delta may be attributed to production code from this change.

The [October 11 polling check](receipts/polling-cost-20261011.json) changed only
the process-counter reader in matched full runs. One binary read per PID
reduced one-second status-sampler CPU from about 77 to 51 ms overall. Normal/
busy/overload rates were 29.70/24.33/15.36 before and 29.65/24.42/15.73 after.
Both runs still lost source frames; event recording remained below 15 FPS.
This proves cheaper measurement, not a repeatable production FPS gain.
Comparison output includes sampler CPU deltas and identifies this helper as
measurement code. The October 14
[process-census cleanup](receipts/benchmark-proc-snapshot-accepted-20261014.json)
keeps that same one-second all-process census and PID/start-time/PPID fields but
reads each short `/proc/<pid>/stat` record with `os.open`/`os.read` instead of
constructing a Python file object per PID. On about 282 live processes, the
process snapshot fell from roughly 7.91 to 6.49 ms thread CPU and a faithful
complete slow-sampler probe fell from 16.44 to 14.75 ms. This is observer work
removal only; sampling cadence and evidence are unchanged and no production FPS
gain is claimed. Shared recording/preview readers also omit an unnecessary
existence check; a separate leaf probe saved about 3 microseconds per poll.
Temperature polling reads only the CPU/GPU temperatures it returns; it still
discovers all zones and reads every OC3 counter each call. The same receipt
records 1.55 to 1.03 ms CPU per call on the device. Sensor values are not cached.
Memory sampling also reads PyTorch allocator statistics once per sample instead
of calling four convenience helpers that each rebuild the same mapping. An
isolated Jetson check measured about 0.92 to 0.18 ms thread CPU per memory
sample. The [matched runtime-sampler check](receipts/runtime-sampler-cleanup-20261012.json)
then reduced benchmark sampler thread CPU from 2.14 to 1.38/1.40 ms per 100 ms
sample. Busy processed rate repeated at 26.48/26.26 FPS per camera versus 25.53
for the matched control; overload improvement was smaller and variable. The
current/peak allocated and reserved counters remain fresh. Never subtract
sampler cost from FPS.

GPU timing requests are saved in the measurement method, so comparison reports
distinguish extra CUDA events from normal capacity tracing. `--gpu-timing` is a
diagnostic: sampled detector and pose calls report CUDA input wait, execution and
stream-completion wait. Detector samples also retain caller-thread CPU/off-CPU
time, Linux run-queue delay/context switches and the detailed
preprocess/inference/postprocess boundaries. Pose samples reuse the runner's
existing preprocess/inference/postprocess timings. Standard capacity runs do not
collect these CUDA events. The [host-wait follow-up](receipts/detector-host-wait-detail-20261012.json)
found overload sampled calls mostly off-CPU, but only about 1 ms was runnable
run-queue delay. The boundary-corrected follow-up measured about 17.9 ms
off-CPU against 1.7 ms runnable delay on the same GPU-timed calls. The required
CUDA completion wait accounted for about 6.0 ms off-CPU; preprocessing accounted
for about 6.0 ms off-CPU with about 0.8 ms run-queue delay. A temporary substep
trace found the load-dependent
preprocess wait across both frame uploads, channel reorder and normalization,
not one removable Python section. This localizes the delay to blocking around
the detector input/native CUDA path and rules out CPU run-queue starvation as
the main cause; it does not distinguish driver/library blocking from every host
lock or GIL reacquisition. Do not label the remainder GPU idle or pure CPU work.
The scheduler-detail marker measured about 43 microseconds versus 1.7
microseconds for the normal marker: roughly 0.37 ms extra on a sampled detector
call before the already-existing CUDA-event cost. Never subtract this cost from
FPS. The [pose GPU follow-up](receipts/pose-gpu-attribution-20261012.json)
found overload pose samples dominated by about 6.49 ms of CUDA execution and
6.43 ms of stream-completion wait, with only about 1.72 ms caller CPU and 0.06 ms
runnable delay. A narrower B2 pose engine did not reduce B2 GPU execution, and
detector/pose source weights differ from the first block, so neither a second
live pose engine nor shared-backbone reuse is justified by current evidence.
A later [pinned-upload check](receipts/detector-pinned-upload-20261012.json)
provided direct device evidence for a smaller design than the rejected pool:
one detector-owned reusable pinned B2 buffer preserved the exact model input,
reduced isolated completed input conversion from 2.12 to 1.45 ms, and repeated
about a 2% overload FPS gain with 6-7% lower detector wall time. It adds no
cross-thread ownership, queue or setting.

Recorder application-I/O timing is also explicit and diagnostic-only. Use
`--recorder-io-timing` only when encoder backpressure or durability I/O is the
question; normal capacity runs do not wrap recorder writes or `fsync`. The
[October 12 recorder attribution](receipts/recorder-io-attribution-20261012.json)
found 596 observed FFmpeg pipe writes with 4.65 s wall time but only 0.37 s
thread CPU. Busy / overload pipe writes spent about 2.31 / 1.47 s off-CPU in
their 10-second phases. `fsync` was smaller at about 0.27 / 0.23 s off-CPU.
This localizes event-recording stalls to software-encoder pipe backpressure; it
does not prove that parallel producer writes increase completed encoding.
Do not compare the observer run's FPS as capacity evidence.
The follow-up paired-feed trial kept every frame and waited for both encoders,
but both full candidate attempts stopped on the unchanged OC3 guard (167->168,
then 168->169) while the sequential full control completed with zero recording
drops. That correlation is not proof that the extra feed threads caused OC3,
but the candidate has no valid completed-work gain and remains rejected. Keep
the sequential paired writer unless materially new evidence justifies a retry.
The [current two-worker OpenCV screen](receipts/opencv-current-workers-20261011.json)
preserved pixels but did not improve busy/overload FPS. The original six-worker
setting remains. Do not repeat this tuning without new evidence.

Dense pose-face geometry now has one qualified native batching seam. The
[October 12 acceptance](receipts/native-pose-geometry-dense-acceptance-20261012.json)
keeps B1-B3 and every unsupported/custom calibration case on the original scalar
OpenCV path, but B4+ eligible tracks use one hash-addressed C++/OpenCV batch.
The Jetson parity probe matched scalar boxes, confidence, scores, source and
predicted landmarks, transforms and rejection reasons exactly on the tested
B1-B30 cases. In the fresh matched short screen, busy/overload completed rates
moved 27.01->28.73 / 18.61->22.09 FPS and overload `model_batch` caller CPU
moved 18.63->11.93 ms. The seven-phase candidate completed all 176 enrollment
requests, held OC3 at 169, restored services, and reached 27.87 / 21.62 FPS in
busy/overload. The full older reference is context, not the causal comparison.
The native library is warmed before camera processing; build/load failure falls
back to scalar geometry rather than changing recognition behavior. A follow-up
full run with the same batched recognition plumbing but native geometry disabled
reached only 26.78 / 19.11 FPS in busy/overload and 9.33 / 16.96 ms
`model_batch` caller CPU, so the simpler batching-only implementation does not
capture the retained native path's dense-scene gain.

Sampled intervals are timing evidence, not total calls or items. Reports keep
their sample counts and leave those totals unknown; fully traced model and
enrollment calls retain totals. Synthetic box/landmark layouts now cache fixed
geometry and apply the same moving offsets. This removes repeated Python work
from the harness without changing production or the selected scene demand.

The [usefulness check](receipts/benchmark-usefulness-20261009.json) measured
normal/busy/overload at 26.60/17.46/9.75 before this cache and
26.72/17.75/10.25 FPS per camera after it, using the same counter method.
Both full runs completed coverage and restored services. This one comparison
shows a harness improvement; it does not establish a production speed gain
or remove all measurement cost.

The later [matched tracing check](receipts/benchmark-faithfulness-20261008.json)
compared sampled intervals with no stage intervals across two repeats each.
Mean normal/busy/overload rates were 27.72/19.18/11.22 with sampled tracing and
28.09/19.86/11.25 without intervals. This did not explain the hard-scene deficit.
Keep sampled tracing; no permanent diagnostic mode was added. These 15-second
phases did not finish overload enrollment and are not full acceptance. Actual
face-model completion counts varied. Polling, counters, controlled rows and
synthetic encoding remained active; their total cost was not removed or inferred.

Device polling defaults to 100 ms; `--sample-ms 10` or `50` is available for
diagnosis. Resource plots retain actual timestamps and gaps. Stage calls support
1/10/50/100 ms zoom; this does not create 1 ms GPU utilization measurements.
Do not add overlapping wall times. Capture, unique source, prepared, processed,
recording-written and client-delivered rates describe different work.
Kernel-only GPU timing requires CUDA events or a device profiler.

The runner checks recording headroom before pausing services. Collection verifies
all files before releasing copied generated device evidence. It never deletes
real source sessions. Read collected reports on the laptop. Keep methods, source,
clocks and inputs matched when comparing runs. Receipts hold earlier setting
sweeps and rejected trials; selected production config remains authoritative.

### Video benchmark

```powershell
.\dev.ps1 jetson benchmark video
.\dev.ps1 jetson benchmark video --case crowd-occlusion
.\dev.ps1 jetson benchmark collect <saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
```

The command reads `benchmark/data/real-recordings-20261008.json`, verifies source
hashes, and calls existing production replay for each inclusive window.
It preserves source cadence and A/B skew, uses real model outputs, and restores
the pilot. No second inference loop or copied videos are added. JSON reports
and per-pair observations stay under benchmark output. Compute recovery also
restores an interrupted video run.

The selection contains five windows and 710 pairs at 960x540 and 2 or 15 FPS.
Original sessions remain with recording. Replay omits live capture queues,
exposure, previews, recording and attendance writes. Its throughput is not
full-device capacity. Use Passage review for defensible crossing labels;
replay calls the selected Passage runtime through the same observation application
as the live worker. It processes saved pairs in order without live queue drops.
Each window starts with empty history; pending evidence at its end stays pending.
Existing source-bound review labels score complete crossing intervals only.
The shared scorer maps saved-video labels to capture time, preserving gaps.
Unreviewed spans and clipped labels remain unscored. Named identity truth needs
separate evidence. A read-only audit of the live attendance journal and 12,385
retained recording manifests found zero operator identity corrections and zero
legacy manual name labels; see the [identity-truth audit](receipts/identity-ground-truth-audit-20261009.json).
The [replay receipt](receipts/video-passage-20261008.json) records the completed
710-pair run and reviewed crossing results.

For more context, supply a selection with complete source-session bounds using
the existing `--manifest` option. The [full-session check](receipts/video-full-context-20261009.json)
completed 1,943 pairs from three labeled sources without copying videos or
changing the fixed selection. It matched five of eight reviewed crossings;
five predictions outside reviewed spans remain unscored.

### Other checks

Choose checks for the changed behavior. Ordinary deployment already checks hardware, live health and payload alignment; benchmarking and soak tests are for changes that need performance evidence.

Common commands:

```powershell
.\dev.ps1 test
.\dev.ps1 jetson readiness
.\dev.ps1 jetson soak
.\dev.ps1 jetson verify-restarts
```

Passage model and evaluation checks stay in `pipeline/passage/passage.md` and the dedicated Jetson Passage helpers.

## Recovery

When something is wrong, use this order:

1. Run `jetson health`.
2. If the cause is not obvious, run `jetson diagnose`.
3. Check the owning service journal.
4. Verify engine manifests and disk space when the failure is model- or recorder-related.
5. Use the narrow owner-specific deploy if only one component changed.
6. Use full `jetson deploy` when the installed stack may be inconsistent.

Avoid restart loops. Repeatedly tearing down and rebuilding the GPU stack on an 8 GiB Jetson can create transient allocation failures that disappear once the system settles. Fix the owner and restart it once.

## Folder ownership

`hardware/` owns device probes, clocks and camera calibration. `deploy/` owns
sync, service installation, health, alignment and recovery checks. `benchmark/`
owns compute and video measurements. `test/` checks these behaviors. `receipts/`
retains reusable device evidence. The retired identity migration tool is in Git
history; it is not an active enrollment workflow.
