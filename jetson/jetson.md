# Jetson operations

This is the operational runbook for the SmartCampus Jetson. Keep it short. Architecture belongs in [`../pipeline/pipeline.md`](../pipeline/pipeline.md), camera behavior in [`../pipeline/cameras/cameras.md`](../pipeline/cameras/cameras.md), and Passage work in [`../pipeline/passage/passage.md`](../pipeline/passage/passage.md).

`receipts/` keeps measurements referenced by current decisions and their source
receipts. One-off reports with no active references live in Git history; do not
add a separate archive or keep a running log of routine checks.

## Normal workflow

Connection settings live in ignored `.codex/jetson.env`; start from `jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson deploy
.\dev.ps1 jetson deploy-status
.\dev.ps1 jetson health
```

Use `deploy` for a normal update. It syncs the payload, builds selected device engines, refreshes services, then checks running state and deployed bytes. Full camera and environment diagnostics are separate checks. Throughput is reported, not used as a model-promotion step. The benchmark establishes performance.
Passage training and accuracy research run on the laptop. Use the Jetson archive for field evidence and defer Passage device qualification until an accuracy winner is ready for deployment. See [Passage](../pipeline/passage/passage.md).
Every full deploy also writes ignored `.codex/jetson-deploy-result.json`
atomically at stage transitions and on final success/failure. The path is
resolved from Git's shared/common directory, so deploys started from temporary
worktrees and status checks run from `main` use the same machine-local record.
`deploy-status`
reads only that local receipt and reports the source commit, current/final stage,
elapsed time, verification flags and whether a recorded running PID is still
alive. Use it after a terminal or agent session loses deploy output; do not start
a second deploy or sample live health mid-restart until this local state says the
first deploy finished or failed.
Candidate naming uses the Convex source-session completion and sample-metadata contract. Deploy its matching backend schema/functions before a worker that sends those fields; the Jetson deploy command updates device services, not Convex. Candidate capture/quality audits belong to `pipeline.recognition.pilot_gallery_eval candidates`; native current-contract evidence and independent visit labels remain necessary for identity claims.

The [October 15 pilot receipt](receipts/face-profile-pilot-20261015.json) records
native face alignment, the review flow, all-person collection and loaded checks.
The loaded workload forces ambiguous PAD and retains no gallery samples; its
completed enrollment/recording work does not establish collection-write capacity
under saturation. The separate accepted-person smoke saves and compares two
samples without changing enrollment. The October 19 accepted-write stress
separately filled an isolated gallery and exercised writes/retention alongside
the standard GPU workload; see the [writer measurements](receipts/face-capture-quality-20261016.json).
It restored normal capture near 30 FPS, but the 40-write/s overload still missed
the recording target. Controlled injections do not qualify natural collection
or identity accuracy. The deployed runtime already records ordinary candidate
traffic and supports source-exact half-profile naming. `plan.md` owns the current
lifecycle acceptance state and open evidence requirements; keep this runbook
focused on operations instead of duplicating changing acceptance milestones.
[Pipeline](../pipeline/pipeline.md#candidate-review-and-promotion) owns the private
comparison command; no visit schedule is needed.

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

Model preparation reads the sources selected by `pipeline/runtime/config.json` in their owner folders. A missing source stops preparation before any build starts. Device-local and alternative model inputs are durable data; generated TensorRT engines can be rebuilt.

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

Recorder deployment accepts runtime Python files directly under `pipeline/recording`, including its policy reader. It follows the owner folder rather than a second filename list. Use normal `deploy` when changing the shared production config.

`pipeline/recording/ipc.py` is shared by the engine writer and recorder reader. Both sides use the current MessagePack v2 protocol; stale or mismatched transient streams fail closed and are recreated when their owner restarts. Use a normal full deploy when changing this shared protocol.

For read-only investigation:

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson readiness
.\dev.ps1 jetson alignment
```

`health` is the normal first check. `diagnose` is the larger resource snapshot. `alignment` verifies deployed bytes. `check` is more disruptive because it temporarily restarts the engine for exclusive camera diagnostics.

Benchmark startup reserves temporary output space above the recorder's early cleanup trigger. Complete default runs used about 0.5 GiB; the estimate allows 1 GiB and scales with scenario duration. It is a storage estimate, not a workload-capacity claim. Ordinary synthetic runs keep compact results and discard generated bulk after reporting. Collect explicitly retained diagnostics when needed; do not delete real footage to make room for a probe.
Collection reports the protected source-file count and saved byte estimate before
copying, then unverified staging size and elapsed time during long transfers.
Hash verification and local report rebuilding are separate stages. A failed
connection leaves resumable staging and retains device evidence.
An explicit local `benchmark run --scenario <path>` stages that one scenario to a unique temporary Jetson path for the run, including owner experiments excluded from normal sync. The temporary file is removed afterward. This keeps scenario bytes intentional without broadening deployment or experiment sync.

The exclusive mutex covers deploys, sync, benchmarks, restart checks and arbitrary remote commands. Read-only `health`, `diagnose`, `readiness`, `alignment` and evidence pulls remain available during an exclusive operation.

Run `.\dev.ps1 jetson help` for the current command list instead of copying every helper into this file.

## Service ownership

The appliance normally runs:

| Service | Owns |
| --- | --- |
| `smartcampus-engine.service` | cameras, live models, tracking/recognition state, IPC |
| `smartcampus-recorder.service` | automatic recording from engine IPC |
| `smartcampus-media.service` | one demand-driven encoded browser-preview owner |
| `smartcampus-remote.service` | private operator dashboard and control API over Tailscale |
| `smartcampus-shared.service` | localhost-only shared dashboard with read/view routes |
| `smartcampus-terminal.service` | physical terminal UI |
| `smartcampus-telemetry.service` | bounded engine health history |

Only the engine may open production cameras or own live inference models. Everything else is a client.

The operator and shared listeners serve the same `ui/dashboard` build. Authority
is fixed by process: `smartcampus-remote` registers the full operator route set,
while `smartcampus-shared` always binds `127.0.0.1:8766`, accepts GET/HEAD only,
and never registers control, enrollment, room/door, face-gallery, display,
service-control or other admin routes. Do not change the shared listener to a
LAN, Tailscale or wildcard bind.

Create a revocable viewer link on the Jetson with:

```bash
smartcampus-share issue
```

The command stores only the token digest under
`~/.config/smartcampus/shared-access.json`. Use the printed token once in
`https://<public-host>/share/<token>`; the service exchanges it for a Secure
HttpOnly cookie and redirects to a clean URL. Run `smartcampus-share revoke` to
invalidate the current link and cookie, or `smartcampus-share issue` again to
rotate it.

`smartcampus-media.service` reads the existing raw preview IPC and owns one
demand-driven H.264/fMP4 representation per camera. Operator and shared
listeners read that encoded IPC and fan the same fragments to clients; neither
listener encodes camera frames. Terminal screen sharing stays JPEG because it is
low-rate and separate from camera video. This avoids duplicate camera encoding
when both surfaces or many viewers are active.

Public ingress is intentionally not installed as a SmartCampus service. Point
one HTTPS ingress at `http://127.0.0.1:8766` only. Tailscale Funnel is the first
thing to test because it needs little setup, but its relay/bandwidth behavior is
not an application contract. If direct public HTTPS is later preferable, swap
the ingress without changing the dashboard. Never point public ingress at port
8765.

Check the local boundary with `dev.ps1 jetson health`: the operator listener,
media owner and shared loopback listener must all be active. Deployment leaves
external ingress credentials and configuration untouched.

### Whole-appliance performance budget

Do not optimize only the inference thread. The October 9 [whole-appliance runtime audit](receipts/whole-appliance-runtime-audit-20261009.json) sampled the complete Jetson and the accepted full workload. Under busy/overload the largest non-engine costs are the event recorder and its software FFmpeg encoders, the demand-active remote preview encoder, the two camera capture/decode processes, and the physical terminal/X11 display stack. The terminal contract is `DISPLAY=:0`/`xcb`, not a GNOME Shell API.

Orin Nano has no NVENC video encoder. An OS or package change cannot enable it.
Recording uses software encoding; preserve quality and cadence when comparing
changes. See [NVIDIA's device guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/Multimedia/SoftwareEncodeInOrinNano.html).

The same audit keeps resource use distinct from critical-path time. The overload engine still spends about 43.6 ms p50 in the model batch, including roughly 24.1 ms detector and 9.4 ms pose, while the whole system averages only about 59% CPU and 29% GPU. Background CPU reduction may improve contention, power and determinism, but it is not a 30-FPS claim by itself. Test each subsystem against the unchanged full appliance before retaining it.

The [October 30 full-device recheck](receipts/whole-appliance-recheck-20261030.json)
on the current source measured 28.85 FPS/camera in busy and 23.22 in overload.
It completed 176/176 enrollment images and 1,389 recording pairs with no writer
drops, but overload still lost 82/89 capture sequences and replaced 113/107
scheduler frames for A/B. One session reached recording queue occupancy 8/8
without an enqueue rejection; the others peaked at 1/8. The run retained
816 MHz GPU/1728 MHz CPU and unchanged OC3 counters, and its 59 files were
SHA-256 verified off-device. This is a baseline, not a code-speedup claim.

The [November 3 half-enrollment capacity recheck](receipts/half-enrollment-postchange-capacity-20261103.json)
uses the same saved scenario after the capture-request change. It completed all
176 enrollment images with zero recording drops and measured 29.11 FPS/camera
in busy and 22.96 in overload, versus 28.85/23.22 in the October 30 baseline.
The mixed +/-0.26 FPS movement is not a demonstrated speedup or regression.
An exact-source/scenario repeat measured 28.78 busy / 23.47 overload FPS with
176/176 enrollment images, 1,418 recording pairs and zero drops. The October 30
baseline sits inside the two-run post-change spread, strengthening the conclusion
that there is no material broad capacity regression. The repeat retained zero
candidate captures, so neither run exercises the after-two-accepted-captures path.
Loaded 30 FPS remains unmet under overload.

Benchmark timing must distinguish **elapsed wait**, **aggregate resource cost**, and
**critical-path compute**. Camera `read_ms` includes waiting for the next source
frame; capture-process CPU includes parallel native decode/color-conversion threads.
Neither should be presented as an additive camera-to-YOLO latency. Report source
cadence, capture CPU, parent resize/letterbox, GPU input conversion and model
execution as separate overlapping lanes, and use end-to-end processed FPS to validate
the appliance. Stage measurements exist to locate removable or overlap-friendly work,
not to manufacture a corrected FPS number by subtraction.

Saved phase summaries expose observed CPU clocks, CPU ceiling steps, GPU/EMC
clock steps and CPU/GPU temperatures from the existing slow samples. Use these
with power and OC3 when a control drifts. Missing clock reads stay unknown;
sampling cannot rule out changes between observations.

Use current full-device measurements to choose the next cost to reduce. Inspect
recording, preview, capture, inference and desktop work; do not repeat rejected
trials without new evidence. Preserve camera pixels, recording evidence,
30-FPS preview policy and existing correctness contracts.

The October 13 [minimal display-session qualification](receipts/minimal-display-session-accepted-20261013.json) removes GNOME Shell and the desktop compositor while keeping GDM, Xorg and the existing xcb terminal. The matched full 1728 MHz run used identical benchmark/source inputs, completed all intended work, kept OC3 unchanged at 170 and recorded zero writer drops. Busy processing improved from 27.60 to 28.99 FPS/camera and overload from 21.28 to 21.83; busy scheduler replacements fell 82 to 29, overload capture misses fell 363 to 318, and memory use dropped about 0.5 GiB. This is a desktop-work reduction, not a claim that saturated operation is lossless. The custom session adds no window manager or compositor: GDM/Xorg starts, the existing `smartcampus-terminal.service` remains the sole UI owner, and the session stays alive behind it. Direct EGLFS/DRM remains rejected on the installed Qt/NVIDIA stack.

The October 14 [terminal OpenGL qualification](receipts/terminal-opengl-accepted-20261014.json)
measured exact initial framebuffer pixels and lower terminal/Xorg CPU. On October
16, visible corruption was also captured remotely in both GL camera panes while
raster attendance text stayed clear. A terminal-only restart with raster restored
a clear image. Raster is now the default; GL remains an explicit diagnostic
override. The exact GL/driver cause and long-term stability remain open. The
earlier short performance qualification does not establish display reliability.

The November 27 [physical display-link diagnosis](receipts/display-link-corruption-20261127.json)
found a separate physical-only corruption mode. A legacy `/etc/X11/xorg.conf`
override forced `DP-1` through a synthetic 1920x1080 EDID at 148.5 MHz even
though the attached controller advertises 1024x600 at 50.25 MHz as its preferred
timing. The raster X11 capture remained clean while the panel showed dense
red/blue/purple corruption. With the legacy `ConnectedMonitor`/`CustomEDID`
overrides removed and the sink awake for Xorg probing, NVIDIA selects the real
1024x600 timing and the terminal returns at its intended 600x1024 portrait
geometry. `configure_terminal_session.sh --activate` now temporarily wakes the
sink before restarting GDM so a saved Screen Off state cannot hide the EDID and
produce an 8x8 fallback root. The terminal launcher also uses `xrandr --auto`
before rotation because NVIDIA can return from that restart with the sink and
preferred mode known but no mode active. This fixes the configuration mismatch;
an on-site visual check is still required to prove the physical corruption is
gone.

The [October 16 sleep-refresh check](receipts/display-sleep-refresh-20261016.json)
removes full-rate raster repainting while the screen is off. Terminal redraws
then match the existing LCD stream's 4 FPS; wake restores the configured rate.
Live interval probes show lower display CPU, continued remote viewing and no
engine/recorder restart. These short live checks do not establish loaded capacity.

The **October 14 closeout** remains the acceptance evidence for its specific
runtime changes, but it is no longer the current capacity snapshot. The [final whole-appliance audit](receipts/whole-appliance-final-audit-20261014.json) completed the standard 20-second warmup plus seven 30-second phases, all 21 enrollment requests / 176 images, eight sealed recording sessions, and zero recording drops while keeping real overload misses and scheduler replacements visible. The subsequent [Camera B YUYV startup qualification](receipts/camera-b-yuyv-startup-reopen-accepted-20261014.json) kept native YUYV active in every sampled phase, wrote 1,385 recording pairs with queue high-water 1/8, and reached about 29.56 busy / 26.86 overload FPS per camera. The bounded reopen is startup-only; it does not skip frames, change pixels, loosen thresholds, or add steady-state work. Benchmark reporting now also separates warmup client retries from measured-phase failures and refuses to certify a requested native-YUYV workload if the camera silently fell back to BGR. Loaded 30 FPS remains a goal, not a correctness requirement.

For a blank physical display with healthy services, check `xset q` in the terminal's
X11 session. `configure_terminal_session.sh` owns the selected minimal GDM session
and idle behavior; the fullscreen terminal restores the saved display-power mode
on startup. Dashboard LCD exposes one manual Screen On/Off switch plus Auto and
Daytime. The saved choice lives in `~/.config/smartcampus/display.json`;
`/api/v1/display` supports GET and POST
`{ "mode": "auto"|"daytime"|"on"|"off" }` through the existing dashboard access
boundary. Auto wakes only for admitted outside-person detections and uses a
five-second hold after the last detection. Missing, stale or unusable outside
inference does not wake the panel. Daytime keeps the panel unconditionally on
from 07:00 through 18:59:59 campus time (UTC+7), then follows exactly the same
outside-person policy as Auto. The terminal's existing poll owns these
transitions, and the saved mode survives restart. Opening the dashboard LCD only
reads and streams the display; it does not wake the panel.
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

Deployment builds the artifacts selected by `pipeline/runtime/config.json`. Stage builders own their model formats. Paths are relative to the config folder. Rebuild device artifacts when their manifests are stale. Do not edit manifests to hide a mismatch.

Full tracked sync and deployment save their file manifest in
`jetson/deploy/output/source_manifest.json`. The alignment command checks those
exact bytes. A narrow sync keeps the previous receipt only so alignment can
show which recorded bytes changed or disappeared; it does not create a new
full-deployment receipt.

Inspect installed manifests with:

```bash
cat pipeline/detection/models/yolo26n.engine.json
cat pipeline/pose/models/yolo26n-pose.engine.json
```

## Automatic recording

The recorder reads the paired 960x540 recording IPC stream. It does not open cameras or load models.

The recorder uses one root, `pipeline/recording/data`, and one free-space reserve (24 GiB by default). All behavior settings come from `pipeline/runtime/config.json:recording`; the recorder and benchmark use the same reader. [Recording](../pipeline/pipeline.md#recording-and-telemetry) owns timing, protection and retention. The Jetson has one NVMe filesystem; the reserve leaves operating and deployment space.

Use one storage pool: operating reserve first, protected labeled/source evidence
next, then ordinary DVR footage. Preserve the recent 48-hour review window while
capacity permits; older unprotected footage yields under pressure. Native face
evidence is count-bounded by its collector. Generated test bulk is not a footage
allocation. Keep selected models, runtime caches and source-bound observations;
do not create separate archives of the same classroom video for each consumer.
The recorder's memory limit includes its bounded five-second raw decision window.
Persistent system logging uses the bounded journal. Disable the duplicate
rsyslog text sink; retain old text logs compressed rather than growing two
copies of the same device messages.

Recorder shutdown lets the parent drain and close its encoders before forced cleanup (`KillMode=mixed`, with the existing 10-second timeout). Benchmark clients copy these installed stop settings. A zero service exit does not prove each video closed successfully; reports inspect session state and errors. See the [Jetson shutdown check](receipts/recording-shutdown-20261008.json).

Change recording policy in that config and use normal deployment. Research audits are currently enabled with the selected interval, jitter, weekday/hour scope and dimensions in `pipeline/runtime/config.json`; the recorder still requires usable Passage input before it opens an audit window. Bind research collections to the selected settings and collector source before making accuracy claims. An ordinary deployment does not require that research step. Persisted audit counters and schedules are data, not another policy source.

Check recorder state with:

```bash
cat ~/.local/state/smartcampus/recorder/status.json
systemctl --user status smartcampus-recorder.service
```

A `storage_pressure` suspension means retention could not restore the configured reserve. Do not lower the reserve as the first fix. Check disk usage and retention behavior first.

Historical device profiles stay under `benchmark/output`. Large text traces may use gzip; decompress them before using an older reader. These files preserve research evidence, not current full-device capacity.

### Whole-device tracing

Use untraced compute runs for capacity. Use a short system trace when stage
timers cannot explain CPU cost, runnable delay or a wait. Capture observes all
processes without changing production settings; a launched benchmark can manage
its own services.

```powershell
.\dev.ps1 jetson benchmark trace record --seconds 15 --output system-check
.\dev.ps1 jetson benchmark collect system-check
.\dev.ps1 benchmark trace report jetson/benchmark/output/system-check
.\dev.ps1 benchmark trace inspect jetson/benchmark/output/system-check --events --start 3 --seconds 0.033 --pid 1234 --limit 40
.\dev.ps1 benchmark trace query jetson/benchmark/output/system-check/system.sqlite "select pid,name from process" --limit 8
```

Install the official [Perfetto launchers](https://perfetto.dev/docs/getting-started/linux-cookbook)
as `~/.local/bin/tracebox` and `~/.local/bin/trace_processor` on Jetson; the laptop
reader also uses the official Trace Processor launcher. Do not change OS/drivers
for a profiler. Captures save tool versions, native config, boot ID and clock
anchors. Different boots cannot share a monotonic timeline. Hardware samples
prefer recorded monotonic time over UTC.

Start with the compact report (`brief.json`). It keeps completed work, loss,
queue/frame age, protection, clocks and CPU costs beside missing evidence.
Use its bounded event/job zoom for a selected interval; `diagnosis.json` retains
full rankings, `timeline.jsonl` sparse counters and `detail.json` selected events.
`report --html` is an optional human view. Analysis runs on the laptop. Native
SQL retains original fields; a row limit bounds output, not query cost. Some
exported views require native Trace Processor functions on `system.pftrace`.

Choose additional evidence only for a specific question:

| Question | Capture option and limit |
| --- | --- |
| Shared memory cost | `--detail memory`: 1 Hz PSS, not exact peaks or exclusive ownership |
| Blocking I/O or synchronization | `--detail io`: syscall wall time can include sleep; packets do not prove application ownership |
| Native wait callers | `--detail stacks --pid <pid>`: 49 Hz CPU samples and every eighth switch-out of threads present at start; unwinds can be partial |
| Python callers | `--detail python --pid <pid>`: optional pinned `py-spy==0.4.2`; no locals; stack observations are not CPU percentages or exact durations |
| CUDA execution and caller waits | `--gpu` with a launched command: graph envelopes plus other kernels/copies and recorded launch links |
| CUDA graph internals | `--gpu-nodes` instead of `--gpu`: higher event volume and diagnostic cost |

For Python profiles, `trace inspect <run> --python-thread MainThread` selects
matching profile names. Speedscope lacks individual source timestamps and can
use pthread IDs; do not invent scheduler joins or a Python call timeline.
The [worker-harness receipt](receipts/whole-jetson-agent-harness-20261013.json)
keeps reader qualification and observer costs.

```powershell
.\dev.ps1 jetson benchmark trace record --seconds 15 --detail memory io --output system-io
.\dev.ps1 jetson benchmark trace record --gpu --output system-gpu -- .venv/bin/python -m jetson.benchmark run --phase-seconds 1 --warmup-seconds 1 --allow-oc3-fallback --output jetson/benchmark/output/system-gpu/workload
```

GPU capture needs the qualified producer from
`bash jetson/benchmark/install_perfetto_cuda.sh`. Its manifest pins installed
bytes; rebuilding requires Rust and rejects a different hash. CUPTI on Tegra
needs sudo for the diagnostic child, while service policy still targets the
installed user manager. This is not normal application identity. GPU capture
requires a launched command and cannot combine with `--seconds`. Observation
buffers are separate from workload warmup and phases.

Keep `TRACE_BUFFER_V2`, the one-second CUDA flush and full timestamp sorting.
Earlier V1 buffers lost packets. Producer staging and the central ring address
different loss points. Closed traces recheck Perfetto/CUPTI loss and warnings;
closure does not prove all application tasks were observed. See
[timeline qualification](receipts/system-trace-timeline-20261013.json).
Custom GPU configs must retain `gpu.renderstages.nv` and `gpu.track_event`.

A launched benchmark trace adds deferred-face and enrollment job observers;
untraced runs and passive service traces do not. Face counts describe individual
crops, including replacement and retirement. Enrollment request IDs link partial
GPU claims to timeout and registry-save completion; an embedding is not a
committed identity. Cohorts use admission phase; cross-phase completion stays
explicit. Raw points remain in `workload/stages.jsonl`. Use `--no-job-links` only
for matched observer-cost controls. [Job-lineage evidence](receipts/job-lineage-tracing-20261013.json)
retains qualification and limits.

`output_lineage` joins exact slot/frame/capture-time keys. Preview receipt on
loopback is not external display; recorder IPC publication is not disk completion.
`output_delivery` also requires saved timing and `recording.complete` after writer
drain: completed-session membership, not per-frame fsync time. Unknown links stay
unknown. For separately captured calls, use `trace inspect <trace> --work
<compute-run>`; boot/clock verification and caller IDs are required. Missing IDs
cannot be reconstructed by overlap.

CPU states, CUDA APIs and GPU spans overlap and must not be added. Recorded
API-to-GPU flows establish links; derived call enclosure is weaker evidence.
Negative API-to-GPU offsets can occur before an API returns. Sleep and a waker do
not prove a lock cause. GPU envelopes can include gaps and do not measure SM
utilization. Sampled memory can miss peaks; CUDA allocations are not RSS/PSS.
Truncation, dropped events, missing symbols and observer costs remain explicit.
Never correct FPS by subtracting profiler overhead. Compare untraced runs with
equal source/model/settings/clocks and completed work after a change.

Normal completion restores kernel tracing settings. If the wrapper is killed,
`result.json` retains the collector PID and original settings: stop only that
Perfetto PID with TERM and restore those settings before another capture.
Keep raw evidence. Extend the existing collector only when a concrete diagnosis
needs missing evidence; a new collector or graph is not an improvement by itself.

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

Telemetry history lives at `~/.local/state/smartcampus/telemetry/engine-health.jsonl`. It is health data only, not a second event or identity store. `pipeline.face_gallery` retains collection/admission counters and per-camera quality-rejection counts through the existing bounded log. Admission counters reset with the engine; compare their deltas within one run. Persisted, pending and encounter counts are current gauges. Quality reasons overlap and rejected attempts are not distinct visitors. Missing counters remain unavailable rather than zero. Images, vectors, profile IDs and names are excluded.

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

The [October 18 clock follow-up](receipts/clock-balance-followup-20261018.json)
keeps this default after the native-buffer fix. At CPU 1728 MHz, turbo delivered
27.06-27.26 overload FPS/camera versus 26.72-26.82 in three 816 MHz controls.
Busy rates and recognition queue tails overlapped; turbo also exercised the
existing protection and software recovery. Keep that small dense-load gain as
a measured option, without treating OC3 alone as failure or claiming a general
improvement. The 918/1497.6 run was slower at 25.20 overload FPS/camera.

OC1 is under-voltage, OC2 is average overcurrent and OC3 is instantaneous
overcurrent. An occasional OC3 event under stress is an expected protection
response, not proof of damage or a reason to abandon an optimization. NVIDIA
[confirms that throttling protects the board](https://forums.developer.nvidia.com/t/about-system-throttled-due-to-over-current/292659/15).
Its hardware throttle normally recovers shortly.
Our software lease adds a separate clock reduction and a 30-second initial
cooldown, increasing to 300 seconds after repeated events. Keep these two
responses separate when measuring their cost. The current profile already
steps down and recovers automatically. A faster retry or higher clock needs
matched work/latency and event-rate evidence; average power below the limit
does not prove that there was no brief spike.

Use the existing `benchmark run --allow-oc3-fallback` for stress and recovery
studies: retain the events, clock transitions, completed work and latency. The
normal fail-fast check protects a fixed-profile A/B comparison; it is not a
hardware-damage verdict. A mixed-clock run still describes real appliance
behavior, but cannot isolate a code speedup at unchanged clocks. Judge repeated
events by their measured throughput, queue age and recovery cost. Benchmark
stress may exceed ordinary occupancy; lower real-use event rates remain a
hypothesis until live telemetry confirms them. Keep electrical protection on.
The [OC3 check](receipts/oc3-behavior-20261018.json) found no counter increase or
software fallback in two ordinary engine lifetimes of about 4.15 and 4.04 hours.
The later observation used the accepted buffer fix and normal GC lifecycle.
Stress runs did trigger protection and continued through recovery. Occupancy
was not audited; these observations do not guarantee that ordinary use cannot
trigger it.
Compute runs save the OC3 count already read by each fast sample, with its read
start/end clocks; slow status also saves the software fallback selection. This
adds no device polling and keeps hardware-event evidence separate from our
software response. Sample brackets do not measure the electrical spike duration.
The CLI shows observed GPU clock steps and OC3 endpoints for each phase beside
its costs, so requested clocks cannot silently stand in for recovered clocks.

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
contention policy is `SCHED_IDLE`, nice 19 and idle I/O scheduling. Media, remote,
shared, terminal and telemetry use normal CPU scheduling with their installed
nice levels. Memory and task limits remain cgroup-enforced. Verify controller delegation
before adding cgroup CPU or I/O policy instead of assuming a successful
`systemctl show` value is active.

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
python jetson/hardware/camera_diagnostics.py --config pipeline/runtime/config.json
```

## Models and enrollment

Production model paths come from the selected config. Compatible names and thresholds can change there. Device TensorRT artifacts are build products, rebuilt when their manifests are stale.

Guided enrollment uses the engine's resident pose model and AdaFace queue. Live AdaFace stays capped at B2; enrollment may use B3/B4 only when measured deadline admission says the batch fits. Earlier 612 MHz timing evidence is in `jetson/receipts/adaface-batching-20261007.json`; it does not describe the selected 816 MHz profile.

After detector inference completes, camera-only pose CUDA-graph work is launched immediately from the detections-ready callback, before same-frame TrackTrack CPU association. The existing pose worker still owns completion and decoding, and both paths join before recognition or publication. This keeps one-frame freshness while moving the GPU launch off the worker handoff; enrollment retains its mixed-input worker preparation. `batch_model_overlap_ms` and the benchmark's `pose_prelaunch` stage keep the overlap visible.

Do not add a new live model owner to solve an enrollment problem.

## Validation

### Compute benchmark

The [October 18 LCD qualification](receipts/lcd-activity-harness-20261018.json)
keeps a standard screen-off baseline and two full LCD-viewer runs. Auto wakes
the full-rate raster terminal for people and sleeps after five clear source
seconds. Its seven-phase LCD workload completed all 176 enrollment images,
sealed eight sessions and wrote 1,379 pairs with zero recorder drops or measured
client failures. Busy/overload processing was 29.30/26.03 FPS per camera; this is
a different display load from the screen-off standard baseline's 29.68/27.68.
It establishes behavior and completed work, not an FPS gain. Capture losses
remain, and forced ambiguous PAD does not measure accepted gallery writes under saturation.
**30 FPS is a goal, not a deployment gate.**

Current choices and their matched evidence are below. Receipts own the run-by-run
numbers and rejected trials; production config owns selected values.

| Choice | Evidence and limit |
| --- | --- |
| Exact Camera B raw-YUYV detector preparation | [Accepted conversion](receipts/outside-native-yuyv-detector-direct-accepted-20261014.json): less CPU work and younger frames; small whole-device FPS effect |
| Detector input and pose prelaunch | [Detector](receipts/detector-warp-accepted-20261013.json), [pose](receipts/pose-prelaunch-accepted-20261013.json): compare equal inputs, clocks and work |
| Two overdue PAD faces per forced service | [Accepted PAD batch](receipts/pad-overdue-b2-accepted-20261014.json): shorter backlog, not an FPS gain; [async prelaunch](receipts/pad-prelaunch-rejected-20261014.json) rejected |
| Anchored recorder source pre-request | [Accepted recording](receipts/recorder-prerequest-accepted-20261013.json): overlap pair acquisition without extra source demand |
| Same-signature manifest reuse | [Accepted dashboard query cache](receipts/dashboard-manifest-reuse-accepted-20261014.json): preserve explicit invalidation and periodic external-change checks |

Camera A hardware MJPEG decode changes production detector/pose results, so keep
software `jpegdec`. Hardware/VIC, alternate recorder feeding/priority/codecs and
[extra MPEG-4 threads](receipts/recorder-mpeg4-threading-rejected-20261014.json)
have no accepted gain at the retained pixel/quality contract. Keep one encoder
thread. Reopen rejected paths only with new evidence; use untraced runs for
capacity and preserve clock/protection differences.

Keep the existing reusable model-output copy. The [graph readback trial](receipts/graph-readback-rejected-20261018.json)
matched raw outputs and reduced copy-call CPU, but added pinned-buffer lifetime
rules without a whole-device benefit. At the matched diagnostic CPU limit,
overload reached 24.50 FPS versus 24.68/24.67 in the two controls; all completed
176 enrollment images with zero recorder drops. The lower diagnostic clock does
not establish capacity at the normal production clock.

Sampled `exposure_decision` rows retain camera, metering source, final control
source and ROI counts. Post-call context is collected after timing; a final
`scene` decision can still include costly close-face metering. See
[exposure attribution](receipts/exposure-meter-attribution-20261014.json).
`input_prepare_yuyv` separates native-camera derivation from BGR `input_prepare`.
[Compute review](receipts/appliance-compute-review-20261013.json) retains the
host-wait measurements and bounded native zoom.

The default CLI and `brief.json` give a bounded decision view without parsing raw
calls. `report.html` is a small human summary with per-camera FPS, completed work,
camera losses and recorder outcomes. Use `summary.json` for full aggregated
statistics; generate `detail.html` only when diagnosing exact calls, resource
samples, viewer gaps and stage costs with `benchmark report <run> --detail`.
Brief evidence also ranks measured per-call stage CPU/wall cost and per-process
versus per-service CPU, with camera losses, recorder queue pressure and sampled
clock/OC3 conditions.
It also ranks phase-wide caller CPU only for fully traced stages; a sampled
interval is never multiplied into an invented complete call count. Nested
stages can overlap even when their individual intervals are complete.
The benchmark engine runs outside its installed unit and includes synthetic work.
Stage costs overlap; service totals include child processes, and process-census
means are conditional on observation. Never add these as one CPU budget.
Missing work and saturation losses remain separate.
Stopped reports show the saved primary error before coverage results. Warning
previews show their full counts and point to the complete lists in `summary.json`.
The [CLI qualification](receipts/benchmark-cli-20261018.json) retains the output
size comparison and protected-stop reporting cases.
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
.\dev.ps1 benchmark brief jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run> --detail
.\dev.ps1 benchmark inventory
.\dev.ps1 benchmark compare <reference-run> <candidate-run>
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
```

Compute runs intentionally encode synthetic MP4s during the measured workload:
encoding and disk writes are real recorder costs, not evidence of recognition
accuracy. Ordinary closed runs retain results, source/settings records and
recording manifests, then discard generated video, per-frame samples and HTML.
`discarded.json` makes that loss explicit; saved summaries remain readable and
comparable without reconstructing them from missing raw files. Model-only probes
should use generated/reused inputs in memory. Run recorder I/O only when that
cost is the question. These temporary outputs are not classroom evidence.

Explicit traced runs retain raw diagnostic evidence for analysis and the existing
verified `benchmark collect` command; no per-scenario raw-video archive policy is
maintained. `benchmark inventory` reports retained bytes and compacted runs.
Real footage, labels, native captures and model inputs are outside synthetic
cleanup. Unknown sources are not classified by folder age or filename alone.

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
An optional per-phase `lcd_viewers` count adds physical X11 screen streams through
the same viewer client; omitted means zero and preserves the standard workload.
Use a scenario with this field when measuring LCD changes. It neither wakes the
panel nor substitutes a reconstructed UI. Reports retain camera/LCD viewer counts,
individual delivered FPS, phase-edge gaps and source age. LCD age starts at screen
capture, not camera capture; LCD sequence numbers are not model-frame evidence.
LCD scenarios also poll the existing display API once per second and retain
mode and reported on/off/unknown sample counts; these queries are declared
measurement cost. Zero samples means screen power is unmeasured, not off.
Every new run records the selected display mode/idle delay before timing, so
even standard scenarios expose changed display policy without extra timed polls.
The standard scenario still excludes on-demand LCD streaming. Compare matching
scenarios, and use service/process CPU to include native capture/encoding work.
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

If a protected run stops after saving `result.json`, the command builds and
prints its partial report after service recovery, then returns the original
failure. A report error cannot hide that failure. Preflight failures without
saved results do not produce a report.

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

Compute runs retain every complete Python generation-2 collection as a
`python_gc` stage, with original thread identity, phase and CPU/wall clocks.
The CLI keeps its pause count and maximum separate from ordinary per-call costs.
Only collections starting inside a measured phase enter its timing statistics;
startup and shutdown collections remain in raw evidence.
Each event also retains a short trigger stack of code locations, without source
text, locals or frame objects. It shows where collection started, not where all
reclaimed objects were allocated.
Reports retain those rare collection details under the GC stage; the CLI shows
the longest pause's trigger and reclaimed count. Older evidence stays unknown.
Callbacks retain rare events without acquiring observer locks; shutdown writes
them into the existing stage evidence. Smaller-generation collections are not
observed. See the [GC attribution check](receipts/benchmark-gc-attribution-20261018.json)
before treating a long caller sleep or missing CUDA span as a GPU problem.

Offline reports compute clipped scheduler totals once for their phase, core,
thread and process views. On the saved 171-second trace, two rebuilds took about
50 seconds versus a 68-second control, with all four reports byte-identical and
the native database unchanged. See [scheduler reuse](receipts/benchmark-scheduler-reuse-20261018.json).

Harness work also changes observed capacity. Keep measurement-method changes
separate from production gains:

Viewers and API polling start after the benchmark remote process is launched.
The runner announces each measured phase and its requested scene/viewer demand
using the existing phase state, with no extra device sampling.
This removes impossible prelaunch requests while retaining all measured demand
and failures. The [startup check](receipts/benchmark-client-startup-20261018.json)
completed the full workload; outside-phase failures fell to 21 from over 300 in
recent controls. This is startup-work removal, not an isolated FPS claim.

- [Enrollment texture reuse](receipts/benchmark-enrollment-frame-reuse-accepted-20261014.json) removes repeated random-image allocation while preserving the 21-request/176-image schedule. Earlier generator runs are not matched production comparisons.
- [Process census](receipts/benchmark-proc-snapshot-accepted-20261014.json) and [polling](receipts/polling-cost-20261011.json) reduce observer CPU without changing census cadence, PID/start-time identity or sensor freshness.
- [Runtime sampling](receipts/runtime-sampler-cleanup-20261012.json) reads one fresh allocator-stat mapping per sample. Sensor readings remain fresh; never subtract sampler CPU from FPS.

GPU timing requests are saved in the measurement method, so comparison reports
distinguish extra CUDA events from normal capacity tracing. `--gpu-timing` is a
diagnostic: sampled detector and pose calls report CUDA input wait, execution and
stream-completion wait. Detector samples also retain caller-thread CPU/off-CPU
time, Linux run-queue delay/context switches and the detailed
preprocess/inference/postprocess boundaries. Pose samples reuse the runner's
existing preprocess/inference/postprocess timings. Standard capacity runs do not
collect these CUDA events. The [detector host-wait](receipts/detector-host-wait-detail-20261012.json) and
[pose GPU](receipts/pose-gpu-attribution-20261012.json) receipts retain diagnostic
attribution. Off-CPU time alone does not identify GPU idle, driver waits, locks or
GIL reacquisition. Neither a second pose engine nor shared-backbone reuse earned
its cost. One detector-owned pinned buffer did preserve exact input and reduced
work; see [pinned upload](receipts/detector-pinned-upload-20261012.json).

Recorder application-I/O timing is also explicit and diagnostic-only. Use
`--recorder-io-timing` only when encoder backpressure or durability I/O is the
question; normal capacity runs do not wrap recorder writes or `fsync`. [Recorder I/O attribution](receipts/recorder-io-attribution-20261012.json)
localizes observed stalls mainly to encoder pipe backpressure. A paired-feed
trial had no completed-work gain and failed the unchanged OC3 guard; keep the
sequential paired writer. The [OpenCV worker screen](receipts/opencv-current-workers-20261011.json)
also did not earn a settings change. Do not compare diagnostic FPS as capacity.

Dense pose-face geometry uses one native C++/OpenCV batch for B4+ eligible
tracks. B1â€“B3, unsupported calibration and build/load failures keep the scalar
path. [Native geometry acceptance](receipts/native-pose-geometry-dense-acceptance-20261012.json)
retains exact Jetson pixel/geometry parity and matched dense-scene checks;
Python batching alone did not retain that gain. Warm the library before camera
processing.

Sampled intervals are timing evidence, not total calls or items. Reports keep
their sample counts and leave those totals unknown; fully traced model and
enrollment calls retain totals. Synthetic box/landmark layouts now cache fixed
geometry and apply the same moving offsets. This removes repeated Python work
from the harness without changing production or the selected scene demand.
Detector-only rows omit the landmark arrays they discard; pose rows keep the
same points. The [exact geometry check](receipts/benchmark-detector-geometry-20261018.json)
keeps 800 comparisons and the small isolated CPU saving. Harness work removal
must not be reported as a production-code FPS gain.

[Harness usefulness](receipts/benchmark-usefulness-20261009.json) and
[tracing faithfulness](receipts/benchmark-faithfulness-20261008.json) retain the
matched checks. Geometry caching removes synthetic helper work; sampled tracing
remains selected. Short screens with unfinished enrollment are not full
acceptance, and measurement cost cannot be subtracted from FPS.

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
.\dev.ps1 jetson benchmark video --manifest <selection.json> --target-label <label>
.\dev.ps1 jetson benchmark collect <saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
```

The command reads `benchmark/data/real-recordings-20261008.json`, verifies source
hashes, and calls existing production replay for each inclusive window.
It preserves source cadence and A/B skew, uses real model outputs, and restores
the pilot. No second inference loop or copied videos are added. JSON reports
and per-pair observations stay under benchmark output. Compute recovery also
restores an interrupted video run.

When passive collection is enabled in the selected config, each window also
writes a fresh `*.candidate_faces.sqlite3` through the live collector and capture
schedule. Existing gallery paths are refused; choose a new output directory.
Warmup sources are excluded. Gallery writes are synchronous offline, so their
timing does not qualify live writer concurrency. Inspect actual encoded detail
before using these crops to judge native-camera capture coverage.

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

`--target-label` forwards an already-enrolled label into the production replay
and keeps its candidate/accepted frame and track accounting in each window
summary. It never creates identity truth. Use it only when the selected pixels
have an independent source-bound reason to contain that identity. The retained
`half-id002-retrospective-20261104.json` selection is a regression case for the
half-to-full lifecycle: every selected window contains a non-enrollment-source
candidate capture from the persisted half profile later promoted as `ID002`.
Because all selected pixels predate promotion, that selection can test the full
video recognition path but cannot count as a future held-out return or population
accuracy evidence.

For more context, supply a selection with complete source-session bounds using
the existing `--manifest` option. The [full-session check](receipts/video-full-context-20261009.json)
completed 1,943 pairs from three labeled sources without copying videos or
changing the fixed selection. It matched five of eight reviewed crossings;
five predictions outside reviewed spans remain unscored.

### Other checks

Choose checks for the changed behavior. Ordinary deployment prepares selected device artifacts and checks live health and payload alignment. Full hardware diagnostics are separate; use benchmarks or soak tests when the change needs that evidence.

Common commands:

```powershell
.\dev.ps1 test <changed-owner-or-test-file> -q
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
retains reusable device evidence.
