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

Model preparation reads only the selected sources in the current detection, pose and recognition owner folders. The old one-time source migration is retired after confirming that all four selected files exist on the Jetson and none remains at its old path. A missing source must stop preparation before any build starts. Device-local and alternative model inputs remain protected data; generated TensorRT engines can be rebuilt.

For a narrow change, use the owner-specific path instead of a full deploy:

```powershell
.\dev.ps1 jetson engine-deploy <engine-owned paths...>
.\dev.ps1 jetson recorder-deploy <recorder-owned paths...>
```

These selective deploys verify remote hashes and restart only the owning service. Use them when preserving the rest of the live appliance matters.

Recorder deployment accepts runtime Python files directly under `pipeline/production/recording`, including its policy reader. It follows the owner folder rather than a second filename list. Use normal `deploy` when changing the shared production config.

For read-only investigation:

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson readiness
.\dev.ps1 jetson alignment
```

`health` is the normal first check. `diagnose` is the larger resource snapshot. `alignment` verifies deployed bytes. `check` is more disruptive because it temporarily restarts the engine for exclusive camera diagnostics.

Benchmark startup reserves estimated output space above the recorder's early cleanup trigger. Complete default runs used about 0.5 GiB; the estimate allows 1 GiB and scales with scenario duration. It is a storage estimate, not a workload-capacity claim. Use `benchmark collect` for closed runs rather than deleting real footage to make space.

Jetson actions that mutate the appliance or require stable live state are serialized by the Windows front door. A concurrent deploy, selective deploy, sync, soak, device benchmark, restart check, or Passage benchmark fails fast instead of interrupting another operation.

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

For a blank physical display with healthy services, check `xset q` in the terminal's
X11 session and the GNOME power settings. `configure_terminal_session.sh` owns
desktop idle behavior; the fullscreen terminal disables X11 blanking on startup.
Opening dashboard LCD only reads the display and should not be needed to wake it.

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

Full deployment saves its file manifest in `jetson/deploy/output/source_manifest.json`. The alignment command checks those exact bytes. A narrow sync clears that manifest because it no longer describes the complete device state.

Inspect installed manifests with:

```bash
cat pipeline/production/detection/models/yolo26n.engine.json
cat pipeline/production/pose/models/yolo26n-pose.engine.json
```

The first deploy after the owner-path migration reuses selected source model files
from their protected legacy locations when the new target is absent. It copies the
source bytes and leaves the legacy files in place; the normal model preparation
step then builds current engines under the selected stage paths.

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

The deployed Orin Nano currently runs JetPack 6.2.3 / L4T 36.5.2. The in-place
36.4.7 -> 36.5.2 maintenance update exposes the normal Orin Nano clock table on
this flash, so production uses only clocks advertised by the active BSP/nvpmodel.
The old Super-only 816/918/1020 MHz GPU assumptions are not production settings.
Restoring the higher Super table requires Super-capable boot firmware/device
tree, potentially through a targeted QSPI/bootloader capsule update rather than
reimaging the NVMe filesystem; do not emulate it with config-file or sysfs hacks.
**October 8 root-cause audit and real recovery trial:** The October 2 model receipt recorded
918 MHz on the old 25W Super profile; the August owner notes also document
3199 MHz EMC and a reversible 1728 MHz CPU maximum. After the October 6 OS
maintenance update, `/etc/nvpmodel.conf` links to the *standard*
`nvpmodel_p3767_0003.conf` with just 15W/7W modes, while the preserved
`/etc/nvpmodel_nvbackup.conf` still lists the *old* 15W/25W/MAXN_SUPER modes.
The running GPU clock table exposes 306/408/510/612/624.75 MHz, not 918; the
managed runtime lease holds 612 MHz GPU, 1497.6 MHz CPU and 2133 MHz EMC.
OC1/OC2/OC3 event counters were each zero in this boot, and no current-boot
kernel OC messages were found. Historic live OC3 at 918 MHz caused an 816 MHz
fallback *then*, but does not explain this boot's 612 MHz. The 15W standard
clock table is the observed difference, not a transient throttle. Simply
replacing the config link with the backup is **not** a supported way to restore
the Super board firmware and clock table. **This was verified experimentally:**
with the engine's clock lease released, the original NVIDIA Super power-mode
file loaded as **25W ID 1** with exit code 0, but the GPU frequency table still
ended at 624.75 MHz and EMC stayed capped at 2133 MHz. The unchanged default
15W ID 0 was restored immediately, and services passed health checks. This
rules out a plain online `nvpmodel` switch on the present firmware.
**MAXN SUPER ID 2 was also tested**, using the same reversible procedure. The
mode was reported as active but GPU frequencies still stopped at 624.75 MHz,
EMC at 2133 MHz and BPMP's `nafll_gpc0/max_rate` at 624.75 MHz. OC3 was zero;
standard 15W and the live engine were restored. Downgrading NVIDIA rootfs
packages without matching boot firmware would not change the BPMP clock table,
and no supported in-place R36.5.2-to-R36.4.7 downgrade was established.
**A full reboot into MAXN was also tested:** a temporary one-boot
`nvpmodel.service` hook selected NVIDIA's saved MAXN SUPER configuration
before normal GPU workloads, then recorded BPMP and kernel GPU/EMC limits.
Even after that clean reboot, GPU and BPMP still exposed **624.75 MHz**
maximum and EMC still exposed **2133 MHz**. The hook restored 15W and
production services automatically, and the transient service override was
deleted. Thus a missing `nvpmodel` reboot is **not** the cause.
Preserve the physical pilot, and plan an NVIDIA-supported Super QSPI/bootloader restore
with physical recovery available; a QSPI capsule update may avoid reinstalling
the NVMe OS but still changes critical boot firmware. Benchmark the same model
and full pipeline before/after. Detailed receipt:
`jetson/receipts/gpu-profile-regression-20261008.json`.
An October 8 read-only `nvpmodel -q` check confirmed that this installation is
in **15W** mode; `/etc/nvpmodel.conf` offers only 15W and 7W. There is no
supported higher mode to select on this flash. A reflash needs physical access
and a data-safe maintenance plan; its performance is unproved until a complete
unchanged benchmark passes afterward. The collected 612 MHz reference is
`jetson/benchmark/output/clock-baseline-612-20261008`: 65 SHA-256-verified
files, 96/96 enrollments, 1,010 recorded pairs, zero drops, and normal/busy/
overload rates of 18.75/12.52/7.19 processed FPS per camera. It is a
comparison baseline **not** the desired production power configuration.

**Exact Super recovery route (R36.5, not an NVMe reimage):** NVIDIA's
`nvidia-l4t-bootloader` package ships both standard and Super capsules, but
this machine's `TNSPEC`/`COMPATIBLE_SPEC` is the **standard**
`jetson-orin-nano-devkit-` variant. The package's maintainer script selects
`TEGRA_BL_3767.Cap` from that spec; a reinstall would select standard again.
NVIDIA's forum specifically says **a capsule update alone cannot switch a
standard-flashed board into Super mode**. The installed Super kernel DTB is
different, but selecting only that DTB does not replace its BPMP boot firmware;
live BPMP `nafll_gpc0/max_rate` was measured at **624750000 Hz**. The supported
way to restore the previous performance is to put the Jetson in USB Force
Recovery Mode and, from an **Ubuntu x86_64 host with the matching R36.5.2
Linux_for_Tegra BSP**, run NVIDIA's **QSPI-only** flash command:

```bash
sudo ./flash.sh --no-systemimg \
  -c bootloader/generic/cfg/flash_t234_qspi.xml \
  jetson-orin-nano-devkit-super nvme0n1p1
```

NVIDIA documents that `--no-systemimg` with the QSPI layout does **not** flash
or repartition the NVMe `APP` rootfs. The physical device currently uses
`/dev/nvme0n1p1` as root, two healthy bootloader slots, and 36.5.2 firmware.
Verify the **Super** board config exists on the host before flashing, back up
pilot data and boot settings, ensure an actual USB recovery connection and
serial/physical rollback, and recheck `TNSPEC`, BPMP GPU clocks, 25W mode,
EMC, OC3, camera health and the *same* complete benchmark afterward. The
connected Windows machine did **not** enumerate an NVIDIA Force Recovery USB
device; it has only the `docker-desktop` WSL distribution. The Jetson itself
also exposes no `/dev/mtd*` interface for reading QSPI from SSH. Do not stage
capsules, overwrite `extlinux.conf` or reboot into Force Recovery **remotely**
without a USB-linked flashing host: the only management connection would be
lost. References: NVIDIA R36.5 Flashing Support, “To flash only QSPI”; NVIDIA
forum “Use UEFI capsule to switch to super mode without flashing” (DavidDDD,
February 24, 2025); NVIDIA forum “GPU frequency stuck at 624 MHz after
upgrade to R36.5” (April 2026).

For hardware-specific checks:

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config pipeline/production/config.json
```

## Models and enrollment

Production model paths come from the selected config. Compatible names and thresholds can change there. Device TensorRT artifacts are build products, rebuilt when their manifests are stale.

Guided enrollment uses the engine's resident pose model and AdaFace queue. Live AdaFace stays capped at B2; enrollment may use B3/B4 only when measured deadline admission says the batch fits. The current 612 MHz timing evidence is in `jetson/receipts/adaface-batching-20261007.json`.

After detector inference completes, same-frame pose GPU work overlaps TrackTrack CPU association and joins before recognition or publication. This keeps one-frame freshness while using independent CPU/GPU resources; `batch_model_overlap_ms` explains why tracker and pose stage walls no longer add directly to model wall time.

Do not add a new live model owner to solve an enrollment problem.

## Validation

### Device benchmark

```powershell
.\dev.ps1 jetson benchmark run
.\dev.ps1 jetson benchmark run --phase-seconds 8 --warmup-seconds 5
.\dev.ps1 jetson benchmark collect <saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
.\dev.ps1 benchmark compare <reference-run> <candidate-run>
.\dev.ps1 jetson benchmark recover jetson/benchmark/output/<interrupted-run>
```

The runner pauses the pilot and restores its previous service state. It uses the production engine, real cameras, selected models, local recorder and dashboard server, terminal and telemetry. Seeded moving images replace camera pixels after real capture and decode. Actual models run before controlled boxes, landmarks and PAD results set the scene demand. Identity, attendance and recordings use isolated files.

`benchmark/scenarios.json` owns the workload. Each run saves declared and parsed settings, source and model hashes, service state, stage times and resource samples. Comparisons use parsed settings when both runs have them; older results keep their original declarations. Reports show incomplete work and cannot accept another engine's status. Short runs check the runner; they do not establish performance.

Device readings default to **100 ms** and accept `benchmark run --sample-ms 10` or `--sample-ms 50`. The report shows individual stage calls at **1, 10, 50 or 100 ms zoom**, using their actual nanosecond timestamps, not a 1-ms GPU utilization estimate. CPU/GPU/memory plots use only real resource readings and their measured gaps. Nested/parallel stage walls are not additive. Per-process CPU readings are approximately one second apart; 100% means one CPU core. The first process result is unknown until an interval is measured. Older runs can overstate the first warmup process sample because its interval was too short.

New runs save frequent device samples in `resources.jsonl`, slower full engine/recorder/process status in `status.jsonl`, and join them by timestamp when building the report. Both paths record their own thread-CPU and elapsed cost. Older runs remain readable and report unknown sampler cost. The complete [timeline/sampler evidence](receipts/benchmark-timeline-20261008.json) measured frequent sampler CPU at 12.92 ms before this split and 3.29 ms afterward, with 58.75 ms CPU in the separate once-per-second status read. All requested work completed in both runs, but changing the sampler makes their FPS results **non-comparable as a production optimization**. The [detailed stage-trace A/B](receipts/benchmark-tracing-overhead-20261007.json) also showed an 8.2% throughput penalty in a short normal-scene diagnostic. Keep stage traces for diagnosis; use low-overhead production-representative comparisons for throughput decisions. Kernel-only GPU timing requires CUDA events or an NVIDIA profiler.

The [fixed run](receipts/benchmark-fixed-scenario-20261007.json) and its [repeat](receipts/benchmark-repeat-20261007.json) completed 96 enrollment images each, with no recording drops. Phase mean processed rates differed by at most 2.01%; these two runs establish the current engineering reference for the declared workload. Physical cameras delivered about 30 FPS; processing averaged about 17.7–17.9 normal, 10.8–11.1 busy and 5.7 overload per camera. This is not proof of the loaded 30-FPS target or a confidence interval.

Warmup starts after both cameras publish fresh processed frames for this engine. Initialization still has a 180-second limit. Once measurement starts, a stalled camera fails coverage; readiness must not move the phase clock afterward.

Passage coverage requires its actual inference counter to advance in every phase. Reports show the counter difference between that phase's first and last saved samples, plus sampled worker lag. Calls submitted to a stopped worker do not establish completed model work.

The runner checks the selected recording reserve before pausing the pilot. Reports read actual written pairs from the saved timing index and include the effective recorder policy with each setting's config/default source. Comparisons show recorder-policy changes as changed inputs so setting trials stay explicit. A new run refuses to start when an earlier run still needs service recovery. `report.html` shows device load and stage calls over time; one-second and five-second windows help inspect pauses and overlap.

Benchmark `coverage_complete` means that its declared phases, viewers, actual model calls, enrollments and recordings finished. It does **not** establish the separate 30-processed-FPS target or completion of recognition for each unknown track. The `face_fidelity` section shows crop attempts, usable crops, PAD items and face-ID items as separate diagnostic counts. **Do not demand one embedding per usable crop:** several crops can belong to one unknown track before its first identity result; once locked, it should not be repeatedly embedded. `face_acquisition_verified` remains false until track-scoped acquisition and lock retention can be checked, not until PAD count equals crop count.

The command-line summary also prints `loaded_30fps_met` and `acceptance_complete`. These are **acceptance results**, separate from `coverage_complete` (which confirms the historical scenario ran). A prior 30-second overload test counted 7,920 usable crop opportunities but only 50 PAD and 71 AdaFace items: the difference does not prove skipped identity checks without distinct unknown-track IDs, queue ages and lock events. Do not claim a hardware capacity deficit by multiplying all crop opportunities by 30 FPS. Recognition throughput should be tested on first-time unknown tracks after the core camera pipeline has been optimized.

The unchanged `unknown-only-identity-20261008` device run qualified the removal of locked-track periodic embeddings: 96/96 enrollments, 1,012 pairs, no recording drops or failures, and all 65 collected files verified. Measured FPS did not meaningfully change. Future measurements should report *new unknown tracks, time-to-first-PAD, time-to-first-identity, and locked-track retention*, not a PAD/face-ID call for every face crop.

Reports inspect every saved recording manifest for failed or unfinished sessions, including the final short file. Older report results can miss a shutdown encoder error even with zero process exits and zero dropped pairs. Rebuild their reports from the retained manifests before making a complete-recording claim; raw evidence remains unchanged.

Reports distinguish physical camera delivery, unique source images, prepared frames and processed frames. Missing source-rate telemetry stays unknown. A slow prepared-frame counter does not establish a slow physical camera.

New runs trace deliveries for each viewer and camera through the existing writer. Reports show delivered FPS, bytes/bandwidth, source age and gaps including phase boundaries. Each requested client must receive frames. Old runs keep these measurements unknown. Delivery points are events, not stage CPU/GPU costs. Client failures now carry their phase, time and error type; reports separate measured failures from startup retries. Older runs keep per-phase failures unknown. The [viewer check](receipts/benchmark-viewer-delivery-20261007.json) verified one and three viewers with all requested work complete; its 20-second phases are a diagnostic.

Complete [preview-rate](receipts/benchmark-preview-rate-20261007.json) and [JPEG-quality](receipts/benchmark-preview-quality-20261008.json) trials passed. A 15-FPS cap reduced quiet CPU/bandwidth, and JPEG 50 reduced synthetic bandwidth about 35%. Neither established a loaded processing gain. Keep 30 FPS / JPEG 72 until real-frame readability and external delivery support a change; loopback bandwidth alone is insufficient.

The complete [secondary-setting comparison](receipts/benchmark-secondary-settings-20261008.json) keeps preview size 640x360, event recording 15 FPS and enrollment retry 2 seconds. A 320x180 preview saved about 84% of local bandwidth without an established loaded gain. Recording at 5 FPS improved the busy phase about 6% in one comparison, while saving roughly half its event frames. Slower enrollment completed fewer images without a clear gain. All requested work completed, with zero measured client failures. Keep useful detail and timing; the existing degraded recording rate remains available.

Use `benchmark collect` after a run restores its services. It copies the complete synthetic run to `jetson/benchmark/output` on the laptop, verifies every file with SHA-256, then removes only duplicate device videos and raw traces. Device summaries and the collection receipt remain. A failed copy or check retains device evidence; run the same command to retry. After release, a retry checks all source evidence and allows `summary.json` and `report.html` to be rebuilt. Real recordings are outside this command's scope. Read reports and compare runs on the laptop after collection; a device summary without its evidence cannot establish retained recording coverage.

Older closed traces may be gzip-compressed. The report reader accepts either form and comparisons name changed source/model files. Historical laptop copies retain complete videos and measurements.

The local test excludes cloud transport, physical classroom commands, external network delivery and physical camera exposure commands. Recorder and dashboard server clients use the installed systemd CPU, memory and scheduling controls. Their settings stay in the run record. The engine shares the controller process and does not reproduce its separate systemd controls. GPU load is a device total; stage elapsed time does not prove a stage's GPU percentage.

The old `profile` and `capacity` commands are removed. Recorded-video inference remains available through `dev.ps1 validate replay`; exact detector-row tracker comparisons stay with `pipeline/production/tracking/benchmark`. Neither establishes full-device capacity.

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
