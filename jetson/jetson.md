# Jetson operations

This is the operator manual for the SmartCampus Jetson. General engineering rules live in [`../docs/engineering.md`](../docs/engineering.md); all camera hardware, exposure, calibration, and camera-specific troubleshooting live in [`../docs/cameras.md`](../docs/cameras.md).

## Normal workflow

Connection settings are machine-local and belong in ignored `.codex/jetson.env` using `jetson/env.example` as the template.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson plan
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

`jetson deploy` intentionally follows one path every time:

1. verify SSH, checkout, venv, and `src` import;
2. sync the safe source payload while preserving device-local models and credentials;
3. validate the tracked root `config.json` and reuse/build local TensorRT artifacts;
4. refresh SmartCampus user-service launchers;
5. run smoke, acceleration, and physical-camera checks, then wait for the engine to become ready;
6. reload the physical kiosk and Tailscale operator bridge; the fallback VNC desktop remains stopped.

The existing TensorRT engines are reused unless a rebuild is explicitly requested. Production model prep builds/reuses YOLO26n Detect and AdaFace acceleration, and installs the pinned RTMPose-T ONNX artifact at `models/person/rtmpose-t-body7-256x192.onnx` only after SHA-256 verification. A blank Jetson or intentional model refresh can transfer the large model payload with `-WithModels -ForceLarge`; normal deploys do not resend those files.

When the device checkout contains recovered or device-local source work that must not be flattened by a normal `rsync --delete`, use selective sync and inspect the plan first:

```powershell
.\dev.ps1 jetson plan -Only 'src/smartcampus/edge/run.py,src/smartcampus/edge/engine.py'
.\dev.ps1 jetson sync -Only 'src/smartcampus/edge/run.py,src/smartcampus/edge/engine.py'
```

Selective `-Only` sync copies only the named paths and does not delete files outside that payload.

## Services and displays

The normal appliance runs five user services; two additional VNC units stay installed but stopped for fallback use:

| Service | Responsibility |
|---|---|
| `smartcampus-telemetry.service` | bounded operational health history |
| `smartcampus-engine.service` | production cameras, inference, identity/enrollment, doorway state, IPC |
| `smartcampus-recorder.service` | low-priority rolling context and event recordings from preview/status IPC |
| `smartcampus-remote.service` | Tailscale-only operator bridge for status, controls, and the existing 640×360 annotated previews |
| `smartcampus-kiosk.service` | physical 1024×600 kiosk client on `DISPLAY=:0` |
| `smartcampus-operator-display.service` | fallback Xvfb/X11 + x11vnc desktop on `DISPLAY=:1`; disabled normally |
| `smartcampus-operator.service` | fallback PySide operator inside that VNC desktop; disabled normally |

The remote bridge never opens a camera or model. It reads the same latest-only preview/status IPC as the other clients and JPEG-encodes previews only while a remote viewer is actively requesting them. It binds to the Jetson's Tailscale IPv4 address by default, so normal monitoring does not require Xvfb, a Jetson-side operator UI, or VNC. The operator `Health` tab is intentionally regression-oriented rather than a generic green/red summary: **Cycle / Throughput** shows the exact scheduler wait + dispatched hot-path wall, **Hot Path / Batch** partitions that dispatched wall into manifest, model, exposure, preview handoff, recording, passage, and an explicit residual, and **Model Pipeline** partitions model wall into YOLO, RTMPose, tracking, recognition, and its own residual. Camera preparation is labelled parallel work and background publisher/remote/recorder timings are labelled off-hot-path so operators do not accidentally add nested or asynchronous work into the cycle total. The `Trace` tab carries the full current/p50/p95 table, including RTMPose preprocess/inference/postprocess, recording hot-path and worker timings, and remote JPEG transport; known hot-path timing limits are highlighted amber/red.

From the configured Windows laptop, install the user-level launcher once with `client/install_command.ps1`, then open the operator from any terminal:

```powershell
smartcampus
```

The launcher resolves the current Jetson host from `.codex/jetson.env`; the repo-local equivalent remains `.\dev.ps1 desktop --remote <jetson-tailscale-ip-or-magicdns-name>`.

Remote preview transport uses one continuous framed JPEG stream per camera rather than a request per frame. The qualified 640×360 setting is 30 FPS at JPEG quality 72: a live two-camera Tailscale test delivered about 29.8 FPS per stream while the bridge used about 16% of one CPU core and the engine remained at 30 paired FPS. The bridge only encodes while a viewer is connected and runs at `Nice=15` / low CPU weight, so inference wins under contention. The physical kiosk is also qualified at 30 FPS; its measured CPU cost was about 13% of one core.

Optional bridge settings live in `~/.config/smartcampus/remote.env`. `SMARTCAMPUS_REMOTE_TOKEN` adds a bearer token on top of tailnet access; set the same value in the laptop environment before launching the client.

VNC remains available for unusual debugging:

```powershell
.\dev.ps1 jetson vnc
.\dev.ps1 jetson desktop stop-operator
.\dev.ps1 jetson vnc screen
.\dev.ps1 jetson desktop status
```

`vnc` starts the fallback operator desktop on demand before opening TigerVNC. `desktop stop-operator` releases its Xvfb/x11vnc/PySide resources again. `vnc screen` mirrors the physical display for visual verification.

## Health and logs

Use the single health command first:

```powershell
.\dev.ps1 jetson health
```

It checks expected services, engine/IPC state, current telemetry, remote-access endpoints, process memory, and recent service failures. A healthy deployment must report a running engine and fresh telemetry.

For direct status inspection:

```powershell
.\dev.ps1 jetson exec "cat /dev/shm/smartcampus/status.json"
```

For a deeper read-only resource, clock, cgroup, and kernel snapshot:

```powershell
.\dev.ps1 jetson diagnose
```

To verify that engine and client restarts remain isolated without remembering internal service commands:

```powershell
.\dev.ps1 jetson verify-restarts
```

`smartcampus-telemetry.service` stores only an allowlisted operational summary in `~/.local/state/smartcampus/telemetry/engine-health.jsonl`. It must never persist identities, tracks, passage events, frames, or images. Missing or stale telemetry is a health failure.

## Automatic recording

`smartcampus-recorder.service` is an IPC client only. It must never open a camera, load an inference model, or make the engine wait. The engine publishes a dedicated clean 960×540 recording stream from each already-owned 1920×1080 processed frame, plus exact same-frame track/pose metadata. This is a true half-scale image, not an upscale of the 640×360 display preview. Shared-memory publication is latest-only so a slow recorder cannot backlog the engine. systemd additionally limits the recorder to 50% of one CPU, `SCHED_IDLE`/nice 19 CPU scheduling, low CPU/I/O weights, idle I/O scheduling, no swap allocation, at most 32 tasks, and a 320 MiB hard memory ceiling so recording loses resources before inference does. Do not pin it to a CPU: production capture and inference deliberately migrate across all six Orin Nano CPU cores, so affinity would reserve less useful capacity instead of consuming whichever core is actually idle.

The default policy is:

- 2 fps paired rolling context in 5-minute chunks while the doorway is idle;
- 15 fps paired 960×540 event capture while a doorway-relevant posed track is present or a passage is pending, confirmed, or expires, plus 10 seconds of post-roll; far inside classroom tracks do not promote the recorder merely because FastTracker can see them;
- event video rotates every 60 seconds inside one logical event group. Plain `mp4v` MP4 is not readable until the writer closes, so shorter event chunks bound abrupt power-loss exposure without paying the much higher CPU cost of fragmented software encoding;
- only the immediately preceding background chunk is promoted when an event begins, so pre-event context is bounded to at most one 5-minute low-rate chunk;
- a warning state caps event recording at 5 fps; because video-file FPS is fixed at writer creation, a health-rate change rotates the file so playback timing remains truthful;
- camera-ring backpressure, sustained low engine throughput, critical memory pressure, or 70 °C thermals suspend recording for a cooldown;
- retention budgets are 16 GiB background, 16 GiB promoted context, and 48 GiB events, with a 48 GiB filesystem free-space floor. Cleanup removes background first, then context, then events. New completed manifests cache payload byte size, and the default retention walk is every 30 minutes to avoid repeatedly crawling thousands of video files.

Keep the recorder on the current `mp4v` writer unless a new Jetson qualification proves otherwise. The production balance is **960×540 at 15 FPS for events**: the direct two-stream recorder path wrote exactly 450 pairs in 30 seconds with zero drops and 450/450 exact frame/metadata matches while the engine remained at 30 pairs/s. The actual low-priority `smartcampus-recorder.service` then sustained ~15.05 FPS steady-state with zero drops under its existing 50%-of-one-core quota. A 120-second full live soak with the 960×540 source continuously active held 60 combined FPS / 29.967 paired FPS, no service/camera restarts, OC3 24→24, ~11.06 W max board power, ~59.8 °C max temperature, and ~1.90 GiB minimum available RAM.

Do not reconstruct per-frame evidence from `status.json`: engine status is intentionally much slower than recording cadence. The recording IPC carries the exact recognition snapshots atomically with each frame; recent legacy event files matched status to only ~0–0.8% of samples, while the new path matched every checked sample. Pre-roll stays as already-compressed 2 fps disk chunks rather than raw/compressed RAM buffering. Sampling uses a phase-aligned clock; when A/B publish a few milliseconds apart it retries the same due slot until both have advanced, then advances the phase, so it does not accumulate drift or emit catch-up bursts.

1280×720 was measured and not promoted: good-quality downsampling from 1920×1080 cost several milliseconds per camera (~3.65/6.58 ms p50/p95 with `INTER_LINEAR`, ~5.0/8.05 ms with `INTER_AREA`), whereas the exact-half 960×540 `INTER_AREA` path was ~0.65/0.87 ms in isolation and ~1.1/1.7 ms in the integrated engine. Nearest-neighbor made 720p cheap but introduced the wrong aliasing trade for evidence video. Fragmented MPEG-4 MP4 was readable while still open, but two 960×540 streams consumed ~74% of one CPU core, exceeding the recorder's 50% quota. The current Jetson image exposes neither `nvv4l2h264enc` nor `nvv4l2h265enc`, so there is no qualified low-cost hardware H.264/H.265 path today.

Device-local overrides live in `~/.config/smartcampus/recorder.env`. `SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS` defaults to the qualified 60-second event chunk duration (minimum 30 seconds). If `SMARTCAMPUS_RECORDING_ROOT` is unset, the recorder uses `/mnt/smartcampus-recordings/automatic` only when `/mnt/smartcampus-recordings` is a writable mounted filesystem; otherwise it falls back to `output/automatic_recordings` on the current filesystem. The current Orin has no second recording SSD mounted, so production currently falls back to the system NVMe; there was ~163 GiB free during this audit. Mount a dedicated recording SSD at `/mnt/smartcampus-recordings` when available to move long-term recording I/O off the system disk without changing code.

Inspect the recorder independently:

```bash
systemctl --user status smartcampus-recorder.service
cat ~/.local/state/smartcampus/recorder/status.json
journalctl --user -u smartcampus-recorder.service -n 100 --no-pager
```

The recorder state file is operational status for the recorder itself; it is not written by the telemetry service. `dev.ps1 jetson health` treats a stale recorder state as a health failure.

## Acceleration and hardware checks

Normal deploy performs these automatically. Run them directly only when diagnosing the device:

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config config.json
```

Do not trust a performance comparison until TensorRT/CUDA availability has been verified. Camera diagnostics require temporary exclusive ownership of the UVC devices; see [`../docs/cameras.md`](../docs/cameras.md) before changing camera behavior.

## Power and memory safety

The current controlled performance profile uses:

- NVIDIA supported 25 W mode;
- `nvfancontrol` cool profile;
- GPU fixed at `918 MHz`, NVIDIA's stock maximum for Orin Nano 8 GB Super 25 W mode;
- EMC `3199 MHz`;
- CPU governor `performance` with a reversible `1728 MHz` maximum-frequency
  ceiling while the SmartCampus lease is active; CPU idle remains enabled;
- engine systemd bounds of 6 GiB high / 6.5 GiB maximum;
- `MALLOC_ARENA_MAX=2`;
- `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.80,max_split_size_mb:128`.

Do not select the MAXN_SUPER-only `1020 MHz` GPU point for production. It was faster on ordinary hard replay, but the rare 30-track / 12-pose / 6-face synthetic hard-limit caused six OC3 events in one short run and triggered automatic restoration. Fixed 918 MHz completed 100 iterations of that same hard-limit case without a new OC3. OC3 is cumulative, so compare its count before and after every performance qualification. The runtime 918 MHz lease falls back to 816 MHz after a first new OC3; another OC3 at the fallback point restores the complete pre-lease clock state.

The performance lease snapshots and restores the exact previous CPU governors
and maximum-frequency ceilings. The selected nvpmodel remains `25W`, with one
controlled reversible override of the CPU maximum to 1728 MHz; GPU is fixed at
918 MHz and EMC at 3199 MHz. A first new OC3 causes a GPU-only fallback to the
qualified 816 MHz point. A further OC3 causes full restoration. The lease also
fully restores if sampled board input power exceeds 25 W or CPU/GPU temperature
reaches 70 C. Do not add periodic
`torch.cuda.empty_cache()` or full garbage collection to the frame loop as a
memory workaround.

## Model/checkpoint maintenance

The canonical live stack is YOLO26n Detect -> FastTracker -> RTMPose-T -> pose-derived face alignment -> AdaFace. `bash jetson/deploy/prepare_models.sh` is the supported device preparation path; it builds/reuses local acceleration artifacts referenced by the tracked root `config.json`. It does not generate a second production config.

Hosted phone enrollment deliberately keeps SCRFD as its enrollment-only face detector. Browser MediaPipe landmarks are capture guidance, not persisted biometric features. For each selected pose the browser encodes the high-quality source JPEG and a max-720px processing JPEG directly from the same capture canvas. Convex/R2 verifies the source as the canonical provenance/rebuild data and, under the default `ENROLLMENT_SOURCE_RETENTION=retain` policy, retains both the source and processing derivative. The Jetson normally downloads the much smaller processing derivative and automatically falls back to the verified source if the derivative is missing, corrupt, unsupported, or fails the enrollment gates. Nothing is deleted unless the explicit purge policy is enabled.

Enrollment uses the SHA-256-pinned `models/face/scrfd_10g_320_batch.onnx` dynamic-batch artifact. Production deliberately caps SCRFD at B2: seven frames run B2+B2+B2+B1, with CPU input prep and SCRFD decode/NMS/alignment outside the live engine's GPU slot. AdaFace enrollment also runs B2+B2+B2+B1 even though its TensorRT engine supports B1..B4. The low-priority queue is serviced only when no fresh A+B batch or deferred live identity batch is ready, so harder live scenes delay enrollment instead of letting enrollment build camera backlog. A real seven-frame concurrent enrollment kept both cameras at 30 FPS, OC3 unchanged, and completed 7/7.

The operator Enrollment tab can suspend or resume an identity with the checkbox beside its label. Suspension is immediate for future matching but non-destructive: embeddings, verified source provenance, and the profile thumbnail remain stored, and re-enrollment preserves the suspended state. Use **Delete** only when the identity should be tombstoned and removed. Cloud-backed toggles are written to Convex first and then applied to the live local matcher so the state survives restarts and identity convergence.

Face embeddings are tied to the checkpoint and preprocessing contract. Do not point the engine at a new AdaFace checkpoint while keeping embeddings produced by a different checkpoint/color contract.

Before a WebFace12M rebuild, audit that active identity source media is still readable:

```bash
python jetson/maintenance/migrate_adaface_webface12m.py --audit-sources
```

The migration is fail-closed: missing or corrupt source media prevents the cutover. To apply an authorized rebuild, stop only the engine, run the migration, then restart it:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/maintenance/migrate_adaface_webface12m.py --apply
systemctl --user start smartcampus-engine.service
```

The legacy global reset is not a normal checkpoint-change tool. Use it only for an explicitly authorized full identity reset:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/maintenance/reset_enrollment_identities.py --apply --confirm DELETE_ALL_IDENTITIES
systemctl --user start smartcampus-engine.service
```

After any checkpoint change, revalidate genuine, impostor, and liveness behavior with independent replay data before treating the matcher as production-ready.

## Soak qualification

For long production qualification:

```powershell
.\dev.ps1 jetson soak `
  --duration-hours 18 `
  --interval-seconds 10 `
  --output output/soak/production-18h.json
```

The soak command exits nonzero when a gate fails. It measures paired throughput
against the engine's configured target, requires both TensorRT runtimes, compares
independent early/late windows, and counts only counter increments observed during
the qualification run.

A production soak should fail on any of these conditions:

- engine restart, OOM/NvMap/CUDA failure, CPU inference fallback, or new OC3;
- unbounded queue or memory growth;
- stable engine RSS growth greater than 256 MiB;
- final 30-minute detector p50 more than 15% worse than the first stable window;
- final normalized combined FPS below 90% of the initial stable value;
- measured board input power above 25 W;
- sustained temperature at or above 70 °C;
- camera-reader restart, camera reconnect, or any non-connected camera sample;
- service memory growth above its bounded role-specific allowance.

When qualifying enrollment changes, also verify that enrollment becomes matchable without an engine restart, live throughput returns to baseline, and the live engine remains the only GPU/model owner.

Historical benchmark/soak reports belong in generated `output/` or Git history; this manual keeps only the current acceptance criteria.

## Recorded workload qualification

Run fixed recorded workloads on the Jetson through the canonical production
batch implementation:

```powershell
.\dev.ps1 jetson profile `
  --manifest bench/workloads.json `
  --config config.json `
  --registry data/runtime/enrollment_registry.json `
  --output-dir output/profile/current
```

Each workload may declare scene-coverage requirements (simultaneous tracks,
overlapping boxes, and face-batch size) plus throughput, latency, temperature,
and memory bounds. When `--target-label` is supplied, requirements can also
protect candidate, accepted-frame, and accepted-track counts without storing
the identity label in the tracked manifest. The command saves evidence before
exiting nonzero on a missed gate, so a clip labelled as crowded cannot silently
qualify an empty scene.

For controlled GPU-clock work, `--gpu-profiles balanced boosted` retains the
612/816 MHz historical control points, while `--gpu-profiles turbo` tests fixed
918 MHz. `--gpu-profiles maxn-gpu --nvpmodel-profile maxn-super` is an
experimental 1020 MHz rejection/diagnostic probe only. The `adaptive`,
`adaptive-wmark`, and `adaptive-ondemand` profiles are
diagnostic governor experiments, not production modes. The profiler holds CPU
and EMC state constant and rejects clock/input/resource mismatches.

The reusable rare-overload stress case is:

```bash
python bench/synthetic_compute.py scenario \
  --preset hard-limit \
  --gpu-profile turbo \
  --output output/benchmarks/hard-limit.json
```

`hard-limit` models 30 tracked people, 12 pose jobs, and 6 face/AdaFace jobs.
Use it to expose OC3/throttling and worst-case compute behavior; do not treat its
latency as the ordinary 30-FPS production acceptance target.

For an **experimental CPU-headroom check** on an Orin Nano Super, the profiler
can still compare stock 25 W and MAXN_SUPER nvpmodel modes while leaving the
SmartCampus GPU lease at 816 MHz:

```powershell
.\dev.ps1 jetson profile --workload-names hard_session4_entry --gpu-profiles boosted --runs-per-workload 2 --nvpmodel-profile 25w --output-dir output/profile/cpu-25w
.\dev.ps1 jetson profile --workload-names hard_session4_entry --gpu-profiles boosted --runs-per-workload 2 --nvpmodel-profile maxn-super --output-dir output/profile/cpu-maxn-super
```

The profiler stops the engine before changing nvpmodel, records CPU max/current
frequencies in the replay evidence, refuses a mode change that asks for a reboot,
and restores the exact previous nvpmodel mode before restarting production.
MAXN_SUPER itself is not the production setting: device A/B showed that 25 W
nvpmodel plus the reversible 1728 MHz CPU ceiling gives essentially the same CPU
benefit. GPU qualification is independent: production now uses the 25 W mode's
918 MHz GPU maximum. The MAXN_SUPER-only 1020 MHz point improved ordinary hard
replay but produced six OC3 events in the 30-track/12-pose/6-face hard-limit test,
so it remains excluded.
Reject any new OC3, power, thermal, or stability regression.

## Recovery

Capture children are expected to recover independently. Restart the complete engine only for an unrecoverable engine/GPU/model fault:

```bash
systemctl --user restart smartcampus-engine.service
journalctl --user -u smartcampus-engine.service -n 200 --no-pager
```

If the engine reports offline while its systemd service is active, inspect the fatal error/status first. Do not launch a second camera/model process beside the production engine.

The remote bridge and kiosk can be restarted independently without changing the engine PID/model ownership:

```bash
systemctl --user restart smartcampus-remote.service
systemctl --user restart smartcampus-kiosk.service
```

The fallback VNC operator can likewise be started or stopped without restarting inference:

```bash
systemctl --user start smartcampus-operator-display.service smartcampus-operator.service
systemctl --user stop smartcampus-operator.service smartcampus-operator-display.service
```

For remote work, Tailscale should report a direct peer path:

```powershell
tailscale ping <jetson-tailscale-ip>
```

`via <public-ip>:41641` is direct peer-to-peer; `via DERP(...)` is a relay and
may add substantial latency. Devices at home and school are not on one LAN even
when they are in the same city, so their `192.168.*` addresses cannot normally
reach each other. The Jetson helpers minimize WAN overhead by streaming each
remote command through one SSH session and packaging normal source syncs as one
small compressed archive.

Offline point-to-point links:

- direct Ethernet: Windows `192.168.77.1`, Jetson `192.168.77.2`;
- NVIDIA USB/RNDIS: Windows `192.168.55.100`, Jetson `192.168.55.1`.

Do not configure a gateway on either point-to-point profile.
