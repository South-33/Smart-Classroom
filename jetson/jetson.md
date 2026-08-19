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

1. verify SSH, checkout, venv, and `pipeline/src` import;
2. sync the safe source payload while preserving device-local models and credentials;
3. regenerate ignored `.codex/jetson_production_config.json`;
4. refresh SmartCampus user-service launchers;
5. run smoke, acceleration, and physical-camera checks, then wait for the engine to become ready;
6. reload kiosk and operator clients.

The existing TensorRT engines are reused unless a rebuild is explicitly requested. Production model prep builds/reuses YOLO26n Detect and AdaFace acceleration, and installs the pinned RTMPose-T ONNX artifact at `pipeline/models/person/rtmpose-t-body7-256x192.onnx` only after SHA-256 verification. A blank Jetson or intentional model refresh can transfer the large tracked checkpoint payload with `-WithPipelineModels -ForceLarge`; normal deploys do not resend those files.

When the device checkout contains recovered or device-local source work that must not be flattened by a normal `rsync --delete`, use selective sync and inspect the plan first:

```powershell
.\dev.ps1 jetson plan -Only 'pipeline/run.py,pipeline/src/smartcampus/edge/engine.py'
.\dev.ps1 jetson sync -Only 'pipeline/run.py,pipeline/src/smartcampus/edge/engine.py'
```

Selective `-Only` sync copies only the named paths and does not delete files outside that payload.

## Services and displays

The Jetson runs six user services:

| Service | Responsibility |
|---|---|
| `smartcampus-telemetry.service` | bounded operational health history |
| `smartcampus-engine.service` | production cameras, inference, identity/enrollment, doorway state, IPC |
| `smartcampus-recorder.service` | low-priority rolling context and event recordings from preview/status IPC |
| `smartcampus-kiosk.service` | physical 1024×600 kiosk client on `DISPLAY=:0` |
| `smartcampus-operator-display.service` | independent Xvfb/XFCE desktop on `DISPLAY=:1` |
| `smartcampus-operator.service` | operator client inside the independent desktop |

The independent operator desktop prevents remote window management from disturbing the physical kiosk.

```powershell
.\dev.ps1 jetson vnc
.\dev.ps1 jetson vnc screen
.\dev.ps1 jetson desktop status
.\dev.ps1 jetson desktop logs
```

`vnc` opens the independent operator session. `vnc screen` mirrors the physical display for visual verification.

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

`smartcampus-recorder.service` is an IPC client only. It must never open a camera, load an inference model, or make the engine wait. The service records the existing annotated 640×360 preview streams and matching status observations with a queue of two pairs. systemd additionally limits it to 50% of one CPU, `SCHED_IDLE`/nice 19 CPU scheduling, low CPU/I/O weights, idle I/O scheduling, no swap allocation, at most 32 tasks, and a 320 MiB hard memory ceiling so recording loses resources before inference does. Do not pin it to a CPU: production capture and inference deliberately migrate across all six Orin Nano CPU cores, so affinity would reserve less useful capacity instead of consuming whichever core is actually idle.

The default policy is:

- 2 fps paired rolling context in 5-minute chunks while the doorway is idle;
- 20 fps paired event capture while a doorway-relevant posed track is present or a passage is pending, confirmed, or expires, plus 10 seconds of post-roll; far inside classroom tracks do not promote the recorder merely because FastTracker can see them;
- event video rotates every 5 minutes inside one logical event group so a crash or power loss cannot strand hours of footage in one unfinalized MP4;
- only the immediately preceding background chunk is promoted when an event begins, so pre-event context is bounded to at most one 5-minute low-rate chunk;
- a warning state caps event recording at 5 fps; because video-file FPS is fixed at writer creation, a health-rate change rotates the file so playback timing remains truthful;
- camera-ring backpressure, sustained low engine throughput, critical memory pressure, or 70 °C thermals suspend recording for a cooldown;
- retention budgets are 16 GiB background, 16 GiB promoted context, and 48 GiB events, with a 48 GiB filesystem free-space floor. Cleanup removes background first, then context, then events. New completed manifests cache payload byte size, and the default retention walk is every 30 minutes to avoid repeatedly crawling thousands of video files.

Keep the recorder on the existing `mp4v` writer unless a new Jetson qualification proves otherwise. It consumes the same already-annotated 640×360 shared previews as the display clients and stores exact track/pose status separately in `samples.jsonl`; do not add a second clean-video render path merely to hide pose overlays unless review quality proves the extra copy/render is worth it. A live two-stream writer sweep while inference stayed at 30 pairs/s measured zero writer drops at 10/20/24 fps; process CPU was about 13%/24%/28% of one core respectively, so 20 fps is the qualified event balance. The older 960×540 H.264 experiments were substantially more CPU-expensive and reduced engine throughput, so they remain rejected. Pre-roll stays as already-compressed 2 fps disk chunks rather than raw/compressed RAM buffering. Sampling uses a phase-aligned clock that skips missed slots rather than bursting to catch up, preventing loop jitter from accumulating into long-recording playback drift.

Device-local overrides live in `~/.config/smartcampus/recorder.env`. `SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS` overrides the 300-second event chunk duration (minimum 30 seconds); keep the qualified default unless a different value is tested on-device. If `SMARTCAMPUS_RECORDING_ROOT` is unset, the recorder uses `/mnt/smartcampus-recordings/automatic` only when `/mnt/smartcampus-recordings` is a writable mounted filesystem; otherwise it falls back to `output/automatic_recordings` on the current filesystem. Mount a dedicated recording SSD at `/mnt/smartcampus-recordings` to move recording I/O off the system SSD without changing code.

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
python jetson/tools/check_runtime_acceleration.py
python jetson/tools/camera_diagnostics.py --config .codex/jetson_production_config.json
```

Do not trust a performance comparison until TensorRT/CUDA availability has been verified. Camera diagnostics require temporary exclusive ownership of the UVC devices; see [`../docs/cameras.md`](../docs/cameras.md) before changing camera behavior.

## Power and memory safety

Production qualification uses:

- NVIDIA supported 25 W mode;
- `nvfancontrol` cool profile;
- GPU ceiling `816 MHz`;
- EMC `3199 MHz`;
- CPU DVFS/idle enabled;
- engine systemd bounds of 6 GiB high / 6.5 GiB maximum;
- `MALLOC_ARENA_MAX=2`;
- `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.80,max_split_size_mb:128`.

Never select the 918 MHz GPU profile for SmartCampus validation. OC3 is cumulative, so compare its count before and after a performance run; a new OC3 event invalidates the run.

The opt-in performance lease may set CPU governors to `performance`, but it must restore the exact previous governors and must not alter the validated GPU/EMC boundary. Do not add periodic `torch.cuda.empty_cache()` or full garbage collection to the frame loop as a memory workaround.

## Model/checkpoint maintenance

The canonical live stack is YOLO26n Detect -> FastTracker -> RTMPose-T -> pose-derived face alignment -> AdaFace. `bash jetson/tools/prepare_production_models.sh` is the supported device preparation path; it regenerates `.codex/jetson_production_config.json` from the tracked portable config and preserves the previous YOLO-Pose stack only as rollback evidence/artifacts, not as the normal runtime contract.

Face embeddings are tied to the checkpoint and preprocessing contract. Do not point the engine at a new AdaFace checkpoint while keeping embeddings produced by a different checkpoint/color contract.

Before a WebFace12M rebuild, audit that active identity source media is still readable:

```bash
python jetson/tools/migrate_adaface_webface12m.py --audit-sources
```

The migration is fail-closed: missing or corrupt source media prevents the cutover. To apply an authorized rebuild, stop only the engine, run the migration, then restart it:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/tools/migrate_adaface_webface12m.py --apply
systemctl --user start smartcampus-engine.service
```

The legacy global reset is not a normal checkpoint-change tool. Use it only for an explicitly authorized full identity reset:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/tools/reset_enrollment_identities.py --apply --confirm DELETE_ALL_IDENTITIES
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
  --manifest pipeline/evaluation/profile.example.json `
  --config .codex/jetson_production_config.json `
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

For a controlled GPU-clock sensitivity check, add
`--gpu-profiles balanced boosted --runs-per-workload 2`. The profiler pairs and
counterbalances 612/816 MHz runs while holding CPU and EMC state constant; it
rejects the comparison if any workload, clock, input hash, or resource invariant
does not match.

## Recovery

Capture children are expected to recover independently. Restart the complete engine only for an unrecoverable engine/GPU/model fault:

```bash
systemctl --user restart smartcampus-engine.service
journalctl --user -u smartcampus-engine.service -n 200 --no-pager
```

If the engine reports offline while its systemd service is active, inspect the fatal error/status first. Do not launch a second camera/model process beside the production engine.

The operator and kiosk can be restarted independently without changing the engine PID/model ownership:

```bash
systemctl --user restart smartcampus-operator.service
systemctl --user restart smartcampus-kiosk.service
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
