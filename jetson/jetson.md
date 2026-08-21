# Jetson operations

Use this file for deploying, checking, and recovering the SmartCampus Jetson. Camera behavior lives in [`../docs/cameras.md`](../docs/cameras.md). Inference design decisions live in [`../docs/engineering.md`](../docs/engineering.md).

## Normal workflow

Machine-specific connection settings belong in ignored `.codex/jetson.env`. Start from `jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson plan
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

`jetson deploy` does the normal work in one path:

1. checks SSH, the remote checkout, the Python environment, and package imports;
2. syncs tracked source while preserving device-local models and credentials;
3. validates root `config.json` and prepares local TensorRT artifacts;
4. refreshes SmartCampus user services;
5. runs readiness, acceleration, and physical-camera checks;
6. waits for the engine to become healthy, then reloads the terminal UI and remote bridge.

Normal deploys reuse existing model artifacts. A blank device or intentional model refresh can transfer models with `-WithModels -ForceLarge`.

Use selective sync only when the remote checkout contains work that a normal delete-sync must not touch:

```powershell
.\dev.ps1 jetson plan -Only 'pipeline/src/smartcampus/runtime/run.py,pipeline/src/smartcampus/runtime/engine.py'
.\dev.ps1 jetson sync -Only 'pipeline/src/smartcampus/runtime/run.py,pipeline/src/smartcampus/runtime/engine.py'
```

Selective sync copies the named paths and does not delete anything outside that set.

## Services

The normal appliance runs these user services:

| Service | Job |
| --- | --- |
| `smartcampus-telemetry.service` | bounded health history only |
| `smartcampus-engine.service` | cameras, inference, enrollment sync, passage state, IPC |
| `smartcampus-recorder.service` | low-priority automatic recording from engine IPC |
| `smartcampus-remote.service` | Tailscale UI bridge |
| `smartcampus-terminal.service` | physical 1024x600 terminal UI |

Two VNC services are installed but normally stopped:

| Service | Job |
| --- | --- |
| `smartcampus-desktop-display.service` | fallback Xvfb and x11vnc desktop display |
| `smartcampus-desktop-ui.service` | fallback PySide desktop UI on that display |

The engine is the only process allowed to own cameras or live models. Remote access, the terminal UI, recording, and telemetry are clients.

Install the laptop launcher once:

```powershell
powershell -File ui/remote/install_command.ps1
smartcampus
```

The repo-local equivalent is:

```powershell
.\dev.ps1 desktop --remote <jetson-tailscale-ip-or-name>
```

Optional remote bridge settings live in `~/.config/smartcampus/remote.env`. `SMARTCAMPUS_REMOTE_TOKEN` adds a bearer token on top of tailnet access.

For VNC debugging:

```powershell
.\dev.ps1 jetson vnc
.\dev.ps1 jetson vnc screen
.\dev.ps1 jetson desktop status
.\dev.ps1 jetson desktop stop
```

## Health and logs

Start with:

```powershell
.\dev.ps1 jetson health
```

It checks service state, engine IPC, telemetry freshness, remote access, process memory, and recent failures.

Useful direct checks:

```powershell
.\dev.ps1 jetson readiness
.\dev.ps1 jetson exec "cat /dev/shm/smartcampus/status.json"
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson verify-restarts
```

Telemetry is stored at `~/.local/state/smartcampus/telemetry/engine-health.jsonl`. It may contain bounded health data only. It must not contain identities, tracks, passage events, frames, or images.

## Automatic recording

The recorder reads the clean 960x540 recording IPC stream and exact same-frame metadata. It does not open cameras or load models.

Current policy:

- 2 FPS paired background context in 5-minute chunks;
- 15 FPS paired event recording while doorway activity or passage state needs it;
- 10 seconds of event post-roll;
- 60-second event chunks so an abrupt power loss cannot lose an arbitrarily long open MP4;
- at most one preceding background chunk promoted as pre-event context;
- warning mode caps event recording at 5 FPS;
- camera-ring pressure, low engine throughput, critical memory pressure, or 70 C thermals suspend recording for a cooldown;
- retention budgets are 16 GiB background, 16 GiB promoted context, and 48 GiB events;
- cleanup keeps at least 48 GiB free on the recording filesystem.

The service is deliberately weak compared with inference. It has a 50% CPU quota, idle scheduling, low CPU and I/O weight, no swap, at most 32 tasks, and a 320 MiB memory limit.

Keep `mp4v` unless a new Jetson test proves a cheaper reliable encoder. Two 960x540 event streams have sustained about 15 FPS with zero checked drops while the engine held 30 paired FPS. 1280x720 resize cost several milliseconds per camera. Fragmented MP4 and software H.264 used too much CPU. The current Jetson image does not expose a qualified low-cost hardware H.264 or H.265 encoder.

Do not join recording frames against `status.json`. The recording IPC already carries exact metadata with each frame.

Recorder overrides live in `~/.config/smartcampus/recorder.env`. If `SMARTCAMPUS_RECORDING_ROOT` is unset, the service uses `/mnt/smartcampus-recordings/automatic` when that mount exists and is writable. Otherwise it uses `output/automatic_recordings` on the system disk.

Inspect it directly with:

```bash
systemctl --user status smartcampus-recorder.service
cat ~/.local/state/smartcampus/recorder/status.json
journalctl --user -u smartcampus-recorder.service -n 100 --no-pager
```

## Hardware and performance profile

Normal deploy runs the hardware checks. Run them directly only for diagnosis:

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config config.json
```

The qualified production profile is:

| Setting | Value |
| --- | --- |
| nvpmodel | NVIDIA 25 W mode |
| fan | `nvfancontrol` cool profile |
| GPU | fixed 918 MHz |
| EMC | 3199 MHz |
| CPU | `performance` governor with reversible 1728 MHz max while the lease is active |
| engine memory | 6 GiB high, 6.5 GiB max |
| allocator | `MALLOC_ARENA_MAX=2` |
| PyTorch CUDA allocator | `garbage_collection_threshold:0.80,max_split_size_mb:128` |

The runtime lease restores the exact previous CPU state when it exits. OC3 handling is deliberately staged so one electrical transient cannot throw the GPU back onto low DVFS clocks while the engine is still busy: the first new OC3 drops 918 -> 816 MHz, the second drops 816 -> the qualified fixed 612 MHz baseline, and a third new OC3 restores the full pre-lease clock state. CPU/EMC stay leased through the 816 and 612 MHz stages. The lease also restores immediately if sampled board input exceeds 25 W or CPU/GPU temperature reaches 70 C.

Do not use the MAXN_SUPER-only 1020 MHz GPU point in production. It was faster on ordinary hard replay but added six OC3 events in the 30-track, 12-pose, 6-face hard-limit stress. Fixed 918 MHz completed the same 100-iteration stress without a new OC3.

Real production has still tripped OC3 at fixed 918 MHz even while sampled board power was only about 12 W and thermals were moderate, so the trigger is transient rail current, not sustained load. Canonical replay and the hard-limit capacity stress never reproduce it; only live traffic has. Each trip latches the engine to 816 MHz until the next engine restart, which is accepted: after the prepared pose grid input path, 816 MHz still meets every throughput and latency gate. Auto-recovery from the latch was considered and rejected for now; see the decision table in `docs/engineering.md`.

Do not use `torch.cuda.empty_cache()` or full garbage collection in the frame loop as a memory fix.

## Models and enrollment

The live path is:

```text
YOLO26n Detect -> FastTracker -> 640x640 YOLO26n-pose grid -> pose face crop -> AdaFace
```

`jetson/deploy/prepare_models.sh` prepares the device-local model artifacts used by root `config.json`, including the static B1 TensorRT `yolo26n-pose.engine`. It must not create another production config.

Phone enrollment uses SCRFD only for the seven guided enrollment frames. The browser uploads a source JPEG and a max-720px processing copy. R2 verifies the source before enrollment can commit. The Jetson normally downloads the small derivative and retries from the verified source when needed.

Enrollment SCRFD and AdaFace run B2+B2+B2+B1 and yield between GPU calls. Fresh A+B camera work and deferred live AdaFace work always take priority.

Suspending an identity is non-destructive. Delete only when the identity should be tombstoned and removed.

Embeddings belong to the model and preprocessing contract that created them. Do not change the AdaFace checkpoint while keeping incompatible embeddings.

Audit source media before a WebFace12M rebuild:

```bash
python jetson/maintenance/migrate_adaface_webface12m.py --audit-sources
```

Apply an authorized rebuild with the engine stopped:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/maintenance/migrate_adaface_webface12m.py --apply
systemctl --user start smartcampus-engine.service
```

The full identity reset is destructive and is not a normal model migration tool:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/maintenance/reset_enrollment_identities.py --apply --confirm DELETE_ALL_IDENTITIES
systemctl --user start smartcampus-engine.service
```

## Validation on the Jetson

Run the current recorded workloads:

```powershell
.\dev.ps1 jetson profile `
  --manifest pipeline/validation/production_workloads.json `
  --config config.json `
  --registry data/runtime/enrollment_registry.json `
  --output-dir output/validation/workload_profiles/current
```

The profile command checks workload coverage and the configured throughput, latency, memory, power, and thermal gates. It saves evidence before returning a failure.

Run the rare overload case with:

```powershell
.\dev.ps1 jetson capacity scenario `
  --preset hard-limit `
  --gpu-profile turbo `
  --output output/validation/pipeline_capacity/hard-limit.json
```

`hard-limit` means 30 tracked people, 12 pose jobs, and 6 face jobs. It exists to expose throttling and OC3 behavior. It is not the normal 30 FPS acceptance workload.

For long qualification:

```powershell
.\dev.ps1 jetson soak `
  --duration-hours 18 `
  --interval-seconds 10 `
  --output output/validation/soak/production-18h.json
```

A production soak should fail on engine restart, model fallback, new OC3, unbounded memory or queue growth, sustained throughput regression, board input above 25 W, 70 C thermals, camera reconnects, or service growth outside its role-specific limit.

Generated reports belong in `output/`, not in this manual.

## Recovery

Camera readers recover independently. Restart the engine only for an engine, GPU, or model fault:

```bash
systemctl --user restart smartcampus-engine.service
journalctl --user -u smartcampus-engine.service -n 200 --no-pager
```

Do not start a second camera or model process beside a sick engine. Inspect the failure first.

The remote bridge and terminal UI can restart without changing model ownership:

```bash
systemctl --user restart smartcampus-remote.service
systemctl --user restart smartcampus-terminal.service
```

Fallback VNC services can also start or stop independently:

```bash
systemctl --user start smartcampus-desktop-display.service smartcampus-desktop-ui.service
systemctl --user stop smartcampus-desktop-ui.service smartcampus-desktop-display.service
```

For remote access, prefer a direct Tailscale path. `tailscale ping <host>` reports `via <public-ip>:41641` for a direct peer and `via DERP(...)` for a relay.

Offline point-to-point addresses are:

- direct Ethernet: Windows `192.168.77.1`, Jetson `192.168.77.2`;
- NVIDIA USB/RNDIS: Windows `192.168.55.100`, Jetson `192.168.55.1`.

Do not configure a gateway on either point-to-point link.
