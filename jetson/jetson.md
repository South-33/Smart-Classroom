# Jetson operations

This is the operational runbook for the SmartCampus Jetson. Keep it short. Architecture belongs in [`../docs/engineering.md`](../docs/engineering.md), camera behavior in [`../docs/cameras.md`](../docs/cameras.md), and Passage work in [`../docs/passage.md`](../docs/passage.md).

## Normal workflow

Connection settings live in ignored `.codex/jetson.env`; start from `jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

Use `deploy` for a normal production update. It syncs the production payload, validates the runtime contract, prepares required Jetson-local engines, refreshes services, and runs the production health gate.

For a narrow change, use the owner-specific path instead of a full deploy:

```powershell
.\dev.ps1 jetson engine-deploy <engine-owned paths...>
.\dev.ps1 jetson recorder-deploy <recorder-owned paths...>
```

These selective deploys verify remote hashes and restart only the owning service. Use them when preserving the rest of the live appliance matters.

For read-only investigation:

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson readiness
.\dev.ps1 jetson alignment
```

`health` is the normal first check. `diagnose` is the larger resource snapshot. `alignment` verifies deployed bytes. `check` is more disruptive because it temporarily restarts the engine for exclusive camera diagnostics.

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

Useful service commands:

```bash
systemctl --user status smartcampus-engine.service
systemctl --user status smartcampus-recorder.service
journalctl --user -u smartcampus-engine.service -n 100 --no-pager
journalctl --user -u smartcampus-recorder.service -n 100 --no-pager
```

## YOLO engines

Detector and pose use the same production export profile:

- export size: 640
- precision: FP16
- maximum batch: 2
- dynamic B1/B2
- installed camera runtime tensor: 384x640

The detector and pose models are different networks, so equal file size does not imply equal runtime. More importantly, the dashboard inference fields are wall-time buckets, not pure TensorRT kernel times. YOLO's bucket can absorb queued GPU input conversion; pose reuses the detector's already-prepared tensor.

`jetson/deploy/prepare_yolo_engine.py` gets the default export size from `pipeline_contract.py`. `jetson/services/check_readiness.py` validates both engine manifests, so a detector accidentally built at 800 while pose is built at 640 now fails readiness instead of silently running.

Inspect the installed manifests with:

```bash
cat yolo26n.engine.json
cat yolo26n-pose.engine.json
```

Do not hand-edit engine manifests. Rebuild the engine.

## Automatic recording

The recorder reads the paired 960x540 recording IPC stream. It does not open cameras or load models.

Production storage is intentionally simple:

- one root: `output/automatic_recordings`
- one reserve: `SMARTCAMPUS_RECORDING_RESERVE_GIB`, default 64 GiB
- idle recording is only a bounded pre-roll ring: 2 FPS, 30-second chunks, newest two completed chunks retained
- when an event starts, the newest pre-roll chunks are promoted to context; ordinary pre-roll older than the ring is deleted even without disk pressure
- one cleanup rule for retained evidence: restore the reserve by expiring any remaining pre-roll first, then context, then event footage; within each class delete oldest first
- never delete the active recording
- recent validation-audit recordings are tried after ordinary recordings, but can still age out under real storage pressure

The Jetson has one NVMe filesystem, so automatic mount selection and separate background/context/event storage budgets are not part of the production path.

The recorder still changes capture rate by purpose: low-rate pre-roll, higher-rate event capture, post-roll, and marked validation-audit windows. Those behavior settings live in `~/.config/smartcampus/recorder.env`. There are no separate storage quotas. Pre-roll is bounded independently; the class order only decides what retained evidence is least valuable when the one shared reserve must be restored.

Check recorder state with:

```bash
cat ~/.local/state/smartcampus/recorder/status.json
systemctl --user status smartcampus-recorder.service
```

A `storage_pressure` suspension means retention could not restore the configured reserve. Do not lower the reserve as the first fix. Check disk usage and retention behavior first.

```bash
df -h /
du -sh output/automatic_recordings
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

Performance clocks and power handling are owned by the runtime performance helper and service setup. Diagnose them with `jetson diagnose`; do not duplicate clock values into new startup scripts.

For hardware-specific checks:

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config config.json
```

## Models and enrollment

Production model paths are declared by the application config and constrained by `pipeline_contract.py`. Jetson TensorRT artifacts are local build products and should be rebuilt on the target platform when their manifest is stale.

Guided enrollment uses the existing engine/remote path. SCRFD is an enrollment detector, not a second live face-detection path.

Do not add a new live model owner to solve an enrollment problem.

## Validation

Use the smallest relevant check during development, then a production-shaped gate before declaring a runtime change done.

Common commands:

```powershell
.\dev.ps1 test
.\dev.ps1 jetson readiness
.\dev.ps1 jetson profile
.\dev.ps1 jetson capacity
.\dev.ps1 jetson soak
.\dev.ps1 jetson verify-restarts
```

Passage-specific qualification stays in `docs/passage.md` and the dedicated Jetson Passage helpers.

## Recovery

When something is wrong, use this order:

1. Run `jetson health`.
2. If the cause is not obvious, run `jetson diagnose`.
3. Check the owning service journal.
4. Verify engine manifests and disk space when the failure is model- or recorder-related.
5. Use the narrow owner-specific deploy if only one component changed.
6. Use full `jetson deploy` when the installed stack may be inconsistent.

Avoid restart loops. Repeatedly tearing down and rebuilding the GPU stack on an 8 GiB Jetson can create transient allocation failures that disappear once the system settles. Fix the owner and restart it once.
