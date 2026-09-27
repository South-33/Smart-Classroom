# Jetson operations

Use this file for deploying, checking, and recovering the SmartCampus Jetson. Camera behavior lives in [`../docs/cameras.md`](../docs/cameras.md), shared inference decisions live in [`../docs/engineering.md`](../docs/engineering.md), and passage-specific architecture and acceptance live in [`../docs/passage.md`](../docs/passage.md).

## Normal workflow

Machine-specific connection settings belong in ignored `.codex/jetson.env`. Start from `jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson passage-benchmark ...
.\dev.ps1 jetson engine-deploy <paths...>
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

Use the smallest path that answers the question:

- `passage-benchmark` changes nothing live. It stages current Passage source under
  `/tmp`, runs the production-shaped evaluator, pulls the report back, and cleans up.
- `engine-deploy` is the fast pilot path for selected engine/Passage files. Current
  working-tree files are allowed intentionally. The helper verifies exact remote hashes,
  restarts only the engine, runs the runtime health check, and verifies recorder isolation.
- `deploy` refreshes the full Jetson payload and service stack. It records the exact
  deployed source manifest and verifies those bytes in place.

`jetson deploy` does the normal work in one path:

1. checks SSH, the remote checkout, virtualenv, and package import;
2. syncs production-relevant tracked source while preserving device-local models and credentials;
3. refreshes the installed project metadata without resolving dependencies;
4. validates root `config.json` and prepares the enabled local TensorRT artifacts;
5. refreshes SmartCampus user services;
6. runs the runtime-contract, acceleration, and physical-camera checks;
7. requires TensorRT models, fresh full-rate cameras, and a healthy recorder before reloading the terminal UI and remote bridge. Successful checks stay concise; complete step output is preserved under `output/jetson_bringup/`.

The deploy keeps `smartcampus-engine.service` stopped across model preparation,
service refresh, and camera/runtime checks, then starts the GPU-heavy engine once.
Do not reintroduce intermediate engine restarts: rapid stop/start churn on the
8 GiB Jetson has produced transient AdaFace TensorRT allocation failures even
though the eventual steady-state runtime had enough memory.

The final deploy gate runs after the recorder, remote bridge, and terminal have
also been restarted. A successful deploy therefore means the final recorder
instance has left its startup state and is consuming fresh engine frames, not
merely that all systemd units have reached `active`.

Normal deploys reuse existing model artifacts. A blank device or intentional model refresh can transfer models with `-WithModels -ForceLarge`.
The default payload omits the hosted `web/` app, laptop Tauri desktop, test suite,
and reference documents. Use `-WithTests` only when debugging tests on the Jetson.

Use `jetson recorder-deploy` for a recorder-only runtime change that should not restart the inference engine or UI stack. It accepts only recorder-owned runtime paths, selectively syncs those files, restarts only `smartcampus-recorder.service`, and fails if the engine PID, engine restart count, or persisted validation-audit schedule changes across the restart. It is deliberately narrower than generic selective sync. Do not use it for engine, passage, camera, model, or configuration changes.

Use `jetson engine-deploy` for a narrow Passage/engine-owned change. It accepts only
an allowlisted engine-owned path set, verifies remote SHA-256 after selective sync,
refuses to restart while a validation audit is active, restarts only
`smartcampus-engine.service`, runs the production runtime health gate, and then checks
that the recorder PID/restart count and persisted validation-audit schedule are
unchanged. For a Passage model replacement, include `config.json`, the required
Passage runtime source, and every configured Passage artifact. `passage.mode` selects
the implementation; `passage.shadow` decides whether it runs observationally on the
bounded worker or owns live Passage output.

SmartCampus is a pilot, so Jetson work should optimize for fast, reversible iteration.
Commit/push is useful for durable history, not a permission gate for ordinary pilot
work. Exact deployed bytes, runtime health, and recoverability are the important safety
signals.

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
| `smartcampus-terminal.service` | physical terminal UI, auto-sized to the active rotated X11 screen |

The engine is the only process allowed to own cameras or live models. Remote access, the terminal UI, recording, and telemetry are clients.

The physical terminal runs fullscreen and takes its logical canvas from the
active X11 screen after `xrandr` rotation. The width/height values in
`~/.config/smartcampus/terminal.env` are only a windowed fallback. The deploy
locks the graphical login to appliance behavior: Ubuntu update/software,
first-run, backup, print, and similar desktop helpers are disabled for this
user, GNOME Software cannot respawn through session D-Bus, and generic desktop
notification banners are disabled. The terminal window is frameless and kept
above ordinary desktop windows. OS maintenance remains available through normal
`apt`/SSH workflows instead of appearing on the physical user screen.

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

The same bridge owns classroom device control so Tuya credentials never leave
the Jetson. Store them in `~/.config/smartcampus/tuya.env` with mode `0600`.
The desktop's Room tab saves its automation policy to
`~/.config/smartcampus/room-automation.json`; automation continues when the
desktop closes and pauses whenever the production inside-camera status is stale.
The quick-test `0 min` timeout still requires three continuous seconds without
permitted occupancy. Room power can be open, recognized-only, or a hosted-guest
session. Current occupancy comes only from the engine-owned `status.presence`
snapshot. Passage runs as an anonymous pilot but does not provide or mutate the
durable room roster. See
[`../classroom-automation/classroom-automation.md`](../classroom-automation/classroom-automation.md)
for verified mappings, policy semantics, and gateway recovery.

The TigerVNC desktop and its services were removed: live video and status stream over Tailscale to the desktop app instead. `install_services.sh` retires any leftover units on the next deploy.

## Health and logs

Start with:

```powershell
.\dev.ps1 jetson health
```

It checks service state, engine IPC, TensorRT runtimes, camera throughput, recorder attachment, telemetry freshness, remote access, and process memory. The production-runtime line also reports passage input availability separately from runtime readiness: a full-rate inside camera at its low-light exposure endpoint may be `DEGRADED`, and a closed inside signal gate is `UNAVAILABLE`, without pretending that the service itself crashed. This availability label is diagnostic and does not by itself fail deployment or restart services. Recent logs print only when a check fails; use `jetson diagnose` for the full resource snapshot. Deployment and health use the same production-runtime acceptance check, so a CPU fallback cannot pass one path while failing the other.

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
- 15 FPS paired event recording while shared doorway activity or continuity-rescue evidence needs it;
- 10 seconds of event post-roll;
- 60-second event chunks so an abrupt power loss cannot lose an arbitrarily long open MP4;
- at most one preceding background chunk promoted as pre-event context;
- warning-level memory pressure or 65 C thermals cap event recording at 5 FPS;
- engine-down, camera-ring pressure, critical memory pressure, or 70 C thermals suspend recording for a cooldown;
- low engine throughput is recorded by telemetry but does not itself throttle or suspend recording; the recorder is already bounded and low priority, and camera-ring pressure is the direct interference signal;
- retention budgets are 16 GiB background and 16 GiB promoted context;
- event recordings are evidence and are never automatically deleted;
- cleanup keeps at least 48 GiB free when disposable footage can provide it; if only protected event evidence remains below that reserve, recording suspends with `storage_pressure` instead of deleting events.

The service is deliberately weak compared with inference. It has a 50% CPU quota, idle scheduling, low CPU and I/O weight, no swap, at most 32 tasks, and a 320 MiB memory limit.

Keep `mp4v` unless a new Jetson test proves a cheaper reliable encoder. Two 960x540 event streams have sustained about 15 FPS with zero checked drops while the engine held 30 paired FPS. 1280x720 resize cost several milliseconds per camera. Fragmented MP4 and software H.264 used too much CPU. The current Jetson image does not expose a qualified low-cost hardware H.264 or H.265 encoder.

Do not join recording frames against `status.json`. The recording IPC already carries exact metadata with each frame. When the inside signal gate rejects a frame for low light, the engine does not retain those camera pixels for recording; the publisher substitutes a synchronized explanation frame and marks the sample unavailable with the exact signal values. This keeps A/B timing aligned while every ordinary video player can explain the missing inside footage.

New production recordings attach the live Passage pilot candidate/hash plus its saved lifecycle/decision evidence. Current sidecars also preserve the anonymous SFSORT lifecycle membership needed to distinguish lost from actually retired local tracks during offline replay. That evidence is for audit and model iteration only; recording control, Attendance, and occupancy do not become Passage-owned. Historical recordings can still contain retired Passage fields, and review keeps read-only compatibility for those older schemas.

Historical Passage recordings may still be manually labelled during review. That correction is archival review metadata only: it never mutates live room occupancy, recognition state, or the current recorder.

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

`jetson doctor` is the quick, non-disruptive connection/setup check. `jetson health` is read-only live acceptance. `jetson check` briefly restarts the engine because it gives the camera diagnostics exclusive ownership; use it after hardware or runtime changes rather than as a routine status command.

`jetson/runtime-contract.json` pins the complete software boundary qualified on the appliance, including L4T, Python, system OpenCV with GStreamer, NVIDIA runtimes, and application packages. An intentional platform or package upgrade must update that file only after the normal camera, replay, capacity, and soak gates pass; do not repair a mismatch by installing generic PyPI OpenCV or ONNX Runtime wheels.

The current production profile is:

| Setting | Value |
| --- | --- |
| nvpmodel | NVIDIA 25 W mode |
| fan | `nvfancontrol` cool profile |
| GPU | fixed 918 MHz |
| EMC | 3199 MHz |
| CPU | `performance` governor with reversible 1497.6 MHz max while the lease is active |
| engine memory | 6 GiB high, 6.5 GiB max |
| allocator | `MALLOC_ARENA_MAX=2` |
| PyTorch CUDA allocator | `garbage_collection_threshold:0.80,max_split_size_mb:128` |

The CPU ceiling deliberately preserves the 918 MHz GPU point that controls detector/pose/recognition latency while leaving transient rail-current headroom for CPU-side capture, tracking, IPC, and event-recording bursts. Stock 25 W mode capped the CPU at 1344 MHz; 1497.6 MHz is still above stock without combining the independently tested 1728 MHz CPU and 918 MHz GPU maxima. The runtime lease restores the exact previous CPU state when it exits.

OC3 handling is deliberately staged so one electrical transient cannot throw the GPU back onto low DVFS clocks while the engine is still busy: the first new OC3 drops 918 -> 816 MHz, the second drops 816 -> the qualified fixed 612 MHz baseline, and a third new OC3 restores the full pre-lease clock state. CPU/EMC stay leased through the 816 and 612 MHz stages. The lease also restores immediately if sampled board input exceeds 25 W or CPU/GPU temperature reaches 70 C.

Do not use the MAXN_SUPER-only 1020 MHz GPU point in production. It was faster on ordinary hard replay but added six OC3 events in the 30-track, 12-pose, 6-face hard-limit stress. Fixed 918 MHz completed the same 100-iteration stress without a new OC3.

Real production tripped OC3 under the former 1728 MHz CPU + 918 MHz GPU profile even while sampled board power was only about 12 W and thermals were moderate, so the trigger is transient rail current, not sustained load. The two preserved live transitions align with event recording plus multi-person pose/recognition activity; canonical replay and hard-limit capacity stress never reproduced that exact overlap. The 1497.6 CPU + 918 GPU candidate completed an initial 15-minute live trial with OC3 unchanged at 33, no restart, 58.5 C maximum temperature, 12.261 W maximum sampled board power, 9.23 ms final detector-call p50, and 60 combined FPS final median. This is evidence for the balance, not a substitute for the normal long soak. If a trip recurs, the first event still latches the engine to the accepted 816 MHz fallback. Auto-recovery from that latch remains rejected; see the decision table in `docs/engineering.md`.

Do not use `torch.cuda.empty_cache()` or full garbage collection in the frame loop as a memory fix.

## Models and enrollment

The live path is:

```text
YOLO26n Detect -> SFSORT -> shared 384x640 YOLO26n-pose -> pose face crop -> AdaFace
```

Tracking is detection-only. SFSORT consumes YOLO26n person boxes/confidence plus its own prior state; pose, face, identity, PAD, exposure metadata, and preview controls are downstream. The production SFSORT contract is `high=0.30`, `low=0.05`, `new=0.30`, `match_first=0.67`, `match_second=0.30`, `track_first_margin=0.005`: low-tier rows may recover an existing track but cannot create one, and the extra margin only locks a reciprocal nearest track/detection pair when it beats both alternatives before the normal LAP assignment. New IDs are created after recovery and are suppressed when the candidate duplicates an active person (IoU >= 0.50 or >=95% containment of the smaller box). SFSORT also exposes the assigned association cost, best-vs-alternative margin, reciprocal-match flag, and association stage to recognition. Hard identity is withheld when a matched track is non-reciprocal or its association margin is `<= 0.175`; this downstream identity cutoff does not change SFSORT matching. Ordinary box overlap no longer drops names by itself and is only used to avoid sampling mixed face/body pixels. Once a hard identity is withheld after ambiguous association it stays non-hard until fresh face evidence verifies it again; same-camera body appearance may restore only an orange provisional label, and the same retired track ID may retry that recovery within the 1.8 s appearance lifetime after an occlusion clears. The live Passage runtime consumes anonymous camera-local SFSORT lifecycle plus bbox/pose evidence independently of hard-name continuity; no learned Body ReID path exists in production. Do not loosen association or add synthetic one-frame track boxes to tracker state to make the preview look smoother; live rectangle smoothing is presentation-only and never feeds inference or passage logic. When evidence is ambiguous, unknown/lost is safer than a wrong carried identity. Detailed evidence lives in `docs/engineering.md`.

`jetson/deploy/prepare_models.sh` prepares the device-local model artifacts enabled by root `config.json`, including the dynamic B2 TensorRT `yolo26n-pose.engine`. Production uses that profile as B1 when one camera needs pose and B2 when both do, always at the detector's 384x640 geometry. Disabled MiniFAS artifacts are skipped during normal deploy; set `SMARTCAMPUS_PREPARE_ANTI_SPOOF=1` only when explicitly preparing PAD validation. The script must not create another production config.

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

`jetson capacity benchmark --stages recording_encode --recording-videos <cam_A.mp4> <cam_B.mp4>` compares the production codec at 540p and 1080p using paired full-HD footage sampled at 15 FPS. It decodes inputs outside timing, verifies saved frame counts, and deletes temporary videos.

Read recorder status before disruptive benchmarks or restarts. Independent audit capture can be nearly continuous during collection windows; an engine outage may invalidate a capture or skip the next persisted opportunity. Prefer live read-only/load checks during an active audit and deploy at a planned collection boundary. Sep-14 optimization work overlapped missed opportunities, so its load-test pass must not be described as uninterrupted validation acquisition.

For long qualification:

```powershell
.\dev.ps1 jetson soak `
  --duration-hours 18 `
  --interval-seconds 10 `
  --output output/validation/soak/production-18h.json
```

A production soak should fail on engine restart, model fallback, new OC3, unbounded memory or queue growth, sustained throughput regression, board input above 25 W, 70 C thermals, camera reconnects, or service growth outside its role-specific limit.

The historical soak default expects optional Passage to stay disabled. For a Passage
candidate that has already passed its frozen camera-only accuracy gate, run the same
whole-device soak with `--expect-passage enabled`. That mode requires Passage to stay
enabled after startup grace and requires live `passage_ms` p50/p95 telemetry while
retaining all of the normal throughput, restart, memory, power, thermal, camera, and
OC3 gates. Do not use this Passage-enabled benchmark before the candidate-blind
accuracy gate has opened.

Generated reports belong in `output/`, not in this manual.

To check client contention, start `.\dev.ps1 validate remote --url <jetson-address> --duration 240 --output output/validation/remote.json` on the laptop, then run `.\dev.ps1 jetson soak --duration 180 --interval 2 --startup-grace-seconds 20 --recording-stress-fps 15 --output output/validation/whole-device.json` in a second terminal. The extra recorder uses existing IPC and a bounded writer queue, strips metadata, removes its temporary videos on exit, and leaves the normal recorder and its schedule active. The soak reports interval CPU use (100% is one core), service PID mapping, and extra-recorder drops. The remote report measures received frames, not network latency. Use longer soaks separately for sustained qualification.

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

For remote access, prefer a direct Tailscale path. `tailscale ping <host>` reports `via <public-ip>:41641` for a direct peer and `via DERP(...)` for a relay.

Offline point-to-point addresses are:

- direct Ethernet: Windows `192.168.77.1`, Jetson `192.168.77.2`;
- NVIDIA USB/RNDIS: Windows `192.168.55.100`, Jetson `192.168.55.1`.

Do not configure a gateway on either point-to-point link.
