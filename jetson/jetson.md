# Jetson

This is the operational runbook for the SmartCampus Jetson. Keep it short. Architecture belongs in [`../pipeline/pipeline.md`](../pipeline/pipeline.md), camera behavior in [`../pipeline/cameras/cameras.md`](../pipeline/cameras/cameras.md), and Passage work in [`../pipeline/passage/passage.md`](../pipeline/passage/passage.md).

`receipts/` keeps measurements referenced by current decisions and their source receipts. One-off reports with no active references live in Git history; do not add a separate archive or keep a running log of routine checks.

## Normal workflow

Connection settings live in ignored `.codex/jetson.env`; start from `jetson/env.example`. Run `.\dev.ps1 jetson help` for the full command list.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson deploy
.\dev.ps1 jetson deploy-status
.\dev.ps1 jetson health
```

- **Full `deploy`** syncs tracked code, builds selected TensorRT engines, refreshes systemd units, and verifies running state and deployed bytes. It updates device services only, not Convex backend functions (deploy Convex schema/functions before a worker that sends new contract fields).
- **`deploy-status`** reads machine-local `.codex/jetson-deploy-result.json` (resolved from Git's common dir across worktrees). Use it after losing terminal output; never start a second deploy or sample health mid-restart while a deploy PID is alive.
- **Narrow owner deploys** verify remote hashes and restart only the owning service:

```powershell
.\dev.ps1 jetson engine-deploy <engine-owned paths...>
.\dev.ps1 jetson recorder-deploy <recorder-owned paths...>
```

  Engine-only deploy refuses an active research audit and verifies the recorder did not restart. Recorder deploy accepts runtime Python files directly under `pipeline/recording/`. Use full `deploy` when changing `pipeline/runtime/config.json` or shared `pipeline/recording/ipc.py` (MessagePack v2; mismatched transient IPC fails closed).
- **Selective sync**: `sync <file> ...` and `plan <file> ...` include explicitly named files (including owner experiments); normal full sync excludes experiments and generated output.
- **Concurrency mutex**: exclusive actions (deploys, sync, benchmarks, restart checks, `exec`) share one Windows mutex and write `.codex/jetson-operation.json`. Contention fails immediately by default; set `SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS` (`0..600`) to wait. Read-only `health`, `diagnose`, `readiness`, `alignment`, and evidence pulls stay available during exclusive actions.
- **Supervised SSH**: streamed remote commands run in a supervised process group that terminates on SSH disconnect while letting TERM/EXIT traps restore services. Systemd-managed services are unaffected.
- **Read-only checks**: `health` (first check), `diagnose` (resource snapshot), `readiness`, `alignment` (verifies exact bytes against `jetson/deploy/output/source_manifest.json`). `check` is disruptive because it temporarily restarts the engine for exclusive camera diagnostics.

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson diagnose
.\dev.ps1 jetson readiness
.\dev.ps1 jetson alignment
```

## Service ownership

| Service | Owns |
| --- | --- |
| `smartcampus-engine.service` | cameras, live models, tracking/recognition state, IPC |
| `smartcampus-recorder.service` | automatic recording from engine IPC |
| `smartcampus-media.service` | one demand-driven encoded browser-preview owner |
| `smartcampus-remote.service` | private operator dashboard and control API over Tailscale (`:8765`) |
| `smartcampus-shared.service` | localhost-only shared dashboard with read/view routes (`127.0.0.1:8766`) |
| `smartcampus-terminal.service` | physical terminal UI (`DISPLAY=:0` / `xcb`) |
| `smartcampus-telemetry.service` | bounded engine health history |

- **Single model owner**: only `smartcampus-engine.service` opens production cameras or owns live inference models (including guided enrollment via resident pose + AdaFace). Never add a second live model owner.
- **Authority boundary**: `smartcampus-remote` serves full operator routes on Tailscale `:8765`; `smartcampus-shared` binds strictly `127.0.0.1:8766`, accepts GET/HEAD (plus PIN unlock POST), and never registers admin/control routes. Point external HTTPS ingress (e.g., Tailscale Funnel) at `http://127.0.0.1:8766` only—never `:8765`. Manage viewer credentials on Jetson with `smartcampus-share set-pin` or `smartcampus-share issue|revoke` (digests stored in `~/.config/smartcampus/shared-access.json`).
- **Single media owner**: `smartcampus-media.service` reads raw preview IPC and encodes one demand-driven H.264/fMP4 stream per camera plus 4 FPS JPEG LCD capture; both listeners fan out those bytes without encoding.
- **Minimal display session**: `configure_terminal_session.sh --activate` runs GDM + Xorg without GNOME Shell/compositor ([qualification](receipts/minimal-display-session-accepted-20261013.json)); direct EGLFS/DRM is rejected on this Qt/NVIDIA stack. Terminal uses **raster** rendering by default (GL caused visible camera-pane corruption; [GL note](receipts/terminal-opengl-accepted-20261014.json)) and drops to 4 FPS while sleeping ([sleep check](receipts/display-sleep-refresh-20261016.json)).
- **Physical panel EDID**: do not restore legacy `/etc/X11/xorg.conf` `ConnectedMonitor`/`CustomEDID` overrides—the panel's preferred timing is 1024x600@50.25 MHz rotated to 600x1024 ([diagnosis](receipts/display-link-corruption-20261127.json)). `--activate` wakes the sink before restarting GDM and the launcher runs `xrandr --auto` before rotation so a saved Screen Off state cannot cause an 8x8 fallback root. To recover desktop login over SSH, set **both** AccountsService `Session` and `XSession` to `ubuntu` and restart `gdm3`.
- **Display power**: `~/.config/smartcampus/display.json` stores `auto|daytime|on|off` (`/api/v1/display`). `auto` wakes on outside-person detections (5s hold); `daytime` stays on 07:00–18:59:59 UTC+7 then follows `auto`. Remote LCD viewing does not wake the screen.
- **Wi-Fi & journal**: service install disables Realtek proactive roaming (`roam_flags` bit 2 clear under `/proc/net/rtl88x2ce/<iface>/`) and Wi-Fi powersave (`802-11-wireless.powersave=2`), and enables persistent systemd journal (128 MiB disk / 32 MiB runtime / 7d, 30s sync) with duplicate rsyslog text sink disabled. Check `journalctl -b -1 -k` and NetworkManager logs after any network drop.

```bash
systemctl --user status smartcampus-engine.service
systemctl --user status smartcampus-recorder.service
journalctl --user -u smartcampus-engine.service -n 100 --no-pager
journalctl --user -u smartcampus-recorder.service -n 100 --no-pager
```

## Device-local engines

`jetson/deploy/prepare_models.py` reads the sources selected in `pipeline/runtime/config.json` (paths relative to `pipeline/runtime/`). A missing source stops preparation before any build starts; generated TensorRT engines rebuild when their `.engine.json` manifest is stale (never edit manifests to hide a mismatch). Failed promotion restores only moved files; if restoration fails, recover `.previous` before rebuilding.

## Automatic recording

`smartcampus-recorder.service` reads paired 960x540 IPC and writes to one storage pool (`pipeline/recording/data`, 24 GiB free-space reserve). [Recording](../pipeline/pipeline.md#recording-and-telemetry) owns timing, protection, and retention rules. Shutdown uses `KillMode=mixed` with a 10s drain timeout ([shutdown receipt](receipts/recording-shutdown-20261008.json)). Check `~/.local/state/smartcampus/recorder/status.json`; on `storage_pressure`, inspect disk usage and retention before ever lowering the reserve.

## Health

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson exec "cat /dev/shm/smartcampus/status.json"
```

`health` verifies engine IPC, camera freshness/throughput, accelerated runtimes, recorder attachment, telemetry freshness, and all 7 services. Bounded telemetry history lives at `~/.local/state/smartcampus/telemetry/engine-health.jsonl` (health counters only—no images, vectors, profile IDs, or names; missing counters stay unavailable, never zero).

## Runtime and hardware boundary

- **Software contract**: `jetson/runtime-contract.json` owns the Jetson package stack (Python 3.10, OpenCV 4.8, PyTorch 2.8, TensorRT 10.3, ONNX Runtime 1.24). Never overwrite NVIDIA platform packages with arbitrary PyPI wheels; `pyproject.toml` is for laptop dev only.
- **No NVENC**: Orin Nano has no hardware video encoder ([NVIDIA guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/Multimedia/SoftwareEncodeInOrinNano.html)). Recording and browser preview use software encoding.
- **Clocks & OC protection**: L4T 36.5.2 **25W Super** runs **816 MHz GPU, 1728 MHz CPU, 3199 MHz EMC** via the reversible performance helper (918 MHz GPU and 612 MHz default were both rejected: [clock sweep](receipts/clock-sweep-current-20261010.json), [612 MHz rejection](receipts/gpu-balanced-recheck-rejected-20261014.json), [follow-up](receipts/clock-balance-followup-20261018.json)). Never disable or raise hardware OC1/OC2/OC3 limits (5064 mA VDD_IN; `board_power_w` is module VDD_IN power, not adapter power). On OC3, hardware throttles briefly and our software lease steps GPU to 612 MHz with a 30s→300s cooldown ([OC3 check](receipts/oc3-behavior-20261018.json)). Use `benchmark run --allow-oc3-fallback` for stress/recovery studies; normal A/B runs fail fast on clock drift.
- **Super firmware**: preserve the Super platform selector during OS/firmware updates (`nvpmodel` alone cannot restore clocks if standard firmware is installed). Verified capsule recovery notes live in [recovery receipt](receipts/clock-restored-20261008.json) and ignored `.codex/clock-restore-20261008`.
- **User cgroup controllers**: this image delegates only `memory` and `pids` to user systemd—`CPUQuota`, `CPUWeight`, and `IOWeight` are silently inactive on user units. Recorder contention control uses `SCHED_IDLE`, nice 19, and idle I/O scheduling; memory/task limits stay cgroup-enforced.

```bash
python jetson/hardware/check_acceleration.py
python jetson/hardware/camera_diagnostics.py --config pipeline/runtime/config.json
```

## Validation

### Compute benchmark

The December 8 Jetson baseline (`cand-passage-fast-20261208`, direct TensorRT YOLO without Ultralytics, optimized Passage feature packing, gzipped sidecars) reached `29.60 / 28.21` busy/overload FPS per camera (`100/100` enrollment images, `0` recording drops, `0` OC3 events), `~1,287 MiB` engine cgroup memory, `~4.0 GiB` available RAM, `~79 GiB` free NVMe, and ~10s source sync (`19.6 MB` across ~1,080 files). For fast targeted A/B screens, pass `--phases busy,overload` (~40s vs ~2.5m for all 7 phases); `brief`, `report`, `compare`, and `recover` accept bare run names under `jetson/benchmark/output/`. The [October 18 LCD qualification](receipts/lcd-activity-harness-20261018.json) is the full LCD-viewer reference (29.30/26.03 FPS). **30 FPS is a goal, not a deployment gate.**

Selected production choices (receipts own run-by-run numbers and rejected trials; `pipeline/runtime/config.json` owns active values):

| Choice | Evidence and limit |
| --- | --- |
| Exact Camera B raw-YUYV detector preparation | [Accepted conversion](receipts/outside-native-yuyv-detector-direct-accepted-20261014.json) & [startup reopen](receipts/camera-b-yuyv-startup-reopen-accepted-20261014.json) |
| Detector input warp, pinned upload & pose prelaunch | [Detector](receipts/detector-warp-accepted-20261013.json), [pinned upload](receipts/detector-pinned-upload-20261012.json), [pose](receipts/pose-prelaunch-accepted-20261013.json) |
| Two overdue PAD faces per forced service | [Accepted PAD batch](receipts/pad-overdue-b2-accepted-20261014.json); [async prelaunch](receipts/pad-prelaunch-rejected-20261014.json) rejected |
| Anchored recorder source pre-request & single encoder thread | [Accepted recording](receipts/recorder-prerequest-accepted-20261013.json); [extra MPEG-4 threads](receipts/recorder-mpeg4-threading-rejected-20261014.json) rejected; keep software `jpegdec` for Camera A |
| Dense pose-face geometry native C++ batch (B4+) | [Native geometry](receipts/native-pose-geometry-dense-acceptance-20261012.json); B1-B3 stay scalar |
| Same-signature dashboard manifest reuse | [Accepted query cache](receipts/dashboard-manifest-reuse-accepted-20261014.json) |
| Reusable model-output copy (keep) | [Graph readback trial](receipts/graph-readback-rejected-20261018.json) rejected |
| Whole-appliance & face-gallery capacity baselines | [Oct 9 audit](receipts/whole-appliance-runtime-audit-20261009.json), [Oct 14 closeout](receipts/whole-appliance-final-audit-20261014.json), [Oct 30 recheck](receipts/whole-appliance-recheck-20261030.json), [Nov 3 half-enrollment recheck](receipts/half-enrollment-postchange-capacity-20261103.json), [face pilot](receipts/face-profile-pilot-20261015.json), [writer stress](receipts/face-capture-quality-20261016.json) |

**Reporting & measurement rules:**

- Default CLI and `brief.json` give a bounded decision view (33.33 ms slack, top-3 anomaly snapshots, Tegra EMC %, kernel reclaim stalls, cgroup v2 pressure); `report.html` is the human summary; `summary.json` holds full aggregates. Compaction removes disposable synthetic MP4s while retaining gzipped raw telemetry (`*.jsonl.gz`, ~0.5 MB) so `benchmark query <run>` and `benchmark report <run> --detail` always work (pass `--keep-media` to keep MP4s).
- For hardware what-if studies, pass `--disable recording,preview,passage,pad,face_id` or repeatable `--probe` specs (`gpu:...`, `cpu:...`, `emc:...`, `ram:...`, `delay:...`); provenance tags ablations/probes so they never mix with normal capacity runs. An explicit `--scenario <path>` stages that one file to a temporary Jetson path and removes it afterward.
- Keep **elapsed wait**, **aggregate resource cost**, and **critical-path compute** separate. Keep capture, unique source, prepared, processed, recording-written, and client-delivered rates separate. Never subtract profiler overhead to manufacture FPS or add overlapping stage walls.
- Device polling defaults to 100 ms (`--sample-ms 10` or `50` for diagnosis); `--recorder-io-timing` is diagnostic-only. Startup checks ~1 GiB+ free space above the recorder reserve; `collect` SHA-256 verifies files before deleting generated device evidence and never deletes real footage.

**Additional compute/harness receipts:** [CLI](receipts/benchmark-cli-20261018.json), [client startup](receipts/benchmark-client-startup-20261018.json), [detector geometry](receipts/benchmark-detector-geometry-20261018.json), [enrollment frame reuse](receipts/benchmark-enrollment-frame-reuse-accepted-20261014.json), [faithfulness](receipts/benchmark-faithfulness-20261008.json), [GC attribution](receipts/benchmark-gc-attribution-20261018.json), [measurement cost](receipts/benchmark-measurement-cost-20261008.json), [proc snapshot](receipts/benchmark-proc-snapshot-accepted-20261014.json), [scheduler reuse](receipts/benchmark-scheduler-reuse-20261018.json), [usefulness](receipts/benchmark-usefulness-20261009.json), [compute review](receipts/appliance-compute-review-20261013.json), [detector host wait](receipts/detector-host-wait-detail-20261012.json), [exposure attribution](receipts/exposure-meter-attribution-20261014.json), [OpenCV workers](receipts/opencv-current-workers-20261011.json), [polling cost](receipts/polling-cost-20261011.json), [pose GPU](receipts/pose-gpu-attribution-20261012.json), [recorder I/O](receipts/recorder-io-attribution-20261012.json), [runtime sampler](receipts/runtime-sampler-cleanup-20261012.json).

### Whole-device tracing

Use untraced compute runs for capacity; use short Perfetto traces (`~/.local/bin/tracebox`, `~/.local/bin/trace_processor`) when stage timers cannot explain CPU cost, runnable delay, or waits. Analysis runs on the laptop.

```powershell
.\dev.ps1 jetson benchmark trace record --seconds 15 --output system-check
.\dev.ps1 jetson benchmark collect system-check
.\dev.ps1 benchmark trace report jetson/benchmark/output/system-check
.\dev.ps1 benchmark trace inspect jetson/benchmark/output/system-check --events --start 3 --seconds 0.033 --pid 1234 --limit 40
.\dev.ps1 benchmark trace query jetson/benchmark/output/system-check/system.sqlite "select pid,name from process" --limit 8
```

| Question | Capture option and limit |
| --- | --- |
| Shared memory cost | `--detail memory`: 1 Hz PSS, not exact peaks or exclusive ownership |
| Blocking I/O or sync | `--detail io`: syscall wall time includes sleep |
| Native wait callers | `--detail stacks --pid <pid>`: 49 Hz CPU + every 8th switch-out; partial unwinds |
| Python callers | `--detail python --pid <pid>`: pinned `py-spy==0.4.2`; no locals or scheduler join |
| CUDA execution / waits | `--gpu` (or `--gpu-nodes` for graph internals) with a **launched command** (cannot combine with `--seconds`); requires `jetson/benchmark/install_perfetto_cuda.sh` + sudo for CUPTI |

- Keep `TRACE_BUFFER_V2`, 1s CUDA flush, full timestamp sorting, `gpu.renderstages.nv`, and `gpu.track_event` ([timeline](receipts/system-trace-timeline-20261013.json), [harness](receipts/whole-jetson-agent-harness-20261013.json), [job lineage](receipts/job-lineage-tracing-20261013.json)).
- If a trace wrapper is killed abnormally, `result.json` holds the collector PID and original kernel tracing settings: send TERM to that PID and restore settings before another capture.

### Video benchmark

```powershell
.\dev.ps1 jetson benchmark video
.\dev.ps1 jetson benchmark video --case crowd-occlusion
.\dev.ps1 jetson benchmark video --manifest <selection.json> --target-label <label>
.\dev.ps1 jetson benchmark collect <saved-run>
.\dev.ps1 benchmark report jetson/benchmark/output/<saved-run>
```

Reads `benchmark/data/real-recordings-20261008.json` (5 windows / 710 pairs; [replay receipt](receipts/video-passage-20261008.json), [full-session check](receipts/video-full-context-20261009.json), [identity-truth audit](receipts/identity-ground-truth-audit-20261009.json)), verifies source hashes, replays through production models/Passage preserving source cadence and A/B skew, and restores pilot services. Replay omits live capture/preview/recording/attendance queues so its rate is not appliance capacity. `--target-label` tracks an enrolled label without creating identity truth (`half-id002-retrospective-20261104.json` is a retrospective regression case only, not held-out population accuracy). When passive collection is enabled, each window writes a fresh `*.candidate_faces.sqlite3` (existing paths refused; synchronous offline writes do not qualify live writer concurrency).

### Other checks

```powershell
.\dev.ps1 test <changed-owner-or-test-file> -q
.\dev.ps1 jetson readiness
.\dev.ps1 jetson soak
.\dev.ps1 jetson verify-restarts
```

## Recovery

1. Run `jetson health`.
2. If the cause is not obvious, run `jetson diagnose`.
3. Check the owning service journal.
4. Verify engine manifests and disk space when the failure is model- or recorder-related.
5. Use a narrow owner deploy if only one component changed; otherwise run full `jetson deploy`.

Avoid restart loops—repeatedly tearing down and rebuilding the GPU stack on an 8 GiB Jetson causes transient allocation failures. Fix the owner and restart once.

## Folder ownership

`hardware/` owns device probes, clocks, and camera calibration. `deploy/` owns sync, service installation, health, alignment, and recovery checks. `benchmark/` owns compute and video measurements. `test/` checks these behaviors. `receipts/` retains reusable device evidence.
