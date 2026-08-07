# Jetson operations

## Services and displays

The Jetson runs five user services:

| Service | Responsibility |
|---|---|
| `smartcampus-telemetry.service` | low-priority, bounded operational health history |
| `smartcampus-engine.service` | cameras, models, identity, enrollment, IPC |
| `smartcampus-kiosk.service` | read-only physical 1024×600 LCD client on `DISPLAY=:0` |
| `smartcampus-operator-display.service` | independent Xvfb/XFCE 1920×1080 desktop on `DISPLAY=:1` |
| `smartcampus-operator.service` | lightweight operator client inside `:1` |

The XFCE desktop shown in TigerVNC is intentional. It is a smaller independent
session than the physical Ubuntu/GNOME desktop, so remote window management
cannot rotate, resize, or interrupt the LCD kiosk. Use:

```powershell
.\dev.ps1 jetson vnc
.\dev.ps1 jetson vnc screen
```

The first command opens the independent operator desktop. `screen` mirrors the
physical display for visual verification.

## Deploy

Store connection settings in ignored `.codex/jetson.env` using
`jetson/env.example`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson plan
.\dev.ps1 jetson deploy
.\dev.ps1 jetson deploy -RestartClients
.\dev.ps1 jetson desktop install
.\dev.ps1 jetson desktop status
.\dev.ps1 jetson health
```

Deploy syncs source (while preserving the device-local model payload), refreshes ignored
`.codex/jetson_production_config.json`, checks acceleration and cameras, and
restores the engine if it was running. The config generator reuses an existing
TensorRT engine unless `--force` is explicitly requested.

The safe default sync excludes hosted `web/public/` assets because the Jetson
runs the Python engine and desktop clients, not the hosted frontend. Deploy
prints the duration and result of each phase so a slow SSH, sync, config, or
hardware check is visible. Add `-RestartClients` when a source change affects
the kiosk or operator Python client; it reloads those two clients after the
hardware check without adding another engine restart.

Research enrollment uses the engine's existing hosted-enrollment poller and the
same one-slot low-priority GPU queue as normal enrollment. Production uploaded
sessions are always checked first; a research session is considered only when
that poll does no work and the live SCRFD/AdaFace owner is available. Research
processing stores a benchmark report in Convex and must not stage, save, merge,
or replace the active enrollment registry. After deploying research-worker
changes, run `jetson check` and `jetson health` to confirm both camera readers,
the engine PID, enrollment sync state, and the single CUDA owner remain healthy.

The generated Jetson runtime config uses a 608-pixel maximum detector side with
the existing batch-2 pose engine. This is the conservative measured setting:
the labelled doorway replay retained 4/4 handoff events and zero false events,
while the full production replay's median cycle fell by about 5% versus 640.
The setting is tuned for the production 1920x1080 landscape cameras; portrait
liveness footage remains a quality workload and is not evidence of a universal
speedup. Use `--detector-max-side 640` when deliberately reproducing the rollback
comparator; do not lower it to 576 without repeating the face/track acceptance
checks because that faster setting changed observed track and face-candidate
opportunities.

The generated Jetson runtime config also contains
`recognition.face_path_mode`. Deploy keeps this at `scrfd`, the current
production behavior. The reversible `pose_first_hybrid` value is qualification
only until production-order A/B, independent identity/liveness evidence, and a
Jetson face-bearing smoke/soak pass it; switching back is one config edit
followed by an engine restart.

After deployment, a warm 120-second live-stack soak passed every gate: both
camera readers held 27 FPS (54 combined), detector p50 stayed at 23.1 ms, no
reader restarted, no runtime failure was logged, stable engine RSS growth was
0 MiB, peak temperature was 57.9 C, and OC3 did not change. The initial
10-minute observation included one startup IPC sample before the stack settled;
the warm follow-up is the accepted soak result.

The current capture handoff uses a five-slot shared-memory ring and a
reference-counted read lease. It removes the parent-side full-frame copy from
the inference path (the live `parent_copy_ms` metric is expected to remain
0.0), while the preview publisher copies only its rate-limited accepted frames.
The camera writer never waits for a consumer; `ring_no_free_slots` reports any
temporary ring exhaustion, and an unconsumed packet is released when a camera
is explicitly marked down so startup recovery cannot pin the other pipeline.
Status JSON is coalesced on a background publisher; expensive rolling metric
snapshots refresh periodically, while current frame/state fields continue to
update with the status file.

For a blank Jetson or an intentional checkpoint refresh, add
`-WithRootModels -ForceLarge` to the sync command; this transfers the large
AdaFace files and is intentionally not part of the normal deploy path.

To change AdaFace checkpoints, do not point the engine at new weights until the
active identities have been rebuilt from verified enrollment frames. The
checkpoint migration tool is deliberately fail-closed: it reports every active
identity missing a completed Convex/R2 source session (or its verified R2 media)
and makes no change until
all are recoverable.

New enrollment sessions now carry an immutable JPEG manifest (object key,
size, SHA-256, and capture metadata). The worker reads each R2 object back and
records `verified`, `missing`, or `corrupt`; `sourceMediaState=retained` on an
older session is only historical metadata. A missing-media audit blocks model
migration and cleanup rather than allowing the last working matcher to be
discarded.

The current CVLFace IR101 path also corrected the checkpoint color convention
from the pre-switch BGR vectors to the published RGB contract. Its `-rgb-v1`
backend namespace makes an old local store incompatible by design; rebuild it
with the migration tool or re-enroll identities before relying on recognition.

If an old identity can be re-enrolled later, use `--allow-missing` to omit it
from the new matcher; it will remain unknown until a fresh WebFace enrollment.

Before changing a checkpoint, verify that the browser enrollment sources are
still readable without loading a model or disturbing the live engine:

```bash
python jetson/tools/migrate_adaface_webface12m.py --audit-sources
```

The R2 bucket must retain completed enrollment media for as long as a checkpoint
migration may be needed; Convex session metadata alone cannot recreate embeddings.

The current seven per-image vectors plus one template centroid are one derived
matcher store, not two enrollments. New stores are isolated by a complete
backend namespace and model manifest. Retire an old namespace only after the
replacement has been rebuilt from verified media, switched as the active
backend, cold-loaded, smoke-tested, rolled back once, and passed the guarded
retention period. Those facts are persisted as release evidence and checked by
the cleanup mutation. `purged` source media cannot satisfy a future rebuild
gate. Do not run the cleanup mutation against the active legacy store; with
missing source media it must remain the recovery path.

Do not use a global reset for an ordinary checkpoint change; use the migration
tool above. The legacy reset is retained only for an intentional, explicitly
authorized cutover. It now performs a read-only retirement preflight for every
backend, refuses the active backend or missing source media, and leaves source
photos alone:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/tools/reset_enrollment_identities.py --apply --confirm DELETE_ALL_IDENTITIES
systemctl --user start smartcampus-engine.service
```

After the audit reports no missing identities, stop only the engine, apply the
rebuild, then start it again. The kiosk and operator remain available:

```bash
systemctl --user stop smartcampus-engine.service
python jetson/tools/migrate_adaface_webface12m.py --apply
systemctl --user start smartcampus-engine.service
```

The tool verifies that the engine is stopped before any `--apply` work. It also
refuses to guess when multiple source namespaces are populated. A rerun with an
already-populated target namespace must explicitly use `--replace-target`; that
clears only the target after the new vectors have been rebuilt, while preserving
the old source namespace for recovery. If a publish fails, the target may be
partial but remains inactive until the local registry and model config switch;
rerun with `--replace-target` after reviewing the report. Revalidate genuine,
impostor, and liveness thresholds on replay data before treating the new matcher
as production-ready.

Offline links:

- direct Ethernet: Windows `192.168.77.1`, Jetson `192.168.77.2`;
- NVIDIA USB/RNDIS: Windows `192.168.55.100`, Jetson `192.168.55.1`.

Do not configure a gateway on either point-to-point profile.

## Power and memory policy

- NVIDIA supported 25W mode;
- `nvfancontrol` cool profile;
- CPU DVFS/idle enabled;
- validation hold: GPU 816 MHz and EMC 3199 MHz;
- never select the 918 MHz GPU ceiling;
- service memory warning/critical thresholds: 1024/512 MiB available;
- systemd engine bounds: 6 GiB high, 6.5 GiB maximum;
- `MALLOC_ARENA_MAX=2`;
- `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.80,max_split_size_mb:128`.

While the opt-in SmartCampus performance lease is active, it also sets each
discovered cpufreq policy governor to `performance` and snapshots/restores the
exact prior governors. It does not change CPU min/max limits, nvpmodel, or the
validated 816 MHz GPU / 3199 MHz EMC safety boundary. A policy-topology change
causes activation to roll back rather than leaving one policy unmanaged.

The performance lease falls back after a new OC3 event. OC3 is cumulative, so
acceptance compares the count before and after a run rather than expecting zero.
Do not use `torch.cuda.empty_cache()` or periodic full garbage collection in the
frame loop.

## Status and logs

```powershell
.\dev.ps1 jetson desktop status
.\dev.ps1 jetson desktop logs
.\dev.ps1 jetson health
.\dev.ps1 jetson exec "cat /dev/shm/smartcampus/status.json"
```

The structured status file refreshes about twice per second; the concise
service health log is emitted every ten seconds, not per frame. Status reports
capture and processed FPS, frame age/replacements, paired ratio, rolling stage
p50/p95, RSS/available/swap/CUDA memory, temperatures/clocks/OC3, camera
restarts, enrollment state, and uptime. Expensive rolling metric snapshots are
cached for a short interval so telemetry does not compete with inference.

`smartcampus-telemetry.service` starts before the engine and samples that status
every ten seconds into
`~/.local/state/smartcampus/telemetry/engine-health.jsonl`. It persists only an
allowlisted operational summary: PID/uptime/state, throughput and latency,
memory/CUDA/swap, thermals/clocks/OC3, and camera health counters. It never
copies tracks, identity labels, enrollment records, passage events, frames, or
images. The base file and eight backups are each capped at 8 MiB (72 MiB total),
created with user-only permissions, and written by a low-priority sidecar so a
collector problem cannot block inference. `jetson health` fails when this file
is missing or older than 30 seconds.

The physical kiosk reads the two latest-only preview streams at its configured
display rate (10 FPS in the shipped Jetson settings) and checks the status file
twice per second. It redraws only when a new preview sequence or attendance/state
signature arrives. The operator client uses the same bounded preview streams at
10 FPS and status snapshots at 2 Hz; camera controls are cached and requested
only when the selected camera or engine process changes. Its preview caption
shows the camera role, shortened camera name, raw camera delivery rate, and AI
processing rate so a camera-side delivery issue is not confused with an
inference-throughput limit. Neither desktop client polls or owns the
camera/model pipeline.

For deeper service checks, use the repeatable probes in `jetson/tools/` (for
example `bash jetson/tools/probe_stack.sh` or `bash jetson/tools/soak_probe.sh`).
The probes target the current telemetry, engine, kiosk, operator-display, and
operator units; they do not inspect the retired `smartcampus-desktop.service`.
`jetson health` is the normal single-command version: it reports every expected
service with state, PID, restart count, and resident memory; includes the actual
operator process in the process view; distinguishes the engine, IPC, local VNC
endpoint, OpenSSH, and optional Tailscale SSH; and returns a failure status when
an expected SmartCampus service is inactive. A missing Tailscale SSH badge is
not mistaken for a pipeline failure. Keep only machine-specific
connection settings and generated target configuration in ignored `.codex/`.

The operator and kiosk may be restarted independently:

```bash
systemctl --user restart smartcampus-operator.service
systemctl --user restart smartcampus-kiosk.service
```

The engine PID and model memory must not change.

## Acceleration and cameras

```bash
python jetson/tools/check_runtime_acceleration.py
python jetson/tools/camera_diagnostics.py --config .codex/jetson_production_config.json
```

Trust a benchmark only after confirming TensorRT/CUDA providers. CPU ONNX
Runtime can otherwise look like a pipeline regression. Camera diagnostics stop
the engine temporarily because only one process may own each UVC device.

## Soak acceptance

Use the production monitor:

```bash
python jetson/tools/soak_jetson_kiosk_stack.py \
  --duration-hours 18 \
  --interval-seconds 10 \
  --output output/soak/production-18h.json
```

The monitor allows 20 seconds of expected engine initialization by default;
those startup samples are reported but excluded from health gates. Use
`--startup-grace-seconds 0` only when intentionally testing cold-start
behavior.

Pass conditions:

- no engine restart, OOM, NvMap failure, CPU inference fallback, or new OC3;
- no unbounded queue or memory growth;
- RSS growth no greater than 256 MiB after the first stable 30 minutes;
- final 30-minute detector p50 no worse than 15% over the first stable window;
- final normalized combined FPS at least 90% of the initial stable value;
- sustained temperature below 70°C.

Also verify under load that one browser enrollment becomes matchable without an
engine restart and throughput returns to baseline, and that unplug/replug of
either camera recovers without restarting its peer.

Enrollment acceptance must also confirm that the live engine remains the only
GPU/model owner: the puller atomically claims one session, uses its persistent
embedder, and admits one bounded low-priority GPU request between live batches.
SCRFD remains per frame; accepted AdaFace crops use warmed batches of at most
four. Browser uploads and Jetson R2 downloads are each bounded to three
concurrent network tasks, while CUDA remains serialized. Check that capture
stays at least 29 FPS per camera over rolling 10-second windows, processed FPS
stays at least 90% of the quiet-scene baseline, no queue timeout or camera
restart occurs, stale claim owners cannot complete or retry a session, and the
local registry remains unchanged when download, decode, or cloud publish fails.
A successful session writes only a bounded local LCD thumbnail from an already
accepted frontal crop; the original JPEGs remain in R2 for future
embedding-model rebuilds. Processing logs include claim, verification,
download, and embed/commit durations for each session.

### Accepted production soak

`output/soak/production-18h-r2.json` passed on 2026-07-28 after 64,800 seconds
and 6,418 samples:

- one engine PID for the complete run and zero camera-reader restarts;
- 54.0 combined median and final FPS with 100% paired batching;
- detector p50 changed from 26.110 ms to 26.361 ms;
- stable engine RSS changed by -8.0 MiB;
- maximum temperature was 60.5°C;
- OC3 remained 2 before and after;
- no CUDA, NvMap, OOM, or production runtime failure was logged.

An earlier run failed late in AdaFace when `cublasCreate` attempted its first
workspace allocation under long-running memory pressure. The accepted soak
warmed AdaFace on its permanent CUDA-owner thread for batch sizes one and two.
The current default warms batch four as well; do not remove that startup
warm-up or defer its first forward to a live face.

Post-soak checks completed the remaining gates:

- a seven-image browser enrollment completed through the shared live model
  stack with no engine restart;
- each camera child was killed independently and recovered to paired
  52.5 FPS without changing the engine PID;
- operator and kiosk restarts left the engine at 54 FPS on the same PID;
- a manual camera-control write returned matching applied readback and disabled
  face-priority exposure.

The 2026-08-02 resource-flow acceptance run lasted 120 seconds on the exact
deployed code: 57.0 combined median FPS (28.5 per camera), 100% paired
batching, zero ring exhaustion, zero reader restarts, -0.746 MiB stable engine
RSS growth, detector p50 23.408 ms in both initial and final windows, 58.2 C
maximum temperature, and OC3 unchanged at 2. The final desktop clients also
held steady without a preview stall. The fixed-shape YOLO buffer experiment
preserved detections but was slower end-to-end and was not shipped.

The scheduler margin was subsequently measured at 1.00 and 0.98 on warm
120-second quiet-scene runs. The accepted 0.98 setting reached 58 combined
median batches/s (29 per camera), 100% paired batching, zero ring exhaustion or
reader restarts, stable RSS, sub-60 C temperatures, and unchanged OC3. The
1.00 result reached 59 combined median batches/s but is kept as a diagnostic
ceiling because it leaves no delivery-jitter margin. A face-heavy replay did
not show a repeatable end-to-end gain from concurrent SCRFD calls, so that
experimental path was not shipped. AdaFace now reuses its warmed batch-1 through
batch-4 CUDA input buffers with bit-identical output. A separate batch-scaling
probe measured 57.49, 28.56, and 15.61 ms per face for batches 1, 2, and 4;
batch 8 was rejected because its total call and reserved-memory costs rose.
The pose-keypoint crop experiment remains shadow-only: the guarded,
camera-profile-calibrated hybrid reached about 11.38 paired replay cycles/s
versus 10.42 for SCRFD-only with exact quality-decision parity on 261 overlap
samples, but an unseen raw clip set had a 0.941 median embedding cosine and
the calibration reference is SCRFD rather than human labels. Keep the SCRFD
fallback and do not make the bypass the production default until labeled
identity/liveness validation is complete.

`tools/benchmark_active_full_pipeline.py` now refuses to run while the
production engine service is active. Stop `smartcampus-engine.service` first;
this prevents a second TensorRT/SCRFD/AdaFace owner from causing a unified
memory failure that would invalidate the measurement.

Capture-child frame sequences restart at zero. `CaptureWorker` therefore owns
the monotonic engine frame index across reader lifetimes; using the child-local
sequence directly stalls scheduling and face cadence after recovery.

## Recovery

Capture children restart independently with bounded backoff. Systemd restarts
the complete engine only after an unrecoverable GPU/model failure.

```bash
systemctl --user restart smartcampus-engine.service
journalctl --user -u smartcampus-engine.service -n 200 --no-pager
```

If the engine reports offline while its service is active, inspect the concise
fatal error first. Do not launch another camera/model process beside it.
