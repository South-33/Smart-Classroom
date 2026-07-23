# Jetson Pilot Runbook

SmartCampus uses the Jetson Orin Nano Super as the active first-pilot edge target, not as the long-term architecture ceiling. Xavier NX remains only a compatibility and pessimistic stress target. Optimize the measured Orin path without reshaping the later stronger-GPU architecture around either board.

## Target Boards

| Board | Recommended NVIDIA stack | What to trust |
| --- | --- | --- |
| Jetson Xavier NX 16GB | JetPack 5.1.5 / Jetson Linux 35.6.2 when available for the carrier / Ubuntu 20.04 | Compatibility, camera behavior, ARM64 dependency issues, and pessimistic performance stress. |
| Jetson Orin Nano Super | JetPack 6.2.x or newer supported JetPack 6 image / Jetson Linux R36.x / Ubuntu 22.04 | Final first-pilot validation, power mode, and real edge FPS/cadence decisions. |

NVIDIA describes JetPack as the Jetson development stack that includes the Ubuntu desktop environment, Jetson Linux, CUDA, cuDNN, TensorRT, multimedia, graphics, and computer-vision libraries. JetPack 6.2.1 is Ubuntu 22.04 based, while Xavier NX should remain on the latest supported R35/JetPack 5 line unless NVIDIA or the carrier-board vendor explicitly supports something newer. NVIDIA currently lists Jetson Linux 35.6.2 as the latest production release for JetPack 5.1.5, with Ubuntu 20.04 and Xavier NX support.

Sources:

- NVIDIA JetPack introduction: https://docs.nvidia.com/jetson/jetpack/introduction/index.html
- JetPack 5.1.5 release notes: https://docs.nvidia.com/jetson/archives/jetpack-archived/jetpack-515/release-notes/index.html
- Jetson Linux 35.6.2 release page: https://developer.nvidia.com/embedded/jetson-linux-r3562
- JetPack 6.2 release notes and Orin Super Mode: https://docs.nvidia.com/jetson/jetpack/6.2/release-notes/index.html
- JetPack 6.2 install/setup notes: https://docs.nvidia.com/jetson/jetpack/6.2/install-setup/index.html
- Jetson Linux R36.4.4 Orin Nano Super power modes: https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html

## Operating Model

Keep the laptop as the main development machine. Treat the Jetson as a remote hardware runner with the cameras attached.

Recommended flow:

1. Flash the official NVIDIA image for the board.
2. Complete first boot with a monitor/TV once if possible.
3. Enable SSH.
4. Install Tailscale or keep both machines on the same LAN.
5. Clone or sync this repository to the Jetson.
6. Use laptop edits plus `dev.ps1 jetson sync`, or VS Code Remote SSH when intentionally working directly in the Jetson checkout.

Use the Jetson GUI only when testing the actual desktop operator experience. For performance work, prefer headless command-line benchmarks so the desktop compositor and remote display do not distort timings.

## Current Orin Nano Super Pilot

Current operational state: July 2026. The Jetson runs one camera/GPU engine plus two independent display clients. With `detector_max_side = 640` and zero-wait latest-frame ring-buffer alignment, YOLO 2x batch `Detect` latency sits at a flat **34.3 ms – 34.9 ms** (~52.5 Combined AI FPS) with 100% paired 2x batching and **2.89 ms** disaggregated system overhead. The physical mixed-camera pipeline, shared SCRFD/AdaFace stack, cloud enrollment worker, timestamped face-priority exposure, 600x1024 kiosk, and separate 1920x1080 VNC operator desktop are deployed and verified.

The pilot repo lives at `~/SmartCampus2`. Local credentials, host aliases, addresses, ports, and private connection details belong only in ignored `.codex/` files, especially `.codex/jetson.env`; do not add them to this runbook.

Use `dev.ps1 jetson vnc` for the normal operator workspace. It forwards Windows `localhost:5904` to the Jetson's localhost-only VNC server on `5901`, which exposes an independent Xvfb `:1` session fixed at `1920x1080`; it does not mirror or resize the physical LCD. `dev.ps1 jetson vnc screen` is the explicit diagnostic path for the physical `:0` mirror (`5902 -> 5900`). Install `dev.ps1 jetson vnc install` once to keep the operator tunnel reconnecting silently at Windows logon. Tailscale reachability alone does not create either localhost tunnel.

The 1024x600 LCD is bound to the physical `DP-1` output and rotated right, yielding a 600x1024 logical kiosk canvas. Configure it only after `xrandr --query` confirms the output name:

```bash
bash tools/configure_jetson_kiosk_display.sh --output DP-1 --rotation right --width 600 --height 1024 --refresh-fps 10
```

The existing fake DisplayPort EDID remains a recovery tool for a disconnected panel, not the operator desktop. To toggle it intentionally:

```bash
sudo /usr/local/sbin/smartcampus-enable-fake-display
sudo /usr/local/sbin/smartcampus-disable-fake-display
```

The VNC client handles operator-session clipboard directly. Any machine-specific reverse-clipboard helper belongs outside the repository under the local Codex configuration.

The board currently runs Ubuntu 22.04 / L4T R36.4.7 userspace with a 5.15.148-tegra kernel. QSPI/UEFI still reports an older R36.4.3 bootloader, so `nv-l4t-bootloader-config.service` was disabled after it kept recreating the same post-install reboot notification. Re-enable that service only when intentionally revisiting bootloader capsule updates, preferably with SDK Manager or a recovery-flash plan ready.

## Laptop-to-Jetson Sync

Use the root developer helper as the normal laptop-to-Jetson front door:

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson exec "python tools/jetson_smoke_test.py"
.\dev.ps1 jetson script .\tmp\probe_jetson.sh
.\dev.ps1 jetson plan
.\dev.ps1 jetson sync
.\dev.ps1 jetson shell
.\dev.ps1 jetson vnc
```

The sync helper prints an estimated payload size, file count, and largest included files before copying anything. By default it excludes `.git`, `.codex`, virtual environments, unpromoted `data/`, `models/`, `output/`, `tmp/`, local agent folders, Vercel output, node modules, private liveness fixtures, and large capture folders. The promoted doorway ONNX is the deliberate exception: normal sync copies that small runtime artifact without transferring every model. Device-local runtime/data folders remain protected from `rsync --delete`.

The wrapper keeps the day-to-day interface small while routing to the lower-level helpers. It is meant to remove the recurring hassles: PowerShell/SSH/Bash quoting, forgetting to activate `.venv`, forgetting to `cd` into the repo, accidentally syncing huge local fixtures, and LAN-vs-Tailscale target drift.

For anything more complex than a tiny one-liner, `exec`/`script` stages a temporary Bash script on the Jetson so heredocs, quotes, `$` expansion, and regexes behave normally:

```powershell
.\dev.ps1 jetson exec "python tools/jetson_smoke_test.py"
.\dev.ps1 jetson script .\tmp\probe_jetson.sh
```

The helper automatically enters the configured remote checkout and activates `.venv`. The lower-level scripts in `tools/` are implementation details for unusual debugging, not separate workflows to memorize.

The saved school Wi-Fi connection is configured to autoconnect with priority `50`; credentials remain only in NetworkManager and are not stored in this repository. USB-C device mode is also active. During the July 15 Windows test, the USB Ethernet path initially worked at Jetson `192.168.55.1`, then Windows lost its RNDIS DHCP lease and fell back to a `169.254.x.x` address after the Wi-Fi transition. That was a host USB-network lease/link failure, not an SSH-key or SmartCampus failure. Prefer LAN SSH for normal work; if USB recovery is needed, reconnect the gadget interface and confirm the Windows adapter has a `192.168.55.x/24` address before debugging SSH.

For offline laptop work, the Jetson also has a persistent `SmartCampus Laptop Link` Ethernet profile on `192.168.77.2/24`, with no gateway and `never-default` enabled so it cannot steal the internet route from Wi-Fi. `dev.ps1 link ethernet` configures the Windows adapter as `192.168.77.1/24`; `dev.ps1 link dhcp` restores it afterward. This direct Gigabit Ethernet path is the preferred no-Wi-Fi connection. USB-C/RNDIS remains the simpler cable-only fallback and can be made deterministic with `dev.ps1 link usb`. The exact commands are kept in [`development.md`](development.md#working-without-wi-fi).

Useful switches:

- `-PlanOnly`: show what would sync without connecting or copying.
- `-WithDataModels`: include `data/models/` for AdaFace/PAD model assets.
- `-WithRootModels`: include root-level `.pt`/`.onnx`/`.engine` artifacts and `models/`; normal code syncs preserve but do not resend them.
- `-WithLivenessTest`: include local liveness fixtures only when deliberately benchmarking.
- `-All`: include git, data models, benchmarks, jobs, root models, and liveness fixtures.
- `-Exclude "path/or/glob"`: leave a path out of the archive and protect it on the Jetson.
- `-ForceLarge`: allow payloads over `-LargeThresholdMB` after reviewing the plan.

Most code syncs should stay small. If the plan shows a surprise multi-GB file, exclude it or move it to a proper model/data artifact path before syncing.

## First Boot Checklist

Run these on the Jetson before installing SmartCampus:

```bash
cat /etc/nv_tegra_release
cat /etc/os-release
uname -m
nvpmodel -q
tegrastats
```

For Orin Nano Super, confirm the board was flashed with a Super-capable configuration before assuming MAXN_SUPER behavior is available. NVIDIA notes that some upgrades alone do not enable Super Mode if the original flash configuration did not support it.

## Python Environment

Use a virtual environment. Prefer NVIDIA-provided or Jetson-compatible wheels for PyTorch and acceleration packages; generic x86_64 install commands from a laptop are not portable to ARM64.

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git v4l-utils
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[prototype]"
```

Then install the Jetson-compatible PyTorch/torchvision package that matches the JetPack release. Do not assume the normal PyPI `torch` wheel is correct on Jetson.

For the Orin Nano Super R36.4.x pilot, the working environment uses `python3 -m venv --system-site-packages`, NVIDIA Jetson AI Lab wheels for PyTorch/torchvision/ONNX Runtime, NumPy `<2`, and the system OpenCV build from `/usr/lib/python3.10/dist-packages`. Avoid raw generic reinstalls that pull `opencv-python` or NumPy 2 back over this setup; that can break GStreamer camera support and Jetson system packages.

OpenCV note: `opencv-python` can work for many tasks, but Jetson camera behavior is usually better with system/GStreamer-enabled OpenCV. If camera capture looks wrong, verify `cv2.getBuildInformation()` before changing SmartCampus code.

ONNX Runtime note: `onnxruntime-gpu` in `pyproject.toml` is a laptop-friendly dependency, but Jetson needs a JetPack-specific ONNX Runtime build. If `CUDAExecutionProvider` or `TensorrtExecutionProvider` is missing, treat that as an environment issue first.

## Smoke Test

After installing the package, run:

```bash
python tools/jetson_smoke_test.py --json-output output/jetson_smoke.json
python tools/check_runtime_acceleration.py --allow-cpu --json-output output/jetson_acceleration.json
```

The smoke test reports platform, Jetson release files, package versions, available ONNX Runtime providers, PyTorch CUDA state, OpenCV build hints, model files, and import health. It intentionally does not fail just because CUDA or TensorRT is missing; use `tools/check_runtime_acceleration.py` without `--allow-cpu`, and with `--require-trt` when TensorRT is expected, to enforce acceleration once the environment is supposed to be ready.

For a one-command headless bring-up sequence that saves reports under `output/jetson_bringup/`, run:

```bash
python tools/jetson_bringup_check.py --camera 0 --camera 1
```

Use `--skip-benchmarks` for a fast environment/camera-only pass, and `--dry-run` to print the exact commands before running them.

## Camera Checks

List devices:

```bash
v4l2-ctl --list-devices
v4l2-ctl --list-formats-ext -d /dev/video0
```

Then run the project camera harness:

```bash
python tools/camera_diagnostics.py --config .codex/jetson_runtime_config.json --camera 0 --preview-frames 120 --warmup-frames 20 --log-every 30 --json-output output/jetson_camera_0.json --fail-on-error
python tools/camera_diagnostics.py --config .codex/jetson_runtime_config.json --camera 2 --preview-frames 120 --warmup-frames 20 --log-every 30 --json-output output/jetson_camera_2.json --fail-on-error
```

Pass the Jetson runtime config when testing the current pilot cameras; otherwise the harness uses generic defaults and can fail before applying the V4L2 profiles. For two-camera testing, plug both cameras into the Jetson or a powered USB topology that can actually sustain them. If capture drops or freezes, check USB bandwidth, power, negotiated format, and `tegrastats` before changing detection code.

## Benchmark Order

Run in this order so failures are easy to localize:

```bash
python tools/check_runtime_acceleration.py --allow-cpu --json
python tools/benchmark_yolo_only.py
python tools/benchmark_full_pipeline.py --max-frames 300 --output output/jetson_full_pipeline.json
python tools/benchmark_live_camera.py --camera 0 --output output/jetson_live_camera.json
python tools/benchmark_dual_stream.py --output output/jetson_dual_stream.json
```

If benchmark defaults need local fixture paths, adjust only the command arguments or local config. Do not commit private camera clips, manifests, or bulky output.

## TensorRT Detector Engine

On Orin Nano Super, the detector is the primary bottleneck. Build YOLO TensorRT engines on the Jetson itself because TensorRT plans are tied to the target GPU, TensorRT version, and shape profile.

```bash
python tools/jetson_prepare_yolo_engine.py --model yolo26n.pt --imgsz 800 --batch 2 --write-config --face-det-size 320
python tools/warm_face_detector_cache.py --config .codex/jetson_runtime_config.json
python tools/benchmark_yolo_only.py --model yolo26n.engine --mode predict track --max-frames 120
python tools/benchmark_full_pipeline.py --config .codex/jetson_runtime_config.json --max-frames 120
python -m smartcampus.desktop
```

The current pilot uses a dynamic FP16 `yolo26n.engine` built on the Orin Nano Super; it is about `8.8MB`. Keep `.engine` files local and ignored because TensorRT plans are hardware/version specific. The prep command writes `.codex/jetson_runtime_config.json`, also ignored, so Jetson desktop runs auto-select the local TensorRT engine and Jetson-calibrated SCRFD size without breaking laptop defaults. Use `SMARTCAMPUS_CONFIG=/path/to/config.json` or `--config` only when intentionally overriding the default. PyTorch `half=True` was tested first and was slightly slower on this board while emitting per-frame deprecation warnings, so do not add it as a production runtime switch unless a fresh benchmark reverses that result.

The generated Jetson config also runs SCRFD through ONNX Runtime TensorRT in FP32, with CUDA and CPU fallbacks. `tools/warm_face_detector_cache.py` builds the hardware-local engine before the first live person arrives. The cold build takes about `35s`; later processes load the cached engine from `~/.cache/smartcampus/tensorrt/scrfd`. Delete and rebuild that cache after changing the SCRFD model, ONNX Runtime version, TensorRT version, or Jetson hardware. Do not copy these cache files between devices.

Install or refresh the detached production stack with:

```bash
bash tools/install_jetson_desktop_service.sh
```

The compatibility installer delegates to `tools/install_jetson_kiosk_services.sh`, which creates four user services:

- `smartcampus-engine.service`: owns both V4L2 devices, TensorRT/ONNX Runtime/PyTorch models, tracking, Face ID, exposure control, occupancy, and hosted enrollment sync.
- `smartcampus-kiosk.service`: reads only bounded `/dev/shm/smartcampus` preview/status IPC on physical display `:0`.
- `smartcampus-operator-display.service`: owns the independent Xvfb/XFCE/x11vnc `:1` session at 1920x1080.
- `smartcampus-operator.service`: runs the full PySide6 operator UI with `--external-engine`; it reads IPC and manages the shared enrollment registry without opening cameras or loading a second inference stack.

The engine publishes each stream through a versioned, reader-validated double buffer and writes status atomically. Clients reconnect after either side restarts; closing or resizing a display cannot stop AI processing. Inspect the stack with:

```bash
systemctl --user status smartcampus-engine.service smartcampus-kiosk.service smartcampus-operator-display.service smartcampus-operator.service
journalctl --user -u smartcampus-engine.service -f
python tools/soak_jetson_kiosk_stack.py --duration 600 --output output/jetson_kiosk_soak.json
```

A cold engine start may remain at `PIPELINE STARTING` for roughly one minute while the three inference stacks initialize. `RUNNING` is published only after both cameras have processed and published a real preview frame; clients continue waiting and reconnect without being restarted.

Install the measured runtime performance profile once on the Jetson:

```bash
sudo bash tools/install_jetson_performance_profile.sh
```

Installation makes the measured root-owned GPU+EMC lease available and selects NVIDIA's built-in `cool` fan profile, preserving the original fan configuration at `/etc/nvfancontrol.conf.smartcampus-original`. The production user service enables the lease after the July physical soak; ad-hoc launches remain opt-in with `SMARTCAMPUS_JETSON_PERFORMANCE=1`. Empty scenes hold the supported 25W mode's GPU at 612 MHz and EMC at 3199 MHz. A detected person asynchronously raises only the GPU floor to 816 MHz for subsequent tracking/FaceID frames, and repeated detections extend a five-second hold before returning to 612 MHz. CPU DVFS/idle and `nvfancontrol` stay active. The activity controller never blocks inference, never selects the rejected 918 MHz ceiling, and permanently abandons the lease for that process if OC3 increments. The hook is fail-open and the service performs stale-owner cleanup after exit. Inspect or recover it with:

```bash
sudo /usr/local/sbin/smartcampus-jetson-performance status
sudo /usr/local/sbin/smartcampus-jetson-performance restore --all
```

July 2026 measurements with `detector_max_side=800`, `yolo26s.engine`, and 90 timed fixture frames:

- YOLO-only tracking improved from about `18.3-19.0 FPS` with `yolo26s.pt` to `22.1-26.2 FPS` with TensorRT.
- Full live-like pipeline improved from about `13.8-16.3 FPS` to `14.7-17.6 FPS`; face/SCRFD work becomes the next bottleneck after detector acceleration.
- Dual detector-only true batch improved from about `14.7` to `17.5` pair-FPS, and stacked from about `17.6` to `19.2` pair-FPS.

After TensorRT, SCRFD `face_det_size` became the next useful Jetson knob. On the same fixture clips, `320x320` matched or slightly improved detection yield versus `640x640` while reducing median SCRFD latency. With `yolo26s.engine` plus `face_det_size=[320, 320]`, a 120-frame full-pipeline run measured `17.37 FPS` on `phone_indoor_fullbody_walk.MOV` and `18.24 FPS` on `phone_backlit_close_walk.MOV`.

Latest July 2026 sanity run after the remote-desktop and camera bring-up, using `yolo26s.engine`, `face_det_size=[320,320]`, and 120-frame live-like fixture runs:

- Jetson Orin Nano Super: `15.38 FPS` on `phone_indoor_fullbody_walk.MOV`, `17.78 FPS` on `phone_backlit_close_walk.MOV`.
- Current laptop Python environment: `31.18 FPS` and `40.32 FPS` on the same clips, but ONNX Runtime reported CPU-only face detection locally, so treat this as current-environment comparison rather than ideal laptop-GPU ceiling.

The subsequent same-board `yolo26n.engine` comparison promoted `n` for the constrained Jetson pilot while leaving the portable YOLO26s preset family unchanged:

- Indoor/backlit YOLO-only tracking improved from `23.17/20.04` to `28.86/25.44 FPS`; full live-like throughput improved from `14.04/17.00` to `16.92/19.79 FPS`.
- Post-suppression usable-track yield stayed effectively equal on those fixtures. On three real Arducam clips, `n` retained or increased person observations; on the one-person low-light clip it reduced duplicate tracks from `1.78` to `0.99` per frame and improved full throughput from `9.76` to `11.09 FPS`.
- Dual detector true batch improved from `16.87` to `18.20` pair-FPS, stacked inference from `18.54` to `21.35`, and parallel per-camera inference from `15.30` to `18.02`; person-box yield was `1.08` versus `1.02` per pair.

Use the LAN SSH alias from `.codex/jetson.env` when available; it avoids overlay-network SSH prompts and is faster for repeated benchmark loops. Keep the overlay-network alias as the remote fallback.

`dev.ps1 jetson deploy` regenerates the ignored runtime config after syncing. Its hardware check briefly stops an active `smartcampus-engine.service` so camera diagnostics can own the devices, then restarts the engine even when a check fails. SIGTERM stops live jobs and shared-memory capture readers before exit; `ExecStopPost` remains the crash fallback for the clock lease. A zero-camera result is a failure, not a pass.

The generated runtime config also applies Jetson capture profiles for the current USB cameras. Device indexes can change by port/reboot, so camera-name/profile matching places the inside ELP in slot A and the outside B0497 in slot B without hardcoding `/dev/video*`; doorway semantics still come from the matched profile, not the UI slot. The ELP uses `1920x1080` MJPG at requested `30 FPS` through bounded four-thread GStreamer software decode, Manual Mode `1`, startup shutter/gain `20/0`, physical shutter range `1..313`, Gain `0..100`, Saturation `100`, and face/person/scene luma targets `105/95/95`. The B0497 uses `1920x1080` YUYV at requested `30 FPS`, driver-minimum Gain `100`, preferred shutter `5..15`, emergency ceiling `30`, and targets `70/70/70`. Exact exposure rationale and calibration evidence live in `camera.md`. Queued writes, settling frames, and frames captured before a completed write are not remetered; firmware auto/ultra-low-light switching remains disabled.

The gain controller is not HDR and does not add a model pass. `tools/benchmark_adaptive_exposure.py` measured about `1.02 ms` per 1080p two-face metering update, or roughly `1.02%` of one CPU core at 10 Hz, on the pilot Orin.

The production process limits each AdaFace forward pass to two faces and preserves candidate order across chunks. This keeps the normal batch-2 throughput benefit while bounding activation allocations during multi-person bursts after Qt, both camera rings, YOLO, and SCRFD are resident. Use `SMARTCAMPUS_ADAFACE_MAX_BATCH_SIZE=0` only when intentionally benchmarking AdaFace in isolation; a larger isolated batch fitting does not establish that it is safe in the full desktop process.

Calibrate the B0497 gain response with SmartCampus closed and a completely fixed scene/lighting setup:

```bash
python tools/calibrate_camera_gain.py \
  --write-config .codex/jetson_runtime_config.json
```

The sweep restores the original gain, prints its measurements and fit, and stores the fitted inverse response gamma as `adaptive_exposure.exposure_response_power` when `--write-config` is supplied. Accept only a fit with at least three usable non-black/non-clipped samples and strong `r_squared`; otherwise repeat under representative doorway lighting. Restart the desktop after writing the config.

July 2026 USB/capture probe: the four Type-A ports can negotiate SuperSpeed when tested individually. In the current two-camera layout, Arducam is on the `5000M` USB3 path and production reads `1920x1080` YUYV at `30 FPS`; the ELP is on `480M` USB2 and production reads `1920x1080` MJPG at `30 FPS`. Keep the Arducam on SuperSpeed because it falls back to `1280x720@10` on USB2. Native 60 FPS Arducam and full-resolution ELP modes remain diagnostic/calibration options, not 24/7 production defaults.

All portable and Jetson camera profiles default low-light detector denoise off. The Arducam profile keeps the calibrated temporal implementation available only for explicit experiments; when deliberately enabled, it affects only the detector input copy while the camera reader and displayed/raw frame stay unsmeared. The configured `metric_interval=6` path measured `10.32ms` average on the low-light fixture (`9.45ms` filter-only); the interval-1 generic path was `14.60ms`. Do not enable it by default or move it into the camera reader/preview path without new evidence.

`tools/benchmark_live_camera.py` waits for model startup and the first processed frame before warmup, then reports both observed wall-clock throughput and latency-derived capacity. Its timing includes input copies, denoise, detector, identity, rendering, exposure observation, and stage-frame publication. This is the authoritative harness for a real connected camera; fixture benchmarks remain useful for repeatable behavioral comparisons.

The B0497 uses OpenCV V4L2. The ELP originates at V4L2 but uses GStreamer software MJPEG decode; direct OpenCV at full resolution measured `19.43 FPS`, bounded `jpegdec` measured `30.14 FPS`, `nvjpegdec` could not negotiate the UVC stream, and `nvv4l2decoder` reproduced unified-memory failure with the full model stack. `tools/benchmark_camera_decode.py` preserves the comparison. Each camera has its own spawned reader-pinned three-slot process, and the AI parent accepts only one pending latest-frame copy per stream.

## Continuous Power And Thermal Policy

The `25W` power mode is a performance envelope, not a command to draw 25 watts continuously. During the July desktop run, the board reported about `9.3W` input power and roughly `54-56C` CPU/GPU/SoC temperatures while the app was active. A July 15 offline full-pipeline cap sweep with the camera unplugged reported about `6.5-6.7W`, roughly `53C`, zero swap, and short `99%` GPU bursts. A later locked-clock fixture run peaked near `10.1W` and `56.8C`, with no thermal pressure. Those values leave substantial thermal margin; the physical two-camera soak remains the deployment evidence that matters.

For a 24/7 pilot, keep the supported 25W mode with adequate active cooling and validate a multi-hour soak with `tegrastats`. The built-in `cool` fan profile measured about `58.8-59.0 C` at `~3,960 RPM` under the live dual pipeline versus `62.5-63 C` at `~2,790 RPM` on `quiet`, with equivalent throughput, `9.35-9.51 W` input, and no OC3 increment. A short same-scene clock-floor A/B measured about `8.8 FPS` average at 612 MHz, `9.5 FPS` at 714 MHz, and `9.7 FPS` at 816 MHz; the 816 MHz step used about `9.69-9.93 W`, stayed near `59 C`, and did not increment OC3. This evidence supports bounded person-activity boosting, not a permanent higher floor. The old 918 MHz lease incremented the OC3 instantaneous-overcurrent counter even at only about 10W average, so it is rejected: extra cooling does not raise the instantaneous electrical limit. Do not modify INA limits, use MAXN Super continuously, or replace this with permanent blanket `jetson_clocks`. The service reserves host recovery capacity with `MemoryHigh=6G` and `MemoryMax=6.5G`.

July 15 four-clip full-pipeline A/B at 180 frames per clip:

| Clock policy | Arducam front | Arducam low light | Phone indoor | Phone backlit |
| --- | ---: | ---: | ---: | ---: |
| Dynamic | 18.83 FPS | 12.17 FPS | 27.48 FPS | 22.68 FPS |
| CPU only pinned | 18.50 FPS | 12.07 FPS | 27.31 FPS | 22.98 FPS |
| GPU only pinned | 23.22 FPS | 17.22 FPS | 37.24 FPS | 31.84 FPS |
| GPU + EMC, CPU dynamic | 24.44 FPS | 18.57 FPS | 39.88 FPS | 34.01 FPS |
| Full `jetson_clocks` | 24.64 FPS | 18.30 FPS | 39.77 FPS | 34.08 FPS |

GPU+EMC matches the blanket maximum-clock policy within run noise while retaining CPU power management. The low-light clip still spends about `21ms` per frame in SCRFD because unusable profile/cheek observations are intentionally rechecked; accelerate that detector path before weakening face-quality policy or skipping YOLO frames.

Cached FP32 TensorRT SCRFD reduced the 90-frame low-light face-detector median from `17.79ms` to `12.00ms` with the same `90/90` successes and `0.742` median confidence. In the full GPU+EMC four-clip run, it raised throughput again from `24.44/18.57/39.88/34.01 FPS` to `25.87/20.21/41.11/35.52 FPS`. Tracks, usable tracks, entry events, face-check counts, quality outcomes, embedding counts, and match counts were identical to the CUDA run.

July 15 real B0497 live-camera A/B used the effective Jetson config, `1920x1080` YUYV at `60 FPS`, active low-light denoise, and a dark empty scene:

| Power/clock policy | Observed FPS | Capacity FPS | Detect | Denoise | Peak input | Peak temp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25W dynamic | 21.95 | 22.56 | 29.51ms | 10.73ms | not sampled | not sampled |
| 25W + GPU/EMC lease | 30.05 | 31.40 | 18.38ms | 10.37ms | 9.76W | 52.7C |
| MAXN Super + GPU/EMC lease | 35.70 | 37.55 | 15.52ms | 8.12ms | 10.58W | 55.2C |

That historical lease pinned the GPU ceiling and improved the short B0497 run by about `37%`, but the physical dual test later proved it can increment OC3, so it must not be restored. The replacement balanced lease uses a 612 MHz floor and passed the mixed-camera production soak. MAXN Super remains unsuitable as the continuous deployment default.

## Optimization Boundaries

Good Jetson-driven fixes:

- Reduce copies between camera, OpenCV, NumPy, Torch, and ONNX Runtime.
- Make install and diagnostics honest on ARM64.
- Keep camera capture and AI processing decoupled.
- Keep TensorRT/ONNX export paths reproducible.
- Tune `detector_max_side` and presets with benchmark evidence.
- Keep PAD disabled by default unless explicitly benchmarking blocking liveness.

Avoid Jetson-overfit changes:

- Rewriting the whole runtime because Xavier NX is slow.
- Choosing final model size from Xavier-only FPS.
- Hardcoding sleeps to force two-camera batching.
- Making desktop UI or diagnostics worse to satisfy a weak board.
- Moving scaled-deployment architecture away from the future stronger GPU rig path.

## First Pilot Decision Gate

The Orin Nano Super pilot is ready for a real decision only after:

- `tools/jetson_smoke_test.py` passes import checks.
- `tools/check_runtime_acceleration.py` sees expected GPU acceleration, or missing acceleration is explicitly accepted.
- Both cameras pass `tools/camera_diagnostics.py` independently.
- Repeat the guided ELP shutter/gain sweep under materially different indoor lighting before changing normal shutter `250`, emergency ceiling `313`, or luma targets `100/95/95`.
- The guided `.\dev.ps1 jetson calibrate --with-pad` gain sweep is repeated at real inside/outside approach positions in materially different lighting; review its local contact sheets before changing a face-luma target. See `camera.md` for the operator protocol and interpretation limits.
- Single-camera full-pipeline benchmark is measured with `persist_video` off.
- Two-camera benchmark is measured with the intended camera pair.
- `tegrastats` shows acceptable thermals and no obvious memory pressure during the run.
