# Camera Deployment Contract

This file is the camera ledger for the SmartCampus doorway pilot. It records the two cameras we actually use, the runtime behavior we depend on, and the checks that must pass before deployment. Historical camera shopping and rejected candidates remain available in Git history.

## Pilot Geometry

- One terminal is mounted on the fixed 18 cm terminal-side glass panel of a 1.44 m clear sliding doorway, near handle height rather than above the door.
- The hall-facing B0497 and inside-facing ELP are back-to-back on that panel and each aims slightly inward toward its useful half of the opening. Their authored poses and tolerances live in `configs/doorway_scene.json`.
- The sliding pane is transparent and is not a visibility occluder; the fixed panel and current opening remain navigation collisions.
- People may approach from the left, right, or front; walk past; pause; partially enter and retreat; or queue. The half-open 0.72 m lane is normally one-person traffic; full-opening/two-abreast traffic is a rarer robustness case.
- The hall-facing camera produces provisional passage evidence. The inside-facing camera confirms arrival when both cameras are installed.
- Camera frames are captured at their negotiated requested rates. The detached Jetson engine processes only the newest available frame and discards stale capture rather than queueing it; the current 1080p/30 mixed-camera deployment sustains roughly `49-58` combined processed FPS.
- The two cameras are intentionally distinct. Do not force them to share resolution, aspect ratio, FOV, transport, or native FPS.
- The desktop automatically places the ELP in `Camera A` and a discovered Arducam B0497 in `Camera B`, including after Linux device indexes change. Runtime roles still follow the matched camera profile rather than the UI slot, so doorway semantics remain correct if an operator deliberately changes a selection.

## Outside Camera: Arducam B0497 / IMX678

Role: primary hall-facing terminal camera and current image-quality reference.

Official hardware facts:

- Sensor: Sony IMX678 STARVIS 2, color, `1/1.8 inch`, rolling shutter.
- Active image: `3856 x 2180`; pixel size: `2.0 um`.
- Output: uncompressed `YUY2` over USB 3.2 Gen 1.
- Supported USB 3 modes: `3840 x 2160 @ 15 FPS`, `1920 x 1080 @ 60 FPS`, and `1280 x 720 @ 90 FPS`.
- Lens: M12 manual focus, F1.65, 4.9 mm EFL, `100 deg diagonal / 88 deg horizontal / 72 deg vertical` FOV.
- Integral IR-cut filter: visible light only.
- Default focus range is listed as `3 m-infinity`; the installed lens must be manually focused for the actual near-doorway range.
- UVC controls: brightness, contrast, saturation, automatic/manual white balance, gain, backlight compensation, and automatic/manual exposure.
- Electrical/environmental: `5 V +/-5%`, approximately `0.87-1.48 W`, specified operating temperature `0-70 C`.

SmartCampus profile:

- Windows: `arducam_b0497_1080p60`, DirectShow callback capture, `1920 x 1080 @ 60 FPS`, YUY2.
- Jetson: `jetson_arducam_b0497_1080p60_yuyv`, V4L2, `1920 x 1080 @ 30 FPS`, YUYV.
- Fallback order: 1080p60 first, 720p90 second, 4K15 last. 4K is not useful for this real-time pilot.
- Arducam defines Backlight Compensation `0` as normal sensitivity and `1` as the ultra-low-light control. Physical B0497 testing on the Jetson showed that changing this control in manual exposure mode does not visibly change the image; `Auto Mode (0)` plus Backlight Compensation `1` produces the brighter, noisy ultra-low-light image.
- Normal startup is `Manual Mode (1)`, `Exposure Time Absolute=15`, driver-minimum Gain `100`, Backlight Compensation `0`, and 50 Hz anti-flicker. The controller treats `10..15` as the normal useful region and meters gradually within `5..15`; it adds gain only when `15` remains dark. Shutter can extend as far as the emergency ceiling `30` only after gain is exhausted. A newly detected face never jumps directly from a short bright-scene shutter to the ceiling, preventing the visible exposure flash. Firmware low-light switching remains disabled.
- The product and datasheet describe STARVIS 2/HDR capability, but the documented standard UVC control list does not expose a separate HDR switch. Do not claim that SmartCampus enables sensor HDR unless a B0497-specific extension control is discovered and verified on the device.

Daylight exposure sweep evidence: at 1080p60 YUYV, p25 luma rose from `26` at exposure `5` to `101` at `20`, `139` at `30`, `180` at `45`, `214` at `65`, and `239` at `90`; the scene clipped at and above `125`. Direct installed-scene testing then established `35` as the useful daylight maximum. Keep gain at its driver minimum through this shutter range; extra gain adds noise and consumes highlight headroom without collecting more light.

Authoritative references:

- [Arducam B0497 product page](https://www.arducam.com/arducam-8-3mp-sony-starvis-2-imx678-ultra-low-light-manual-focus-usb-3-0-camera-module-with-enclosure.html)
- [B0497 datasheet](https://blog.arducam.com/downloads/datasheet/B0497_IMX678_USB3.0_Camera_Module_Datasheet.pdf)
- [Arducam USB3 UVC quick-start guide](https://docs.arducam.com/UVC-Camera/USB3-UVC-Camera-Kit/Quick-Start-Guide/)
- [Arducam ultra-low-light application note](https://docs.arducam.com/UVC-Camera/Appilcation-Note/Ultra%20Low%20Light%20Mode/)

## Inside Camera: ELP 16MP / IMX298

Role: inside-facing confirmation camera and current second-camera hardware.

Operational facts we rely on:

- Device name: `16MP USB Camera`; profile: `webcam_2k_4_3`.
- Sensor/cable mode: `2320 x 1744 @ 30 FPS` MJPEG, about `80 deg` horizontal FOV. The Jetson production profile now requests `1920 x 1080 @ 30 FPS`: the lower decoded pixel count removes the ELP CPU bottleneck while retaining 1080p face crops, and the original full-resolution mode remains the first fallback for calibration or field-of-view comparison.
- Fallbacks: `2048 x 1536`, `1600 x 1200`, `1280 x 960`, `1920 x 1080`, then `1280 x 720`.
- Current orientation is vertical flip on, horizontal flip off.
- Laptop/DirectShow uses manual exposure `-6` (about 15.6 ms), starts gain at `100`, keeps saturation at `100`, and uses backlight compensation `0`; its ELP-specific controller may use the full reported gain range `0-100`.
- Jetson/V4L2 starts dark-biased at shutter/gain `20/0`, keeps saturation at `100`, uses backlight compensation `0`, and selects 50 Hz anti-flicker. Its reviewed luma targets are face/person/scene `105/95/95`. These image measurements are the convergence objective; the startup pair is not a brightness clamp. Weighted facial highlight clipping can darken immediately, while the whole-scene brake is reserved for severe `35%+` clipping so ordinary white walls cannot reverse a needed face correction. ELP shutter writes use a measured `0.8 s` settle window, require `2.5 s` of sustained evidence before reversing direction, and never jump directly back to `250` when a subject appears. In sustained low light, shutter normally rises toward the motion-safe `250`, gain may reach `100`, and only then may shutter extend to the physical emergency ceiling `313`. A decode-free native MJPEG packet sweep measured `29.958` fresh packets/s at `250` and `29.959` at `313`. The moving-face calibration selected `250/12` for that session at `100%` face/usable/AdaFace acceptance, luma `106.0`, blur p25 `118.1`, quality `0.971`, and white-clip p90 `0.1%`; installed-display review adopted a dark startup so clipped detail is never the initial condition while retaining the measured face-luma objective.
- A wider classroom sweep confirmed the trend: luma rose from `7` at exposure `1` to `69` at `320`, `113` at `550`, `156` at `800`, and `182` at `1000`, while delivered cadence fell to roughly `18`, `15`, and `10` FPS at `550`, `800`, and `1000`. The fitted response (`1.3304`, `R^2=0.9917`) is calibration evidence, not permission to exceed the cadence contract.
- The Jetson ELP has its own gain controller using the verified live driver bounds `0-100`. It may reduce gain to zero when clipping demands it, but it never shares state or limits with the Arducam controller.
- It is a confirmation view, not a clone of the Arducam view. Its 4:3 framing, lower native FPS, compressed transport, and indoor position stay represented independently in simulation and runtime configuration.
- Listing-derived IMX298/lens details are less trustworthy than the negotiated modes measured by `tools/camera_diagnostics.py`; prefer measured behavior when they disagree.

### ELP motion validation evidence

- Keep Manual Mode `1`, dynamic framerate off, saturation `100`, backlight compensation `0`, denoise off, and the same classroom lighting for every pass. Use fixed gain for each comparison rather than the live controller.
- The July 21 run compared brightness-matched shutter/gain candidates at `313`, `250`, `200`, and `160` while the subject turned and moved at normal face distance.
- `250/12` kept `100%` acceptance and `0.1%` white clipping while improving blur p25 from `50.9` at `313/12` to `118.1`; direct live viewing rejected the brighter `250/25` operating point.
- Normal luma targets are `100` face, `95` person, and `95` scene. Repeat under materially different indoor lighting before changing them; `313` is low-light headroom, not the normal motion target.

## V4L2 Control Reference

- `auto_exposure`: `1` is manual mode. Arducam uses `0` for auto; the ELP reports `3` for aperture-priority/auto behavior.
- `exposure_dynamic_framerate`: ELP-only firmware permission to reduce cadence in low light; keep it off in manual operation.
- `backlight_compensation`: firmware compensation whose visible effect depends on auto mode; do not treat it as an independent HDR control.
- `white_balance_automatic` / `white_balance_temperature`: lock only after physical color validation under the installed lighting.
- `power_line_frequency`: `1` is 50 Hz and `2` is 60 Hz. The Thailand deployment uses `1`.

## Face-Priority Auto Brightness Policy

SmartCampus uses one deterministic subject-priority controller per physical camera. Paired ELP and Arducam runs own separate bounds, applied/requested control state, metering history, and asynchronous writers.

Priority is:

1. Fresh SCRFD face boxes, then the last detected face geometry projected through its live YOLO track after identity work stops.
2. YOLO person head regions for people that have not produced a usable face box, at reduced weight.
3. A central scene region when no subject is visible.

Scene metering is detection-only: each Jetson profile caps its primary control while no person exists (ELP gain `12`, B0497 driver-minimum gain `100`). The cap disappears as soon as YOLO provides a person head or SCRFD provides a face, preventing a dark wall from pre-brightening the first arriving subject.

Operating behavior:

- B0497 uses shutter first within `5..15` at minimum gain and increases shutter gradually while re-metering; a face still dark at `15` may raise gain, and only maximum gain unlocks shutter up to `30`. ELP uses gain first at normal shutter `250`, shortens shutter for clipping at minimum gain, and may lengthen toward `313` only after gain reaches `100` in sustained low light.
- Meter Gaussian-weighted face midtones, p90 highlights, and clipping so central forehead/cheek clipping cannot be hidden by hair or crop edges. A newly visible dark face jumps to the calculated correction; highlight clipping darkens immediately.
- Identity acceptance must not end face-priority exposure. The controller reuses the detected face's position and scale relative to the current person box, avoiding further SCRFD/AdaFace work while the same YOLO track remains visible.
- With multiple subjects, use the configured weighted lower quantile. Current face regions keep full weight; person-head fallbacks remain represented at reduced weight. Exposure is global and never alternates between people.
- Subject metering may tolerate a clipped background outdoors, but weighted clipping or high p90 inside any meaningful face prevents further brightening and can override the midtone target.
- Smooth ordinary brightening, darken faster, hold inside the deadband, suppress changes smaller than the meaningful hardware step, and briefly reject non-severe direction reversals.
- The one-step law is `next = current * (target_luma / measured_luma) ^ exposure_response_power`.
- Record capture time immediately after each read. While a UVC write is queued/running, do not meter; after completion, reject AI-delayed frames captured before the write and honor the profile settle window.
- Meter exactly once per processed frame after face/person results are available. Capture remains independent and latest-frame only, so exposure work never throttles the camera reader.
- Limit metering and asynchronous UVC writes to `10 Hz`; inference and the UI never block on a camera-control write.
- While the Camera tab is open, its controls poll hardware values at `2 Hz`; controller-driven brightness changes appear live without rebuilding the panel or interrupting an active edit.

The B0497's preferred `5..15` shutter range and emergency `30` ceiling preserve walking detail while using real collected light before adding gain. The ELP reverses that priority around its motion-tested `250` shutter because longer integration visibly smears moving faces. Rerun the guided physical calibration after camera, firmware, mounting, or lighting changes.

The controller is ordinary exposure/gain control, not HDR. Gain can recover a dark subject but cannot restore clipped highlights or detail the sensor never captured.

### Guided Physical Face-Lighting Calibration

On the Jetson itself, double-click **SmartCampus Face Calibration** on the desktop. It opens an interactive terminal, runs both cameras with PAD diagnostics and a ten-second positioning countdown, and remains open at the end so the report paths are readable. The launcher is installed with:

```bash
bash tools/install_jetson_calibration_launcher.sh
```

The equivalent Windows command is:

```powershell
.\dev.ps1 jetson calibrate --with-pad
```

The command discovers the primary ELP and B0497 nodes, resolves their name-matched profiles, stops the desktop service, warms production YOLO before SCRFD/AdaFace, and prompts before each camera. Select the expected enrolled label when prompted. For each camera:

1. Stand at the normal approach/recognition distance, not close to the lens solely to make detection easy. Keep other people out of both views so the largest YOLO person is unambiguous.
2. Face forward, then slowly turn about 20 degrees left and right while moving slightly. Do not hold a perfectly static pose; motion sharpness is part of the decision.
3. Remain in that camera's view until every shutter/gain step completes, then move to the next camera when prompted.
4. Repeat the run in materially different daytime/nighttime conditions before changing a permanent target.

The harness runs the production YOLO -> SCRFD -> face-quality -> AdaFace path. Its Jetson defaults test brightness-matched ELP shutter/gain pairs (`313/250/200/160`) for motion sharpness and sweep B0497 shutter at minimum gain when daylight clipping leaves a gain sweep meaningless. `--with-pad` records advisory PAD scores, but PAD is excluded from exposure selection because one live subject cannot calibrate spoof security. Camera controls are restored on interruption or failure, heavy models are released before the desktop restarts, full frames are never saved, and local face crops/contact sheets remain under ignored `output/face_exposure_calibration/`.

Each camera receives `results.json`, `report.md`, and `contact_sheet.jpg`. The recommendation separates a reference shutter/gain pair for the tested lighting from the candidate face-target luma. Only the luma is an algorithm objective; the pair is evidence about that session, not a guardrail. The tool does not rewrite `.codex/jetson_runtime_config.json`; inspect the contact sheet and require repeated-session evidence before applying a target change. Use `--camera 2` or `--camera 0` to repeat only one camera, `--label NAME` to avoid the identity prompt, and `--list-cameras` for a read-only profile/control check.

The shutter/gain sweep is lighting-specific. Repeat it after material camera, mounting, or indoor-lighting changes before changing the production ceiling or face-luma target again.

## Low-Light Denoise

The B0497 low-light ISP output can contain moving chroma/luma speckle that destabilizes YOLO boxes.

- Temporal IIR denoise is profile-scoped and detector-only.
- The Camera tab's `Low-Light Detector Denoise` control switches this path live and saves the choice to the selected camera profile; turning it back on resets temporal state before the next detector frame.
- Face detection, PAD, AdaFace, doorway geometry, snapshots, and rendering use the original frame.
- Denoise currently defaults off. When enabled, the B0497 profile uses IIR alpha `0.15`, trigger hysteresis `3.5/2.5`, cheap probe size `160 x 90`, and detector max side `800`.
- Display-only bbox smoothing uses beta `0.45`; it must not alter classifier geometry.
- Re-run `tools/benchmark_camera_denoise_runtime.py` before changing this path.

## Runtime and Throughput Contract

- Jetson detector artifact: target-built `yolo26n.engine`; general laptop default remains YOLO26s.
- Jetson SCRFD input: `320 x 320`, cached FP32 ONNX Runtime TensorRT with CUDA/CPU fallback.
- Detector cap: `detector_max_side=800` until a real-clip sweep proves a smaller cap preserves all required people/face opportunities.
- Jetson capture processes run independently and retain only the latest complete frame in reader-pinned three-slot shared memory. Production requests both cameras at 1080p30; the AI process keeps only one pending copy per stream. ELP MJPEG uses bounded four-thread `jpegdec`/`videoconvert`; hardware `nvv4l2decoder` is rejected because the full resident TensorRT stack reproduced CUDA/NvMap allocation failure.
- Exactly two live cameras share opportunistic YOLO batching and same-batch AdaFace embedding, then keep identity and doorway state separate per stream.
- The paired doorway classifiers are CPU-only and small (2.68 MB combined). Their measured Windows p95 is below 0.7 ms per completed track window; record the Jetson result with `tools/benchmark_doorway_motion.py` before treating that number as cross-platform evidence. Detector and face-ID work should still dominate.

Do not optimize by blindly skipping additional AI observations. Improve detector/runtime cost first, then validate any lower input size against person retention, face opportunity, duplicate tracks, and entry evidence on the real clips.

## Installation Checklist

1. Confirm the B0497 enumerates as USB 3 / SuperSpeed, not USB 2. Arducam documents that USB 2 limits it to `1280 x 720 @ 10 FPS`.
2. Confirm negotiated format, resolution, and driver FPS in the desktop diagnostics. Production requests the outside Arducam at 1080p/YUYV/30 and the inside ELP at 1080p/MJPEG/30; Arducam 60 FPS and ELP full-resolution 4:3 remain useful for isolated capture and field-of-view checks.
3. Confirm startup and sustained operation report `Manual Mode (1)`, `Exposure Time Absolute=100`, and Backlight Compensation `0`. Neither a dark subject nor a dark scene may automatically switch the camera to firmware auto/low-light.
4. Focus the B0497 manually using real faces at the nearest crossing point, the natural terminal glance point, and the farthest useful approach. The factory `3 m-infinity` focus is not sufficient evidence.
5. Set orientation and camera controls in the desktop `CAMERA` tab; saved profile values must survive restart.
6. Test empty hall, bright backlight, close dark face, left/right approaches, walk-by, pause, partial entry/retreat, and one-person full entry.
7. Verify gain telemetry changes source `scene -> person -> face` and returns to scene after the subject hold period.
8. Verify requested gain converges promptly and never blocks capture or inference.
9. Run `tools/check_runtime_acceleration.py` before trusting Jetson throughput.
10. Generate the Jetson runtime config, then run `python tools/warm_face_detector_cache.py --config .codex/jetson_runtime_config.json`; rebuild the local SCRFD cache after model/runtime/TensorRT/hardware changes.
11. Install the reversible GPU+EMC desktop lease with `sudo bash tools/install_jetson_performance_profile.sh`; confirm status is inactive after closing the desktop.
12. With SmartCampus closed and the scene/lighting fixed, run `python tools/calibrate_camera_gain.py --write-config .codex/jetson_runtime_config.json`; the tool queries live gain bounds, reads every requested value back, fits the responsive unsaturated prefix, and rejects fewer than three usable samples or `r_squared < 0.95` before changing config. Restart the app afterward.
13. Run the real Arducam clips through `tools/benchmark_full_pipeline.py`, `tools/tune_detector_max_side.py`, and the doorway evaluation harness before changing pilot defaults.
14. For 24/7 operation, keep `nvfancontrol` active, log temperature/throttling, and use the selected `nvpmodel` power envelope. Keep CPU DVFS/idle active; do not replace the measured GPU+EMC lease with permanent blanket `jetson_clocks`.

## Known Evidence and Open Validation

- B0497 callback capture has measured about `60 delivered FPS` at 1080p60 on Windows.
- B0497 low-light detector-only denoise removed misses and materially reduced bbox jitter on the local raw-noise sample without smearing face-ID inputs.
- The gain controller costs far below one CPU core at 10 Hz; it is not a meaningful throughput bottleneck.
- A corrected July 15 B0497 fixed-scene sweep at 1080p60 read back the full driver range `5-10000`. Its responsive p25 prefix through exposure `175` produced response power `0.979622` with `R^2=0.991363`; values above that plateau remain available and are not silently clamped by SmartCampus.
- A July 15 Jetson full-pipeline cap sweep found `640` only about 5-6% faster than `800` on `arducam front.mkv` and `ardu cam low light.mkv`. All caps kept one person track, but the harness produced no usable face samples, so it did not prove face opportunity or bbox stability. Keep `800` because the earlier raw-noise jitter sweep favored it.
- A July 15 Jetson clock A/B found GPU+EMC with CPU dynamic matched full `jetson_clocks` within noise and raised four full-pipeline clips from `18.83/12.17/27.48/22.68 FPS` to `24.44/18.57/39.88/34.01 FPS`; the full-clock load peaked near `10.1W` and `56.8C`.
- Cached FP32 TensorRT SCRFD raised those same GPU+EMC clips again to `25.87/20.21/41.11/35.52 FPS` with identical tracks, events, quality outcomes, embeddings, and matches versus CUDA SCRFD.
- The real 1080p60 B0497 path measured `21.95 FPS` in 25W dynamic mode and `30.05 FPS` with the historical max-GPU lease; that lease later incremented OC3 under the mixed-camera workload and is rejected. The production balanced lease holds GPU at 612 MHz plus max EMC and restores normal DVFS automatically after a new OC3 event. MAXN Super is not a 24/7 mode.
- `Process Cap FPS` includes detector-input copies, low-light denoise, inference, identity/render work, exposure observation, and stage-frame publication. Compare it with observed FPS from `tools/benchmark_live_camera.py`; a large gap indicates scheduler/capture overhead rather than missing stage timing.
- The July 21 pre-optimization physical baseline was `4.9-5.5 FPS` per stream. The first full-resolution fix sustained `8.0-10.0 FPS` per stream without ELP freeze. The later detached-engine and 1080p30 ELP profile measured `57.80` combined processed FPS in the same-workload physical benchmark and a `54.48` median combined FPS over a 120-second installed-stack sample, with no restart, preview stall, OOM, or OC3 increment. This is full pipeline throughput, not YOLO-only or synthetic throughput.
- Physical Jetson testing confirmed Backlight Compensation `1` brightens the dark image in `Auto Mode (0)` but has no visible effect in `Manual Mode (1)`. Firmware low-light is therefore a separate future policy, not another gain step, and remains disabled.
- Automatic firmware low-light is disabled after a live max-exposure test flashed bright and then darkened when firmware auto took ownership. Manual Camera-tab controls remain available for experiments; production is gain-first and may shorten shutter only at minimum gain to rescue clipping.
