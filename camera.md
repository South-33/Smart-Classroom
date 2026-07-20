# Camera Deployment Contract

This file is the camera ledger for the SmartCampus doorway pilot. It records the two cameras we actually use, the runtime behavior we depend on, and the checks that must pass before deployment. Historical camera shopping and rejected candidates remain available in Git history.

## Pilot Geometry

- One terminal is mounted on the fixed 18 cm terminal-side glass panel of a 1.44 m clear sliding doorway, near handle height rather than above the door.
- The hall-facing B0497 and inside-facing ELP are back-to-back on that panel and each aims slightly inward toward its useful half of the opening. Their authored poses and tolerances live in `configs/doorway_scene.json`.
- The sliding pane is transparent and is not a visibility occluder; the fixed panel and current opening remain navigation collisions.
- People may approach from the left, right, or front; walk past; pause; partially enter and retreat; or queue. The half-open 0.72 m lane is normally one-person traffic; full-opening/two-abreast traffic is a rarer robustness case.
- The hall-facing camera produces provisional passage evidence. The inside-facing camera confirms arrival when both cameras are installed.
- Camera frames are captured at their negotiated native rates. The Jetson processes the newest available frame at roughly `5-15 FPS`; stale captured frames are discarded rather than queued.
- The two cameras are intentionally distinct. Do not force them to share resolution, aspect ratio, FOV, transport, or native FPS.
- `Camera A` and `Camera B` are desktop selection slots, not doorway semantics. Runtime roles follow the matched camera profile: Arducam is `outside_cam` and ELP is `inside_cam` even when the user swaps their slot order.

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
- Jetson: `jetson_arducam_b0497_1080p60_yuyv`, V4L2, `1920 x 1080 @ 60 FPS`, YUYV.
- Fallback order: 1080p60 first, 720p90 second, 4K15 last. 4K is not useful for this real-time pilot.
- Arducam defines Backlight Compensation `0` as normal sensitivity and `1` as the ultra-low-light control. Physical B0497 testing on the Jetson showed that changing this control in manual exposure mode does not visibly change the image; `Auto Mode (0)` plus Backlight Compensation `1` produces the brighter, noisy ultra-low-light image.
- Normal startup is `Manual Mode (1)`, `Exposure Time Absolute=100`, Backlight Compensation `0`, and 50 Hz anti-flicker. Exposure stays fixed so the camera does not trade away motion detail or delivered cadence. The face-priority controller adjusts UVC `Gain` instead. Automatic firmware low-light switching is disabled for the pilot; the controller never hands exposure back to `Auto Mode`.
- The product and datasheet describe STARVIS 2/HDR capability, but the documented standard UVC control list does not expose a separate HDR switch. Do not claim that SmartCampus enables sensor HDR unless a B0497-specific extension control is discovered and verified on the device.

Daylight exposure sweep evidence: at 1080p60 YUYV, p25 luma rose from `26` at exposure `5` to `101` at `20`, `139` at `30`, `180` at `45`, `214` at `65`, and `239` at `90`; the scene clipped at and above `125`. The fitted response was `1.1888` with `R^2=0.9846`. This confirms that the fixed `100` setting is already near the bright-scene ceiling; it does not authorize dynamic shutter control. Walking quality still needs to be judged from moving face crops, not luma alone.

Authoritative references:

- [Arducam B0497 product page](https://www.arducam.com/arducam-8-3mp-sony-starvis-2-imx678-ultra-low-light-manual-focus-usb-3-0-camera-module-with-enclosure.html)
- [B0497 datasheet](https://blog.arducam.com/downloads/datasheet/B0497_IMX678_USB3.0_Camera_Module_Datasheet.pdf)
- [Arducam USB3 UVC quick-start guide](https://docs.arducam.com/UVC-Camera/USB3-UVC-Camera-Kit/Quick-Start-Guide/)
- [Arducam ultra-low-light application note](https://docs.arducam.com/UVC-Camera/Appilcation-Note/Ultra%20Low%20Light%20Mode/)

## Inside Camera: ELP 16MP / IMX298

Role: inside-facing confirmation camera and current second-camera hardware.

Operational facts we rely on:

- Device name: `16MP USB Camera`; profile: `webcam_2k_4_3`.
- Current preferred mode: `2320 x 1744 @ 30 FPS`, MJPEG, about `80 deg` horizontal FOV.
- Fallbacks: `2048 x 1536`, `1600 x 1200`, `1280 x 960`, `1920 x 1080`, then `1280 x 720`.
- Current orientation is vertical flip on, horizontal flip off.
- Laptop/DirectShow uses manual exposure `-6` (about 15.6 ms), starts gain at `100`, keeps saturation at `128`, and uses backlight compensation `1`; its ELP-specific controller may use the full reported gain range `0-100`.
- Jetson/V4L2 currently fixes the ELP provisionally at `exposure_time_absolute=313`, starts gain at `100`, keeps saturation at `128`, uses backlight compensation `1`, and selects 50 Hz anti-flicker; `250` was rejected as visibly too dark. A decode-free native MJPEG packet sweep at 2320x1744 requested 30 FPS measured `29.958` fresh non-identical packets/s at `250`, `29.959` at `313`, `29.876` at `333`, `28.428` at `350`, `24.898` at `400`, `19.931` at `500`, and `9.984` at `1000`, with zero adjacent identical packet hashes. Above the one-frame boundary, median packet intervals tracked the control directly (`35.178`, `40.160`, `50.173`, and `100.156` ms respectively), proving this camera lowers fresh-frame cadence instead of duplicating frames. Packet cadence establishes `333` as the full-30-fresh-FPS ceiling, not as a walking-sharpness or Windows-appearance guarantee. Keep `313` until an on-site `313/350/400` slow-walking face-crop A/B selects the brightness/blur tradeoff; its independent controller adjusts only gain over `0..100`.
- A wider classroom sweep confirmed the trend: luma rose from `7` at exposure `1` to `69` at `320`, `113` at `550`, `156` at `800`, and `182` at `1000`, while delivered cadence fell to roughly `18`, `15`, and `10` FPS at `550`, `800`, and `1000`. The fitted response (`1.3304`, `R^2=0.9917`) is calibration evidence, not permission to exceed the cadence contract.
- The Jetson ELP has its own gain controller using the verified live driver bounds `0-100`. It may reduce gain to zero when clipping demands it, but it never shares state or limits with the Arducam controller.
- It is a confirmation view, not a clone of the Arducam view. Its 4:3 framing, lower native FPS, compressed transport, and indoor position stay represented independently in simulation and runtime configuration.
- Listing-derived IMX298/lens details are less trustworthy than the negotiated modes measured by `tools/camera_diagnostics.py`; prefer measured behavior when they disagree.

### Pending ELP walking validation

- Keep Manual Mode `1`, dynamic framerate off, gain `100`, saturation `128`, backlight compensation `1`, denoise off, and the same classroom lighting for every pass.
- Capture at least three comparable slow doorway walks at each fixed exposure `313`, `350`, and `400`; include approach, sideways motion, and the normal face-to-camera distance.
- Compare original face crops, visible eye/nose edge smear, AdaFace similarity stability, and accept/hold/unknown outcomes. Packet FPS and non-identical hashes prove freshness but are not blur scores.
- Select the highest exposure that does not materially worsen moving face detail or identity stability versus `313`, then update the Jetson runtime generator, this ledger, and the deployment-specific runtime config together.

## V4L2 Control Reference

- `auto_exposure`: `1` is manual mode. Arducam uses `0` for auto; the ELP reports `3` for aperture-priority/auto behavior.
- `exposure_dynamic_framerate`: ELP-only firmware permission to reduce cadence in low light; keep it off in manual operation.
- `backlight_compensation`: firmware compensation whose visible effect depends on auto mode; do not treat it as an independent HDR control.
- `white_balance_automatic` / `white_balance_temperature`: lock only after physical color validation under the installed lighting.
- `power_line_frequency`: `1` is 50 Hz and `2` is 60 Hz. The Thailand deployment uses `1`.

## Face-Priority Auto Brightness Policy

SmartCampus uses a 4-zone cascading **Goldilocks Joint Co-Optimization** controller per physical camera. Paired ELP and Arducam runs own separate controller instances, bounds, current gain/shutter, metering history, and asynchronous writers.

Priority is:

1. Fresh SCRFD face boxes.
2. YOLO person head regions when no face is available.
3. A central scene region when no subject is visible.

4-Zone Operating Behavior:

- **Zone 1: Direct Sunlight Anti-Clipping**: When Gain reaches minimum (`100` for Arducam, `0` for 16MP) and the scene is STILL over-exposed (`measured_luma > target_luma + deadband`), Gain remains at minimum while `exposure_time_absolute` dynamically scales **downward** (down to `5` for Arducam ~0.5ms; `20` for 16MP ~2.0ms) to pull blown-out highlights back into readable range.
- **Zone 2: Goldilocks Motion Priority Zone (Default)**: Shutter exposure is kept fixed at its calibrated motion-free Goldilocks target (`30` for Arducam B0497 ~3.0ms / 1/333s; `150` for 16MP ELP ~15.0ms / 1/67s) to eliminate motion blur on walking faces. Gain is metered dynamically between minimum and 60% of max exposure.
- **Zone 3: Low-Light Tandem Ramping**: When Gain passes 60% in low light, Gain and Shutter ramp up together in tandem to share the low-light burden without spiking image noise.
- **Zone 4: Pitch-Dark Standing Expansion**: When Gain reaches 100% (Max) and the scene remains dark, Shutter dynamically expands up to `667` (~66.7ms / 1/15s) for non-firmware low-light cameras, giving stationary standing subjects 4x photon capture to unlock doors in pitch darkness.
- **Arducam Firmware Low-Light Auto Transition (Dark Scenes)**: When Arducam Gain hits `16000` AND Shutter hits `100`, and `scene_luma <= 45`, the controller transitions to Arducam Firmware Low-Light Mode (`Auto Mode 0` + `Backlight 1`). When light recovers (`scene_luma >= 170`), it exits back to manual gain/shutter control.
- Meter the inset center of a fresh face box so hair, clothing, and bbox background do not own exposure. Use p45 for faces and p50 for person-head fallback rather than targeting the darkest pixels.
- With multiple subjects, use the weighted median. One shadowed outlier cannot force every other subject and the room to white.
- Protect detection with whole-scene clipping brakes. Subject metering may tolerate a clipped background to recover a face, but it must stop increasing before the subject itself is destroyed; empty-scene metering remains stricter.
- Apply the proportional correction promptly but cap one increase at 2x.
- The one-step law is `next = current * (target_luma / measured_luma) ^ exposure_response_power`.
- Ignore metering for `350 ms` post-write settle window after a control write to allow V4L2 camera ISP hardware to settle into its new state.
- Observe raw capture frames continuously and accept fresh AI regions when available. The controller does not wait for every camera frame to pass through YOLO.
- Limit metering and asynchronous UVC writes to `10 Hz`; inference is never blocked on a camera-control write.
- While the Camera tab is open, its controls poll hardware values at `2 Hz`; controller-driven brightness changes appear live without rebuilding the panel or interrupting an active edit.

The earlier exposure sweep remains useful evidence for why exposure is no longer the active brightness control: the B0497 accepted `5-10000`, but p25 luma plateaued near exposure `175`, and high integration risks motion/cadence. Gain is now the controlled variable. Keep exposure `100` fixed and rerun `tools/calibrate_camera_gain.py` after camera, firmware, or lighting changes before treating the one-step response as calibrated.

The controller is ordinary gain control, not HDR. Gain can recover a dark subject but cannot restore clipped highlights or detail the sensor never captured.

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
- Capture readers run independently and retain only the latest frame. AI cadence may be `5-15 FPS` even while the Arducam delivers 60 FPS and the ELP delivers 30 FPS.
- Exactly two live cameras share opportunistic YOLO batching and same-batch AdaFace embedding, then keep identity and doorway state separate per stream.
- The paired doorway classifiers are CPU-only and small (2.68 MB combined). Their measured Windows p95 is below 0.7 ms per completed track window; record the Jetson result with `tools/benchmark_doorway_motion.py` before treating that number as cross-platform evidence. Detector and face-ID work should still dominate.

Do not optimize by blindly skipping additional AI observations. Improve detector/runtime cost first, then validate any lower input size against person retention, face opportunity, duplicate tracks, and entry evidence on the real clips.

## Installation Checklist

1. Confirm the B0497 enumerates as USB 3 / SuperSpeed, not USB 2. Arducam documents that USB 2 limits it to `1280 x 720 @ 10 FPS`.
2. Confirm negotiated format, resolution, and driver FPS in the desktop diagnostics. The outside Arducam must show 1080p/YUYV/60; the inside ELP must show its selected 4:3 MJPEG mode, regardless of desktop slot order.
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
- The real 1080p60 B0497 path measured `21.95 FPS` in 25W dynamic mode and `30.05 FPS` with the reversible 25W GPU+EMC lease; the leased run peaked at `9.76W` and `52.7C`. MAXN Super reached `35.70 FPS` in a short test but remains a soak-test candidate, not the 24/7 default.
- `Process Cap FPS` includes detector-input copies, low-light denoise, inference, identity/render work, exposure observation, and stage-frame publication. Compare it with observed FPS from `tools/benchmark_live_camera.py`; a large gap indicates scheduler/capture overhead rather than missing stage timing.
- A single physical camera and synthetic dual-stream tests have validated the scheduler architecture. A final two-physical-camera Jetson run is still required.
- Physical Jetson testing confirmed Backlight Compensation `1` brightens the dark image in `Auto Mode (0)` but has no visible effect in `Manual Mode (1)`. Firmware low-light is therefore a separate future policy, not another gain step, and remains disabled.
- Automatic firmware low-light is disabled after a live max-exposure test flashed bright and then darkened when firmware auto took ownership. Manual Camera-tab controls remain available for experiments, but the production controller owns only `Gain` and leaves exposure fixed at `100`.
