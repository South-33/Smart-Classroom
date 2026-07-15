# Camera Deployment Contract

This file is the camera ledger for the SmartCampus doorway pilot. It records the two cameras we actually use, the runtime behavior we depend on, and the checks that must pass before deployment. Historical camera shopping and rejected candidates remain available in Git history.

## Pilot Geometry

- One terminal is mounted at the edge of a narrow glass sliding doorway, near handle height rather than above the door.
- The camera is very close to the crossing path and aims slightly inward toward the usable doorway opening.
- People may approach from the left, right, or front; walk past; pause; partially enter and retreat; or enter one at a time.
- The hall-facing camera produces provisional passage evidence. The inside-facing camera confirms arrival when both cameras are installed.
- Camera frames are captured at their negotiated native rates. The Jetson processes the newest available frame at roughly `5-15 FPS`; stale captured frames are discarded rather than queued.
- The two cameras are intentionally distinct. Do not force them to share resolution, aspect ratio, FOV, transport, or native FPS.

## Camera A: Arducam B0497 / IMX678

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
- Normal startup is therefore `Manual Mode (1)` plus Backlight Compensation `0`. The face-priority controller reads the driver's `Exposure Time Absolute` bounds at runtime and may use that entire range. Automatic firmware low-light switching is disabled for the pilot; the controller never hands exposure back to `Auto Mode`.
- The product and datasheet describe STARVIS 2/HDR capability, but the documented standard UVC control list does not expose a separate HDR switch. Do not claim that SmartCampus enables sensor HDR unless a B0497-specific extension control is discovered and verified on the device.

Authoritative references:

- [Arducam B0497 product page](https://www.arducam.com/arducam-8-3mp-sony-starvis-2-imx678-ultra-low-light-manual-focus-usb-3-0-camera-module-with-enclosure.html)
- [B0497 datasheet](https://blog.arducam.com/downloads/datasheet/B0497_IMX678_USB3.0_Camera_Module_Datasheet.pdf)
- [Arducam USB3 UVC quick-start guide](https://docs.arducam.com/UVC-Camera/USB3-UVC-Camera-Kit/Quick-Start-Guide/)
- [Arducam ultra-low-light application note](https://docs.arducam.com/UVC-Camera/Appilcation-Note/Ultra%20Low%20Light%20Mode/)

## Camera B: ELP 16MP / IMX298

Role: inside-facing confirmation camera and current second-camera hardware.

Operational facts we rely on:

- Device name: `16MP USB Camera`; profile: `webcam_2k_4_3`.
- Current preferred mode: `2320 x 1744 @ 30 FPS`, MJPEG, about `80 deg` horizontal FOV.
- Fallbacks: `2048 x 1536`, `1600 x 1200`, `1280 x 960`, `1920 x 1080`, then `1280 x 720`.
- Current orientation is vertical flip on, horizontal flip off.
- It is a confirmation view, not a clone of the Arducam view. Its 4:3 framing, lower native FPS, compressed transport, and indoor position stay represented independently in simulation and runtime configuration.
- Listing-derived IMX298/lens details are less trustworthy than the negotiated modes measured by `tools/camera_diagnostics.py`; prefer measured behavior when they disagree.

## Exposure Policy

The B0497 whole-frame automatic exposure made a close face too dark against the bright doorway. SmartCampus therefore uses manual UVC exposure with a lightweight controller.

Priority is:

1. Fresh SCRFD face boxes.
2. YOLO person head regions when no face is available.
3. A central scene region when no subject is visible.

Behavior:

- Start at `exposure_time_absolute=150`, the best measured balance of face brightness and walking detail.
- Meter the inset center of a fresh face box so hair, clothing, and bbox background do not own exposure. Use p45 for faces and p50 for person-head fallback rather than targeting the darkest pixels.
- With multiple subjects, use the weighted median. One shadowed outlier cannot force every other subject and the room to white.
- Protect detection with whole-scene clipping brakes: above 18% clipped pixels, limit upward subject correction to 1.15x; at 40% clipping, do not increase exposure at all.
- Apply the proportional correction promptly but cap one subject-driven increase at 2x. Bounds still come from live V4L2 metadata (`5-10000` on the B0497), not a software-authored ceiling.
- The one-step law is `next = current * (target_luma / measured_luma) ^ exposure_response_power`. A power of `1` assumes linear output; `tools/calibrate_camera_exposure.py` fits the B0497's actual inverse response gamma from a fixed-scene exposure sweep and can save it into the matched runtime profile.
- Ignore metering for `60 ms` after a manual UVC write. At 60 FPS this lets several newly exposed capture frames replace any stale frame before another decision.
- Do not automatically enter `Auto Mode (0) + Backlight Compensation 1`. Physical testing showed that the firmware may immediately lower exposure after a bright manual-max frame, producing a visible flash and darker subject. Re-enable this transition only after a separate low-light policy is calibrated and accepted.
- Observe raw capture frames continuously and accept fresh AI regions when available. The controller does not wait for every camera frame to pass through YOLO.
- Limit metering and asynchronous UVC writes to `10 Hz`; inference is never blocked on a camera-control write.
- While the Camera tab is open, its existing control widgets poll hardware values at `2 Hz`; controller-driven exposure changes appear live without rebuilding the panel or interrupting an active edit.

The driver range and measured response are separate facts. The B0497 advertises and accepts `5-10000`; runtime honors those bounds. In the current fixed 1080p60 scene, all requested values read back exactly but p25 luma rose through about `175` and then remained flat through `10000`. The calibration fitter therefore uses the responsive prefix without redefining the driver's maximum. Keep `150` as the baseline. Gain remains fixed until a real B0497 sweep proves that automatic gain improves recognition without unacceptable noise.

The controller is ordinary exposure control, not multi-frame HDR. It cannot recover detail that the rolling-shutter frame never captured.

## Low-Light Denoise

The B0497 low-light ISP output can contain moving chroma/luma speckle that destabilizes YOLO boxes.

- Temporal IIR denoise is profile-scoped and detector-only.
- The Camera tab's `Low-Light Detector Denoise` control switches this path live and saves the choice to the selected camera profile; turning it back on resets temporal state before the next detector frame.
- Face detection, PAD, AdaFace, doorway geometry, snapshots, and rendering use the original frame.
- Current B0497 values: IIR alpha `0.15`, trigger hysteresis `3.5/2.5`, cheap probe size `160 x 90`, active-state metric interval `6`, detector max side `800`.
- Display-only bbox smoothing uses beta `0.45`; it must not alter classifier geometry.
- Re-run `tools/benchmark_camera_denoise_runtime.py` before changing this path.

## Runtime and Throughput Contract

- Jetson detector artifact: target-built `yolo26n.engine`; general laptop default remains YOLO26s.
- Jetson SCRFD input: `320 x 320`, cached FP32 ONNX Runtime TensorRT with CUDA/CPU fallback.
- Detector cap: `detector_max_side=800` until a real-clip sweep proves a smaller cap preserves all required people/face opportunities.
- Capture readers run independently and retain only the latest frame. AI cadence may be `5-15 FPS` even while Camera A delivers 60 FPS and Camera B delivers 30 FPS.
- Exactly two live cameras share opportunistic YOLO batching and same-batch AdaFace embedding, then keep identity and doorway state separate per stream.
- The doorway classifier itself is CPU-cheap; detector and face-ID work dominate Jetson latency.

Do not optimize by blindly skipping additional AI observations. Improve detector/runtime cost first, then validate any lower input size against person retention, face opportunity, duplicate tracks, and entry evidence on the real clips.

## Installation Checklist

1. Confirm the B0497 enumerates as USB 3 / SuperSpeed, not USB 2. Arducam documents that USB 2 limits it to `1280 x 720 @ 10 FPS`.
2. Confirm negotiated format, resolution, and driver FPS in the desktop diagnostics. Camera A must show 1080p/YUYV/60; Camera B must show its own selected 4:3 MJPEG mode.
3. Confirm startup and sustained operation report `Manual Mode (1)` and Backlight Compensation `0`, and telemetry reports live exposure bounds `5-10000`. Neither a dark subject nor a dark scene may automatically switch the camera to firmware auto/low-light.
4. Focus the B0497 manually using real faces at the nearest crossing point, the natural terminal glance point, and the farthest useful approach. The factory `3 m-infinity` focus is not sufficient evidence.
5. Set orientation and camera controls in the desktop `CAMERA` tab; saved profile values must survive restart.
6. Test empty hall, bright backlight, close dark face, left/right approaches, walk-by, pause, partial entry/retreat, and one-person full entry.
7. Verify exposure telemetry changes source `scene -> person -> face` and returns to scene after the subject hold period.
8. Verify requested exposure reaches the needed value in one update and never blocks capture or inference.
9. Run `tools/check_runtime_acceleration.py` before trusting Jetson throughput.
10. Generate the Jetson runtime config, then run `python tools/warm_face_detector_cache.py --config .codex/jetson_runtime_config.json`; rebuild the local SCRFD cache after model/runtime/TensorRT/hardware changes.
11. Install the reversible GPU+EMC desktop lease with `sudo bash tools/install_jetson_performance_profile.sh`; confirm status is inactive after closing the desktop.
12. With SmartCampus closed and the scene/lighting fixed, run `python tools/calibrate_camera_exposure.py --write-config .codex/jetson_runtime_config.json`; the tool queries and records live driver bounds, reads every requested value back, fits only the responsive unsaturated prefix, and rejects fewer than three usable samples or `r_squared < 0.95` before changing config. Restart the app afterward.
13. Run the real Arducam clips through `tools/benchmark_full_pipeline.py`, `tools/tune_detector_max_side.py`, and the doorway evaluation harness before changing pilot defaults.
14. For 24/7 operation, keep `nvfancontrol` active, log temperature/throttling, and use the selected `nvpmodel` power envelope. Keep CPU DVFS/idle active; do not replace the measured GPU+EMC lease with permanent blanket `jetson_clocks`.

## Known Evidence and Open Validation

- B0497 callback capture has measured about `60 delivered FPS` at 1080p60 on Windows.
- B0497 low-light detector-only denoise removed misses and materially reduced bbox jitter on the local raw-noise sample without smearing face-ID inputs.
- The exposure controller costs far below one CPU core at 10 Hz; it is not a meaningful throughput bottleneck.
- A corrected July 15 B0497 fixed-scene sweep at 1080p60 read back the full driver range `5-10000`. Its responsive p25 prefix through exposure `175` produced response power `0.979622` with `R^2=0.991363`; values above that plateau remain available and are not silently clamped by SmartCampus.
- A July 15 Jetson full-pipeline cap sweep found `640` only about 5-6% faster than `800` on `arducam front.mkv` and `ardu cam low light.mkv`. All caps kept one person track, but the harness produced no usable face samples, so it did not prove face opportunity or bbox stability. Keep `800` because the earlier raw-noise jitter sweep favored it.
- A July 15 Jetson clock A/B found GPU+EMC with CPU dynamic matched full `jetson_clocks` within noise and raised four full-pipeline clips from `18.83/12.17/27.48/22.68 FPS` to `24.44/18.57/39.88/34.01 FPS`; the full-clock load peaked near `10.1W` and `56.8C`.
- Cached FP32 TensorRT SCRFD raised those same GPU+EMC clips again to `25.87/20.21/41.11/35.52 FPS` with identical tracks, events, quality outcomes, embeddings, and matches versus CUDA SCRFD.
- The real 1080p60 B0497 path measured `21.95 FPS` in 25W dynamic mode and `30.05 FPS` with the reversible 25W GPU+EMC lease; the leased run peaked at `9.76W` and `52.7C`. MAXN Super reached `35.70 FPS` in a short test but remains a soak-test candidate, not the 24/7 default.
- `Process Cap FPS` includes detector-input copies, low-light denoise, inference, identity/render work, exposure observation, and stage-frame publication. Compare it with observed FPS from `tools/benchmark_live_camera.py`; a large gap indicates scheduler/capture overhead rather than missing stage timing.
- A single physical camera and synthetic dual-stream tests have validated the scheduler architecture. A final two-physical-camera Jetson run is still required.
- Physical Jetson testing confirmed Backlight Compensation `1` brightens the dark image in `Auto Mode (0)` but has no visible effect in `Manual Mode (1)`. This is why firmware low-light is a separate emergency state rather than another manual exposure step.
- Automatic firmware low-light is disabled after a live max-exposure test flashed bright and then darkened when firmware auto took ownership. Manual Camera-tab controls remain available for experiments, but the production controller currently owns only `Exposure Time Absolute` within the live driver bounds.
