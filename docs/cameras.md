# Cameras

This file keeps camera facts that are specific to the installed hardware. Production values still come from root `config.json`.

## Installed hardware

| Slot | Placement | Camera | Production capture |
| --- | --- | --- | --- |
| A | inside | 16MP ELP USB camera | 1920x1080 MJPEG at 30 FPS through GStreamer `jpegdec` |
| B | outside | Arducam B0497 | 1920x1080 YUYV at 30 FPS through V4L2 |

Camera selection uses the device name and configured profile, not a fixed `/dev/video*` number.

The B0497 must enumerate at USB SuperSpeed, at least 5000 Mb/s. The current Jetson has the B0497 on the USB 3 hub and the ELP on the USB 2 hub. Treat repeated USB or UVC warnings as a hardware fault. Test cable and port changes before changing capture quality to hide the problem.

Both cameras report `exposure_time_absolute` in 100 us units. One count is 0.1 ms.

| Camera | Driver shutter range | Production target | Production ceiling |
| --- | ---: | ---: | ---: |
| ELP | `1..5000` | `100` or 10 ms | `200` or 20 ms |
| B0497 | `5..10000` | `80` or 8 ms | `180` or 18 ms |

The driver maxima are not useful production targets. Longer exposures keep the stream bright but smear a moving face.

## Capture behavior

The ELP's large MJPEG frames were the source of earlier freezes. The current camera reader decodes before publication and writes into a five-slot bounded ring. The engine leases the newest slot. The reader never overwrites a protected slot and never waits for a slow consumer. Ring exhaustion is a fault signal.

NVIDIA `nvjpegdec` did not negotiate the physical ELP UVC stream reliably. Keep the measured software `jpegdec` path unless a new end-to-end camera test proves a better option.

The plain OpenCV V4L2 MJPEG path also underperformed the current GStreamer path on physical A/B capture.

## Exposure policy

The cameras need different metering because they see different scenes.

### Inside ELP

The inside camera uses one simple current-frame feedback loop. It meters the best evidence available in this order: fresh face, reliable pose torso, stable upper-body person crop, then a fixed useful-room region. There is no tracker owner, tier hold, subject hold, laptop detector, or window classifier.

The generic person fallback uses the central upper half of the YOLO box, not the old small head proxy, so a desk, bag, or laptop near the bottom of the box cannot dominate global exposure. Pose metering requires confident left/right shoulders and hips and meters the torso they define. Face metering uses only a fresh current face crop; the exposure code does not care which upstream face-crop path produced it. Person and pose measurements get one 50/50 previous-sample smoothing step to reject bbox jitter. Face and room changes stay immediate.

The camera is fixed, so empty-room metering deliberately uses normalized region `[0.05, 0.55, 0.90, 0.95]`, which covers the useful lower room instead of the bright upper windows/doorway. Saturated samples are omitted from this room histogram while at least 20% real midtone samples remain. If nearly the whole useful-room region is saturated, all samples are used again so genuine whole-room overexposure can still recover.

Current policy:

| Setting | Value |
| --- | ---: |
| Startup shutter / gain | `150 / 0` from `config.json` controls |
| Gain range | `0..100` |
| Saturation | `128`, the control's maximum, kept pinned |
| Normal shutter target | `150` or 15 ms |
| Emergency shutter ceiling | `200` or 20 ms, only after gain is exhausted |
| Normal face median target | `112` |
| Close-face median target | `100` when face height is at least `10%` of frame |
| Person / pose median target | `125` |
| Useful-room p40 target | `165` after saturated-sample rejection |
| Meter interval | `0.2 s` |
| Multi-subject quantile | `0.50` |
| Deadband | `10` luma |
| Post-write settle | `0.45 s` |
| Maximum actuator step | `12%` per decision |

The inside gain response is close to linear with `gain + 63`. That calibration is used when shutter reaches its preferred bound and gain has to move. An Aug 31 manual `15 -> 60` shutter step measured through the running SmartCampus preview became visible after about `0.23 s`, so the controller uses a `0.45 s` post-write settle guard. Pre-write frames are also rejected by capture timestamp.

Brightening uses shutter to `150` first, then gain, then the `200` emergency shutter range. This keeps gain at zero whenever the tested motion-safe shutter can expose the useful scene cleanly. Darkening reverses that order: emergency shutter down, gain down, then normal shutter down.

On Sep 1, the manually selected `shutter 150 / gain 0` image was the accepted visual reference. On that live frame, the new useful-room region measured about `165` at p40 after saturated samples were removed, while the stable upper-body person median was about `127`. The production targets are calibrated around that real frame rather than around the old head-proxy readings.

The Sep 1 failure after a runtime restart was not a camera-firmware change: with the same code and scene, the old person meter swung roughly `95..185` luma while gain bounced roughly `53..75` and the overall frame stayed about 80% clipped. Small YOLO-box movement was moving the old head proxy across the subject, black laptop, and bright background. The current meter removes that unstable geometry instead of adding more control state.

### Outside B0497

The outside camera meters the central background and excludes tracked people with a small margin. A dark silhouette should not cause the camera to brighten the sky and wash out the scene.

Current policy:

| Setting | Value |
| --- | ---: |
| Startup shutter / gain | `80 / 300` |
| Gain range | `100..16000` |
| Normal shutter target | `80` or 8 ms |
| Manual shutter ceiling | `180` or 18 ms |
| Background p25 target | `245` |
| Post-write settle | `0.2 s` |
| Background clipping brake | starts at `68%` |

At 8 ms, the measured gain response for gain `100, 130, 170, 220, 260, 300` produced background p25 luma `119, 143, 172, 196, 213, 224`. That is why gain `300` is a useful daylight starting point.

The controller spends gain before extending shutter past 8 ms. If gain reaches `16000` and shutter reaches `180` while the scene is still severely dark, the camera can enter its firmware low-light auto mode. It returns to manual mode after ambient p25 recovers to `170`.

The B0497 can continue reporting about 30 fresh FPS at long exposure values because the camera firmware clamps or changes behavior. That does not make those values safe for face recognition.

## Why the shutter limits are short

At the B0497's roughly 88 degree horizontal field of view, a person moving laterally around 2 m/s at 2 to 3 m distance moves about 660 to 990 pixels per second in a 1920-pixel image.

That is roughly:

- 5 to 8 pixels of motion at 8 ms;
- 12 to 18 pixels at 18 ms;
- 21 to 31 pixels at 31.3 ms.

Thirty FPS cadence and motion-safe exposure are different constraints. A camera can still deliver fresh 30 FPS frames while each frame contains too much face smear.

## Durable measurements

- ELP fresh-frame rate stayed about 29.8 FPS through shutter `313`. At `500, 1000, 2000, 3130, 5000`, it fell to about `19.8, 9.9, 5.0, 3.2, 2.0 FPS`. This matches the 100 us exposure-unit interpretation.
- The ELP can retain the roughly 10 FPS timing state after dynamic framerate or aperture-priority experiments even when manual shutter reads back at `200`. Re-enabling Adaptive reopens only the inside capture, reapplies its configured manual controls, and requests a fresh 30 FPS negotiation; the outside camera is not restarted.
- B0497 fresh-frame rate stayed about 29.9 FPS across the checked shutter range, including values far above the production ceiling. Its brightness response flattened at high values, which points to firmware or sensor clamping.
- Raising capture rate does not shorten a manually selected exposure. It only asks for more frames and adds USB and decode work.
- Exposure metering samples a sparse region from the original camera frame. It does not resize or copy the whole 1920x1080 image.
- On Aug 31, a manual gain-0 shutter sweep under the live room lighting was monotonic and repeatable in both directions. The visible pumping was therefore controller feedback/ROI instability rather than random ELP UVC behavior.

These measurements explain the policy. They are not a second copy of the policy itself. `config.json` remains authoritative.

## Calibration and diagnostics

Check the exact production capture boundary:

```bash
python jetson/hardware/camera_diagnostics.py --config config.json
```

Run face-lighting calibration at the real recognition distance:

```bash
python jetson/calibration/live_face_exposure.py
```

A useful face calibration needs visible faces across several actuator values. A run with no detected faces should not change persistent targets.

When changing camera defaults, compare bright and low-light examples and restore the original controls after isolated tests. Shutter and gain limits protect motion and stability. Luma and face quality are the actual objective.
