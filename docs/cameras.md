# Cameras

This is the single source of truth for SmartCampus camera hardware, capture behavior, exposure policy, calibration, and camera-specific diagnostics. Production camera policy lives in the tracked root `config.json`; Jetson model preparation builds runtime artifacts but does not generate a second config.

## Installed cameras

| Slot | Placement | Device | Capture path |
|---|---|---|---|
| A | inside | 16MP ELP USB camera | 1920×1080 MJPEG, 30 FPS request, bounded GStreamer `jpegdec` |
| B | outside | Arducam B0497 | 1920×1080 YUYV, 30 FPS, V4L2 |

The two controls use the same V4L2 name but do not have the same range. For
these UVC devices, `exposure_time_absolute` is reported in `100 µs` units
(one count is `0.1 ms`); the driver limits are physical-camera specific:

| Device | Jetson node | Format / negotiated rate | Reported shutter range | Meaning of one count |
| --- | --- | --- | --- | --- |
| ELP (inside) | `/dev/video0` | MJPEG 1920×1080 @ 30.0 FPS | `1..5000` (`0.1..500 ms`) | `0.1 ms` |
| Arducam B0497 (outside) | `/dev/video2` | YUYV 1920×1080 @ 30.0 FPS | `5..10000` (`0.5..1000 ms`) | `0.1 ms` |

The production limits are deliberately different from those driver maxima.
The ELP normally targets `100` (`10 ms`), then spends its calibrated gain
range; only at maximum gain may darkness extend toward `200` (`20 ms`). The
Arducam normally targets `80` (`8 ms`), then spends gain, and only at maximum
gain may extend toward `180` (`18 ms`) before its explicit firmware low-light
fallback. A value such as `292` means about `29.2 ms`, not `292 ms`.
It is a valid firmware-auto value on the Arducam, but is not a motion-safe
software target.

Selection is name/profile based, not `/dev/video*` based. The Arducam is kept in
slot B. B0497 must enumerate at USB SuperSpeed (at least 5000 Mb/s).

The current Jetson topology places B0497 on the USB 3 hub at 5000 Mb/s and the
ELP on the USB 2 hub at 480 Mb/s; Bluetooth also shares the USB 2 hub. A single
`uvcvideo` completion warning was observed on the B0497 USB 3 path during the
2026-08-02 audit, but the following five-minute window had zero USB/UVC
warnings, zero reader restarts, zero repeated frames, and both cameras stayed
at about 30 FPS. If this warning becomes recurrent, test one physical change
at a time (B0497 cable or direct SuperSpeed port first) and keep the negotiated
profile at 5000 Mb/s; do not trade it for a lower-quality format to hide the
fault.

The ELP's larger native MJPEG frame was previously the freeze source. The active
capture child decodes before publication and writes to a reader-pinned
five-slot buffer. The engine borrows the latest slot through a reference-counted
read lease; the child never overwrites a protected slot or waits for a slow
consumer, and reports ring exhaustion instead of failing the camera process.

NVIDIA `nvjpegdec` did not negotiate the physical ELP UVC stream. The measured
software `jpegdec` path is retained; do not label a decoder “GPU accelerated”
without an end-to-end negotiation and cadence measurement on this camera.

## Exposure policy

The installed cameras intentionally use different metering policies.

Inside, subject-priority exposure meters in this order:

1. fresh pose-derived face region;
2. projected last face region on the current tracked person;
3. upper-person region;
4. the darker quartile of the room while no subject is present.

After a subject disappears, the inside controller holds the last subject
setting for `2.0 s` so a brief detector/tracker gap cannot change the metering
objective. It then returns to the empty-room target. This avoids both the old
indefinite dark-room hold and rapid subject/scene switching.

Outside, exposure meters the central background only. Current tracked-person
boxes (with a small halo margin) are excluded so a dark backlit silhouette
cannot brighten the sky and wash out the frame.

The controller uses weighted face midtones plus highlight/clipping guards. It
serializes writes through the capture owner, waits for actual write completion,
rejects frames captured before that completion, and holds through the
camera-specific settle window. Requested changes below the meaningful hardware
step are held rather than forced, which prevents two-point pumping.

Exposure metering reads the current original camera frame directly; it does
not resize or copy the 1920x1080 image. Each scene/subject observation takes a
sparse roughly 48x48 sample from the relevant ROI. The live engine uses the
controller's no-payload `update()` path and serializes exposure telemetry later
in the background status publisher, while meter/highlight quantiles share one
sorted sample. This keeps the exposure policy and UVC decisions unchanged while
removing avoidable per-frame CPU/allocation work. On the production Orin the
quiet-scene batch exposure p50 fell from ~0.292 ms to ~0.038 ms and p95 from
~2.69 ms to ~1.23 ms; the remaining tail is the intentional 0.2 s metering
event, not a full-frame image operation.

While the operator's Camera controls tab is visible, its normal status refresh
also reflects the controller's current gain and shutter. It does not issue an
extra camera query and never replaces manual values while adaptation is off.

### Inside ELP

- Saturation: `100`
- Manual exposure mode; dynamic frame rate disabled
- Startup shutter/gain: `20 / 0`
- Normal target: `100` (`10 ms`, about 1/100 s); emergency manual ceiling
  `200` (`20 ms`) only after gain reaches `100`
- Driver shutter range: `1..5000`; the shorter production ceiling protects
  recognition detail rather than merely preserving 30 FPS cadence
- Physical and production gain range: `0..100`; gain zero is preferred and
  the controller spends motion-safe shutter first, adding gain only when the
  normal shutter target cannot meet the active luma objective
- Calibrated gain model: luma is proportional to `gain + 63`; an 8 ms static
  sweep measured p45 luma `62..161` over gain `0..100` with linear fit
  `R²=0.99996`. The controller uses offset `63` so gain zero can jump directly
  to the useful value instead of walking upward one integer at a time.
- Face/person/empty-scene luma targets: `105 / 95 / 115`; the empty-room meter
  uses p25 so bright windows cannot hide a dark person from YOLO, while a
  detected face/person replaces that objective and retains highlight protection
- Post-write settle: `0.8 s`
- Direction-reversal hold: `2.5 s`
- Metering: subject priority, `2.0 s` dropout hold, then empty-room scene
- Whole-scene subject brake begins only at severe clipping; facial clipping
  still darkens immediately

### Outside B0497

- Manual exposure; backlight compensation `0`
- Minimum gain reported by the camera: `100`
- Driver shutter range: `5..10000`; production manual target/ceiling at 30 FPS:
  `80/180` (8/18 ms). The controller spends gain before moving beyond the
  normal target. Values beyond the ceiling are reserved for the
  camera's firmware low-light mode because they add motion blur; if the sensor
  honors the full exposure they can also reduce fresh-frame cadence.
- Calibrated gain response at 8 ms: gain `100, 130, 170, 220, 260, 300`
  produced background p25 luma `119, 143, 172, 196, 213, 224`. The fitted
  inverse response is `1.639372` (`R²=0.993683`), and gain `300` essentially
  hits the unchanged production target `225` in the installed daylight view.
- Background p25 luma target: `225`, approximately 15% brighter than the
  first live `193..196` result while preserving the accepted face-first look
- Metering: central scene with tracked people excluded
- Deliberate sky/background clipping is accepted; the clipping brake begins
  only beyond `68%` of the metered background
- Firmware low-light fallback: after manual gain `16000` and shutter `180`
  remain severely dark, enter camera auto mode with backlight compensation;
  return to manual control when ambient p25 recovers to `170`

The B0497 UVC exposure unit is approximately `100 µs`: `80` is about `8 ms`
and `180` about `18 ms`. The normal target is motion-first while the higher
emergency ceiling preserves the luma objective in darkness. These are policy,
not a claim about the driver's `10000` maximum.

At the B0497's 88-degree horizontal field of view, a person moving laterally
at about 2 m/s and 2-3 m from the camera moves roughly 660-990 pixels/second
in the 1920-pixel image. That is about 12-18 pixels of smear at 18 ms and
21-31 pixels at 31.3 ms, versus about 5-8 pixels at 8 ms. A 31.3 ms shutter is
cadence-safe on a 30 FPS stream, but it is not face-recognition-safe motion
freezing. Raising capture to 60 FPS does not shorten a manually selected 8 ms
exposure; it only supplies more frames and increases capture/USB work.

Longer shutter increases brightness but increases motion blur. Gain preserves
motion better but adds noise and does not recover already clipped highlights.
The controller therefore uses the motion-safe shutter target first, adds gain
when needed, and treats the emergency shutter ceiling as a low-light fallback.

### Live Jetson verification

Verified 2026-08-08 before applying the shorter-shutter source policy:

- The live ELP was manual at shutter `114` (11.4 ms), gain `0`.
- The live B0497 was manual at shutter `147` (14.7 ms), gain `197`.
- Static gain-response sweeps used the production capture formats, restored
  all controls, and restarted the engine after exclusive camera access. Their
  fitted results are recorded in the camera sections above.

After activating the measured runtime policy, both cameras remained manual
and healthy at about 30 fresh FPS:

- ELP: shutter `58` (5.8 ms), gain `25`, measured scene luma `88.9` against
  target `95` (inside the configured deadband).
- B0497: shutter `80` (8 ms), gain `239`, measured background p25 luma `222.2`
  against target `225`; backlight compensation remained off.

The 2026-08-18 inside-only recalibration supersedes the older ELP operating
point above. The failure was policy, not a sensor limit: `subject_hold` could
retain a bright-doorway face correction indefinitely after the room emptied.
A fixed-scene sweep changed only ELP shutter at gain zero and restored the
original live controls afterward. In the reviewed dark-room region, gain zero
at shutter `30` produced p55 `95` and shutter `40` produced p55 `123`; temporal
pixel noise stayed about `1.06–1.13`, versus `1.34` at the gain-25 baseline
(roughly 20% lower). Shutters `15, 20, 25, 30, 40, 50, 75, 100` were tested;
the normal target remains `100`, so all selected values remain motion-safe.

During the intermediate p55 checks, an empty-room sample could report scene
luma `126/130` at gain `0` and shutter `17` while a student in the darker
seating area was still too dark for YOLO to acquire. A frame distribution
confirmed why: at shutter `18`, p55 was `126` but p25 was only `64`. The final
idle policy therefore meters p25 to `115` and permits the naturally bright
windows to clip; once YOLO supplies a person or pose-derived face region, the
controller switches to the lower `95/105` subject targets and their stricter
facial highlight guard. A real person transition used gain `0` throughout,
moved shutter within `14..62`, held through short tracking gaps, and showed no
repeating reversal cycle. The outside profile, target, and control policy were
not changed by this calibration.

A later live transition exposed a delayed-feedback limit cycle that the short
transition check had missed. The recorded inside preview repeatedly alternated
about `19–21` p25 luma, with the image changing `0.7–0.8 s` after each command
and reversing again near the `2.5 s` direction hold. Gain corrections already
used the configured response filter, but shutter—the inside camera's preferred
actuator—applied the full proportional correction. Shutter and gain now share
the same damping, and the settle margin is `1.2 s`; only a measured face may
invoke immediate facial-clipping protection (bright pixels in a larger person
box are not evidence of a clipped face). The settle check also uses the frame
capture time, so an AI-delayed frame cannot be accepted merely because its
observation happened after the settle deadline.

The earlier 2026-08-01 cadence verification remains useful for separating
frame-rate limits from motion blur:

- Both capture children negotiated fresh `1920×1080` streams at about `29.8–30.0 FPS`; neither had a repeated-frame run or reader restart.
- The pose engine processed `25.6 FPS` paired batches with a `100%` batch-2 ratio; YOLO p50 was `26.7 ms` over the recent 30-second window.
- The ELP reached shutter `313` under the older long-shutter policy.
- The Arducam reached gain `16000`, manual shutter `180`, and firmware
  low-light auto under the older policy.

An isolated fresh-frame sweep then paused the engine, set manual mode and fixed
gain, measured four seconds of actual `read()` arrivals per shutter, and
restored the service and controls automatically. Freshness used the same
downsampled frame-signature counter as the production camera reader, not the
driver's negotiated FPS:

| Camera | Shutter values tested | Measured fresh FPS |
| --- | --- | --- |
| ELP | `1, 20, 100, 250, 313` | `29.83-29.88` |
| ELP | `500, 1000, 2000, 3130, 5000` | `19.84, 9.94, 4.98, 3.18, 1.99` |
| Arducam | `5, 15, 50, 100, 150, 180, 292, 500, 1000, 2000, 5000, 10000` | `29.88-29.92` throughout |

The ELP result gives the expected relationship above its frame-period limit:
`500` is about 20 FPS, `1000` about 10 FPS, and `2000` about 5 FPS. That
cross-validates the `100 us` shutter-count interpretation. `313` was the old
cadence ceiling; the current recognition-oriented emergency ceiling is `200`.
The
Arducam kept delivering fresh frames at about
30 FPS even at larger reported values; its exposure response flattened after
roughly `500`, indicating firmware/sensor clamping rather than permission to
use those values for motion-sensitive recognition. The Arducam manual ceiling
is `180`, reached only after gain is exhausted. These measurements validate cadence and
response; the ELP high-shutter median inter-arrivals were approximately
`50.25, 100.18, 200.18, 313.21, and 500.29 ms`, respectively. Absolute
exposure still follows the UVC/V4L2 contract.

These are operating observations, not new luma targets. Camera-specific luma
policy remains separate: the ELP meters subjects when present, while the
Arducam meters the background scene and intentionally tolerates sky clipping.

## Calibration and diagnostics

Run the exact production capture boundary:

```bash
python jetson/hardware/camera_diagnostics.py --config config.json
```

Run the guided face-lighting sweep while standing at the real recognition
distance and turning naturally:

```bash
python jetson/calibration/live_face_exposure.py
```

The sweep scores YOLO detection, SCRFD face availability, face quality, AdaFace
identity acceptance, luma, clipping, and blur. A useful calibration needs a
visible face at several actuator values; a run with zero detected faces has low
confidence and must not update persistent targets.

Before changing camera defaults, keep the contact sheets and compare at least
representative bright and low-light conditions. Actuator bounds are safety
limits; luma and face quality are the objective.
