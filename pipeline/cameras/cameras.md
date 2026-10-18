# Cameras

This file keeps camera facts that are specific to the installed hardware. Production values come from `pipeline/runtime/config.json`.

## Installed hardware

| Slot | Placement | Camera | Production capture |
| --- | --- | --- | --- |
| A | inside | 16MP ELP USB camera | 1920x1080 MJPEG at 30 FPS through GStreamer `jpegdec` |
| B | outside | Arducam B0497 | 1920x1080 YUYV at 30 FPS through V4L2 |

Camera selection uses the device name and configured profile, not a fixed `/dev/video*` number.

The owner clarified the horizontal mounting directions on Sep 22: looking from each lens,
A points about **30 degrees left** of straight into the classroom; B points straight
outward with about **5 degrees right** yaw. Both are around **1.60 m high**, mounted nearly
back-to-back with their backs touching. These are approximate mounting observations,
with the mount on the **left when exiting** the classroom and **right when entering**
from the hallway (the same physical jamb; lower end of the blue doorway in the owner's sketch),
not optical calibration. Vertical tilt, inside FOV, and exact wall-relative lens positions
remain unmeasured; Passage must not substitute a corridor-facing B axis for this report.

On Oct 6 the owner recovered a LiDAR-informed authored classroom and STEP mount
in [the classroom reference](../passage/training/scenes/classroom/scene.json).
The mount sits on the fixed **18 cm glass panel** beside the open door. Both
approximate lens fronts are on its room side, and B looks outward through the
glass. Glass blocks pedestrians but passes sight; an opaque partition centered
between the lenses misrepresents this mount. The recovered mesh's old 20-degree
name does not override the reported 30/5-degree directions above. The source
coordinates are approximate geometry, not new optical calibration.

The owner reports that people usually slide the door away from the camera-side
handle only far enough to pass. The open gap therefore often stays near that
jamb; a fully open doorway also permits paths outside A's FOV. Treat opening
width and view coverage as variable, not measured constants or a guarantee that
every crossing appears in both cameras.

The B0497 must enumerate at USB SuperSpeed, at least 5000 Mb/s. The current Jetson has the B0497 on the USB 3 hub and the ELP on the USB 2 hub. Treat repeated USB or UVC warnings as a hardware fault. Test cable and port changes before changing capture quality to hide the problem.

Both cameras report `exposure_time_absolute` in 100 us units. One count is 0.1 ms.

| Camera | Driver shutter range | Production target | Production ceiling |
| --- | ---: | ---: | ---: |
| ELP | `1..5000` | `50` or 5 ms | `170` or 17 ms |
| B0497 | `5..10000` | `80` or 8 ms | `180` or 18 ms |

The driver maxima are not useful production targets. Longer exposures keep the stream bright but smear a moving face.

## Capture behavior

The ELP's large MJPEG frames were the source of earlier freezes. The current camera reader decodes before publication and writes into a five-slot bounded ring. The engine leases the newest slot. The reader never overwrites a protected slot and never waits for a slow consumer. Ring exhaustion is a fault signal.

Manual dual-camera captures from `record.py` are durable validation inputs. Their default root is `pipeline/cameras/data/dataset_recordings`.

NVIDIA `nvjpegdec` did not negotiate the physical ELP UVC stream reliably. Keep the measured software `jpegdec` path unless a new end-to-end camera test proves a better option.

A later packet-level check bypassed that GStreamer limitation and decoded 16 retained physical MJPEG packets with NVIDIA's Multimedia API. The resulting BGR pixels differed only slightly from `jpegdec` (about 0.57 levels MAE on one full frame), but those differences changed detector person rows on 12/16 frames and pose outputs on 8/16 frames. Because that changes tracker/downstream semantics, the hardware packet decoder is also rejected; see [the retained packet evidence](../../jetson/receipts/inside-nvidia-jpeg-api-20261012.json).

An Oct 14 follow-up tested the installed `nvv4l2decoder` path rather than the
older Multimedia API sample. It is genuinely faster: live 1080p30 decode into
CPU-visible YUY2 reduced the capture process from about **13.07 to 3.66 ms CPU
per frame**. Jetson's ordinary YUV-to-BGR conversion is not a faithful JPEG
boundary here because the ELP stream is full-range 4:2:2. The qualification
therefore reproduced libjpeg-turbo's exact horizontal fancy chroma upsampling
and integer full-range YCbCr conversion before feeding the production TensorRT
models. Even then, detector person rows changed on **16/16** retained physical
frames (four changed row count) and pose output count changed on **13/16**.
Reject this branch despite the large CPU saving; image similarity is not enough
when production perception semantics move. Evidence:
[inside-nvv4l2-fullrange-rejected-20261014.json](../../jetson/receipts/inside-nvv4l2-fullrange-rejected-20261014.json).

The plain OpenCV V4L2 MJPEG path also underperformed the current GStreamer path on physical A/B capture.

An isolated libjpeg-turbo 3.2.0 JPEG8-ABI build preserved all 16 retained physical
frames exactly but saved only about 0.28 ms CPU per decoded frame. Preview JPEG
encoding at the existing quality saved about 0.13 ms with exact compressed bytes.
Keep the installed library: those savings do not earn another dependency build
and deployment path. See [the software JPEG trial](../../jetson/receipts/remaining-cpu-rejected-20261018.json).

The retained Oct 11 ingest simplification lets `jpegdec` negotiate the required BGR output directly instead of inserting a separate `videoconvert` stage. Twelve compressed frames captured from the physical ELP decoded byte-for-byte identically through the old and direct-BGR paths. In a matched short whole-appliance A/B where `linux_camera_capture.py` was the only provenance difference, Camera A process CPU fell from about 11.61 to 10.92 ms/frame in busy and 11.69 to 10.91 ms/frame in overload; busy processed throughput rose from about 25.00 to 26.05 FPS/camera with zero recording-pair drops. A longer confirmation kept the same direction but with smaller gains. Keep direct BGR because it removes work and code-path complexity; do not claim it resolves the remaining enrollment coverage, capture misses or scheduler replacements. Evidence: [camera-direct-bgr-20261011.json](../../jetson/receipts/camera-direct-bgr-20261011.json).

### Native capture storage

Unflipped cameras read into an unpublished, unleased ring slot. If a backend
returns separate storage or rejects the optional output argument, use the normal
copy. Flipped cameras keep their existing path. Published and borrowed slots
remain protected during reads and reconnects.

The [Jetson backend check](../../jetson/receipts/camera-destination-20261008.json)
measured about 1 ms less caller CPU per frame on both cameras. GStreamer and
V4L2 reused the destination on all 120 checked frames. Sensor wait stayed near
33 ms; it is not decoder CPU cost. Recorded replay pixels matched exactly.
Compare total read and publish cost: the destination write now occurs inside
`read_ms`. The complete seven-phase workload passed with all requested enrollment
images, zero recording drops and no new OC3 events. Phase FPS stayed within 1.5%
of the reference; no loaded FPS improvement is claimed.

### Capture CPU accounting

`capture_health.capture_cpu` reports **all capture-process threads** and its
**calling thread**, each in CPU milliseconds per delivered frame over the
two-second capture window. The calling-thread share is part of the all-thread
total, not another cost to add. `read_ms` remains elapsed wall time: it includes
sensor wait, blocking and decode, not pure CPU. Parent detector resize/pad is
separate from capture-child CPU.

The [all-thread Jetson measurement](../../jetson/receipts/camera-total-cpu-20261008.json)
found about **12.08 ms total / 1.31 ms caller** per delivered inside MJPEG frame
and **7.31 ms total / 2.72 ms caller** outside YUYV frame in one live window.
Both delivered about 29–30 unique 1080p FPS; the previous isolated 1.14/12.61
ms comparison was caller-only, **not an 11-times difference in total CPU**.
Ring publication was about 0.08–0.09 ms wall, while sensor-plus-read wall
remained about 33 ms. The latter must not be counted as active CPU.

**Benchmark accounting rule:** process-wide capture CPU per delivered frame is a
resource-cost measurement, not camera-to-model critical-path latency. Native
decoder/converter threads overlap the camera cadence and parent engine work. Keep
source delivery/cadence, blocking read wall time, capture-process CPU, parent
resize/letterbox latency, GPU input conversion and model execution as separate
lanes. A 30 FPS appliance can therefore coexist with a capture process reporting
more than 10 ms of aggregate CPU per frame. Future benchmark reports must not add
these overlapping measurements into a synthetic per-frame latency.

### Native camera ingest

Camera B now stays in qualified 1920x1080 YUYV through the capture ring instead
of materializing a full BGR frame on every camera tick. Camera A remains on its
qualified direct MJPEG-to-BGR path. The outside path derives only the view each
consumer actually needs:

- detector: 384x640 letterboxed model input;
- exposure and the inside signal guard: luma statistics only;
- preview: 640x360;
- recording: 960x540;
- recognition/PAD: small source-space face ROIs.

The qualified outside path keeps camera-native ownership, derives the exact detector
canvas from sparse source rows, meters exposure from exact sampled raw regions,
reuses detector content for preview, and converts only accepted recognition/PAD
rectangles. Full 1080p BGR is materialized only after a recording request. Camera B
keeps the same four-read raw-YUYV startup qualification budget, but may split it across
at most two V4L2 opens (two probes each) with one bounded 50 ms reopen delay. This
handles one transient wedged UVC stream instance without adding any per-frame work. If
both qualified raw opens fail, the existing BGR capture path remains the faithful
fallback. Reader status reports whether native YUYV was requested and actually active,
and the device benchmark treats a requested-but-fallen-back path as incomplete instead
of silently certifying the slower workload. In the full qualification run Camera B was
raw YUYV in every measured phase with zero fallback samples and about 1.38-1.44 ms
capture CPU per frame. Native YUYV is enabled only for the outside role at detector
side 640 with no configured flips. See the [startup-reopen acceptance receipt](../../jetson/receipts/camera-b-yuyv-startup-reopen-accepted-20261014.json).

This is the retained endpoint for Camera B: one native source buffer with explicit
derived views and no full-resolution BGR copy unless a real consumer needs it.
TensorRT still owns its persistent device input buffer; the camera owner supplies
the same detector pixels as before. Camera A remains on direct software `jpegdec`:
both GStreamer `nvjpegdec` and the lower-level Multimedia API hardware decoder have
now failed the physical fidelity/semantic gate, so there is no retained hardware-
decode branch on this Jetson.

Physical qualification kept the detector canvas byte-exact on 30/30 frames and
exposure samples/statistics exact on 240/240 regions. Raw face and PAD rectangles
also match the full-BGR reference exactly. In the matched loaded repeat, Camera B
capture CPU fell from about 6.65 to 1.47 ms/frame in busy and 6.81 to 1.43 ms/frame
in overload; the somewhat more expensive exact detector derivation still leaves a
combined Camera B capture+prepare reduction of about 4.1-4.4 ms/frame. Busy
throughput stayed effectively flat (26.96 control versus 26.92 repeat) and overload
moved from 18.39 to 18.59 FPS/camera. Combined child-miss plus scheduler-replacement
loss stayed 41 versus 42 in busy and 169 versus 169 in overload. Recording remains
below its 15 FPS loaded target as before; no recording-rate gain is claimed. See the
[accepted native-YUYV receipt](../../jetson/receipts/outside-native-yuyv-20261012.json),
plus the earlier [capture](../../jetson/receipts/outside-raw-yuyv-feasibility-20261012.json)
and [detector-view](../../jetson/receipts/outside-yuyv-detector-exact-20261012.json)
qualification checks.

The Oct 14 detector specialization removes another redundant part of that
qualified path. The exact 1920 -> 640 mapping uses only source centers
(3*x+1, 3*y+1), so converting 360x1920 YUYV to BGR and then discarding two of
every three columns was unnecessary. A narrow native helper now applies
OpenCV 4.12's exact integer YUV422 coefficients and rounding directly to the
230,400 pixels the detector consumes, instead of converting 691,200 pixels.
Random 1080p qualification was byte-exact; unsupported/non-contiguous buffers
and build/load failure keep the existing OpenCV fallback.

On Jetson the isolated operation moved from 4.39 to 0.95 ms median. In the
deterministic full A/B, Camera B preparation moved from 6.07 to 1.64 ms in
busy and 5.66 to 1.63 ms in overload. Busy throughput stayed effectively flat
(29.38 -> 29.35 FPS); overload moved 23.13 -> 23.27 FPS (+0.62%). Visible
overload capture-miss plus scheduler-replacement counts fell 399 -> 386 and
Camera B frame-age mean/p95 fell about 32.0/59.4 -> 25.0/54.8 ms. Both runs
completed the exact 21-request / 176-image enrollment workload, had zero
recorder drops and sealed all eight recording sessions. Recording cadence
itself remained effectively unchanged (1,380 -> 1,381 total pairs), so no
recorder gain is claimed. See
[the direct-YUYV detector receipt](../../jetson/receipts/outside-native-yuyv-detector-direct-accepted-20261014.json).

A stable-clock repeat pinned both sides to the 612 MHz balanced GPU profile
with the same deterministic 176-image demand. Busy / overload Camera B
preparation again fell from about 5.04 / 5.31 to 1.56 / 1.63 ms. Busy
throughput improved 0.89%; overload was effectively flat (+0.20%), while
Camera B overload frame-age mean improved from 31.3 to 20.6 ms. Both runs kept
zero recognition evictions and zero recording drops. Recovery loss counts were
noisy in the opposite direction, so they are retained as a caveat rather than
hidden or averaged away.

An isolated trial changed only supported GStreamer decoder/converter thread
limits (4/4, 2/4, 4/2, 2/2, then 4/4 again). Every variant retained 1080p,
BGR, the production decoder and direct destination writes at about 30 FPS;
variation in the repeated default exceeded the apparent CPU reduction. No
decoder-worker or backend change was accepted. Decoder and conversion costs
cannot be cleanly separated from this process-wide CPU sample alone. Recheck
inside image quality under useful room light: an exposure endpoint warning
is not cleared by good frame delivery.

### Direct MJPEG-to-BGR decode

The physical inside-camera path no longer inserts `videoconvert` after `jpegdec`.
Jetson GStreamer `jpegdec` already negotiates the required BGR output directly, so
the extra converter duplicated color-format work without changing the public 1080p
BGR frame contract. Keep `jpegdec max-threads=4`; an interleaved 240-frame replay
showed no material CPU difference between the explicit setting and the decoder
default, so removing that setting adds no useful optimization.

The acceptance probe captured 12 real ELP MJPEG frames once and decoded the same
compressed bytes through the old and direct-BGR paths. Decoded BGR bytes were exact
on every frame. The matched short appliance A/B reduced inside capture-process CPU
from about 11.6-11.7 to about 10.9-11.0 ms per delivered frame, increased busy
throughput from about 25.0 to 26.1 FPS and busy recording from 12.125 to 13.25 FPS,
while keeping recorded-pair drops at zero. A longer refined confirm using the retained
`max-threads=4` path completed enrollment, held 25.30 busy / 18.51 overload FPS,
wrote 13.0 / 11.4 recording FPS, restored services, and produced no OC3 increment.
Scheduler replacements and capture misses under busy/overload remain real unresolved
load signals; this change is retained because it removes redundant work, not because
it hides those signals. See `jetson/receipts/camera-direct-bgr-20261011.json`.

The inside stream has one cheap pre-model darkness gate in the parent capture worker.
It runs immediately after the raw frame lease and before detector resize, samples a
bounded grid, averages nearby pixels to suppress sensor speckle, and uses sparse p95
luma as the single useful-signal score. Three consecutive frames below `36` skip the
detector resize and all detector/pose/face work; while paused, every incoming raw
frame is still sampled and one frame at or above `44` resumes inference immediately
in that same model batch. The exact gate decision travels with the frame packet into
recording metadata instead of being reconstructed later. This deliberately
distinguishes the ELP's elevated black floor (measured p95 about `23..29`) from a
genuinely dim but usable classroom frame (measured p95 about `67`). Preview, exposure
control, and the recovery check remain alive while model work is suppressed.

## Exposure policy

Small equal-subject exposure quantiles avoid the generic `np.quantile` path.
The [Jetson check](../../jetson/receipts/exposure-small-quantile-20261012.json)
kept the float32 linear-quantile result exact and reduced a 2-20 subject call
from about 133-136 us to about 11-12 us. This is a CPU work-removal result only;
the loaded screen had different region counts and does not establish an FPS gain.
Color metering also computes the same float32 luma plane directly from B/G/R
channels instead of allocating a temporary three-channel float image first.

The cameras need different metering because they see different scenes.

Dense tracked-body exclusion now marks the exact sample-grid rectangles directly, rather than allocating a full Boolean grid for each body. The [October 8 Jetson check](../../jetson/receipts/benchmark-primary-exposure-20261008.json) matched 320 old/new metering outputs; at 30 boxes, isolated CPU fell about 21% (inside) and 22% (outside). The complete unchanged seven-phase workload finished all 96 enrollment images, eight recordings and requested clients with no measured failures, but its normal/busy/overload processed rates remained within the prior range. This is a small CPU reduction, not evidence of reaching loaded 30 FPS.

A later exact C++/ctypes rewrite of weighted face-region percentile metering was removed: it matched the NumPy results but was slower on the representative dense batch, so the extra compiler/native runtime surface was not justified. Keep the simpler room-first fast path that skips face percentiles when indoor geometry proves they cannot affect the decision. Evidence: [exposure-native-metering-20261011.json](../../jetson/receipts/exposure-native-metering-20261011.json).

### Inside ELP

**Physical scene model.** Camera A looks across the darker indoor room toward a
bright exterior. The useful occupied area is mostly in the lower part of the
frame; windows and outdoor light can be completely white without being a
problem. Normal exposure therefore belongs to the darker occupied-room
background, not the windows and not a person's clothing. A person near the
door can receive much stronger sunlight than the room. Only while the
recognition path has a current, large, usable frontal face may that face pull
exposure down temporarily. After that recognition opportunity is gone or the
identity is settled, the room target owns exposure again.

The inside camera uses one simple current-frame feedback loop. The fixed useful-room region owns normal exposure. Current tracked person boxes are removed from that room histogram, so a close body or dark clothing cannot make the controller think the room itself became dark. A tracked close face is only an upper exposure bound for recognition: it may darken the camera, but it can never request more light than the room baseline. Person brightness and pose/body brightness are not exposure targets.

Recognition face re-checks stay sparse after identity locks. Exposure reuses a
face only when recognition has a current usable face opportunity on that frame
(or a face crop produced on that frame). It does not solve a second
exposure-only face and does not keep projected/stale face geometry after the
recognition opportunity is gone. None of this geometry carries identity
authority; it is only a temporary ROI for the close-face exposure ceiling.

The camera is fixed, so empty-room metering deliberately uses normalized region `[0.05, 0.55, 0.90, 0.95]`, which covers the useful lower room instead of the bright upper windows/doorway. Current tracked bodies plus a small box margin are masked before the histogram is built. If fewer than 20% of the original room samples remain, the controller holds its current exposure instead of estimating from a tiny background sliver. Saturated samples are then omitted while at least 20% of the original room samples remain as real midtones; otherwise the unmasked samples are used so genuine whole-room overexposure can still recover.

Current policy:

| Setting | Value |
| --- | ---: |
| Startup shutter / gain | `50 / 12` from production config controls |
| Gain range | `0..100` |
| Saturation | `128`, the control's maximum, kept pinned |
| Preferred shutter | `50` or 5 ms; increase gain before longer shutter |
| Emergency shutter ceiling | `170` or 17 ms, only after gain is exhausted |
| Close-face threshold | face height at least `10%` of frame |
| Close-face p90 highlight ceiling | `220` |
| Useful-room p40 target | `98` after person masking and saturated-sample rejection |
| Meter interval | `0.2 s` |
| Deadband | `10` luma |
| Post-write settle | `0.45 s` |
| Maximum actuator step | `12%` per decision |

The inside gain response is close to linear with `gain + 63`. That calibration is used when shutter reaches its preferred bound and gain has to move. An Aug 31 manual `15 -> 60` shutter step measured through the running SmartCampus preview became visible after about `0.23 s`, so normal room corrections use a `0.45 s` post-write settle guard. Pre-write frames are also rejected by capture timestamp. The one exception is a newly available close face after a completed brighten: it may reverse that brighten immediately if its p90 highlight is already unsafe. An unsettled face frame may not stack another brighten.

The resting reference is `50 / 12`. The measured linear response gives
`5 × (12 + 63) / (7 × 63) ≈ 0.85` of the old `70 / 0` light response, with
29% less motion exposure. This is an operating-point estimate; gain amplifies
noise and cannot restore lost photons. Brightening uses shutter up to 5 ms,
then gain, and only then longer shutter up to 17 ms. Darkening removes that
longer shutter first, then gain, then normal shutter. The existing controller
implements this order; no additional exposure mode or motion estimator is needed.

A close face owns only one upper safety bound: p90 highlight `220`. If that
ceiling is exceeded, the controller makes one bounded darkening move (at most
25%) and waits for fresh post-write evidence before touching another actuator.
If the face is safely below the ceiling, ordinary room control continues; near
the ceiling, room brightening holds. The controller does not chase a separate
face-midtone target, because making one face perfect at the cost of a dark room
hurts YOLO, pose and tracking for everyone else. A face never asks for more
exposure on its own.

The retained 767-frame room audit found p40 below about `40` visibly poor,
`50..80` usable but dim, and roughly `90..120` useful and bright. The October 16
operator request lowers the room target from `115` to `98` (about 15%) and the
close-face ceiling from `235` to `220`. An eight-sample live preview probe at
maximum gain measured room p40 `68` at 17 ms versus `78` at 20 ms. This supports
the smaller emergency ceiling in that light; it is not a moving-face or loaded
recognition accuracy check. Very dark rooms can still exhaust gain and shutter.
See [the quality/exposure receipt](../../jetson/receipts/face-capture-quality-20261016.json).

The earlier 120-image close-face audit used the exact live meter: a 15% inset
ROI, Gaussian center weighting and weighted p90. Repeated center-face clipping
appeared near the high `240`s; a `190` ceiling darkened many usable faces. The
current `220` ceiling adds margin after the October 16 bright-face review. The
room remains the only source of positive exposure requests; the face is an upper bound.
See [inside-archive-exposure-calibration-20261009.json](../../jetson/receipts/inside-archive-exposure-calibration-20261009.json)
for the retained real-frame distributions, exact live-meter comparison and the
final verification receipt.

Earlier exposure pumping came from foreground contamination: a close dark body could move room p40 from background to clothing and falsely request more exposure. Person masking removes that feedback path. Diagnose ROI stability before changing UVC controls.

### Outside B0497

**Physical scene model.** Camera B looks outward toward the much brighter
exterior. A walking person is commonly darker than the sunlit background. The
door may be open to the exterior or closed behind bars, but the same rule
applies: sky, doorway and other background highlights may clip completely.
Preserving a generously exposed backlit person is more useful than protecting
those highlights. The controller therefore stays background-only: tracked
people freeze the exposure loop completely, followed by a short two-second hold
after the last tracked person leaves. Only clear-background frames are allowed
to retune the camera. The controller targets the existing background p25 value
of `233`; it is allowed to move both brighter and darker while the scene is
clear. A person can never cause that movement. The startup gain is kept low so
an engine restart does not begin from a blown-out frame. Because people move,
shutter gets a small motion-safe preference before extra gain, but long shutter
is still avoided to protect face detail.

The outside camera meters the central background only when no person is tracked.
While a person is present, exposure is frozen. A dark silhouette, glowing edge
or sun flare therefore cannot steer the camera in either direction.

Current policy:

| Setting | Value |
| --- | ---: |
| Daylight startup shutter / gain | `30 / 100` |
| Gain range | `100..16000` |
| Shutter range | `5..180` (0.5..18 ms) |
| Normal shutter target | `80` or 8 ms |
| Shutter-before-more-gain bound | `120` or 12 ms |
| Manual shutter ceiling | `180` or 18 ms |
| Background p25 target | `233` |
| Meter interval | `1.5 s` |
| Hold after last tracked person | `2.0 s` |
| Post-write settle | `1.0 s` |
| Direction hold | `3.0 s` |
| Brighten / darken damping | `0.40 / 0.20` |
| Background clipping | ignored |

At 8 ms, the measured gain response for gain `100, 130, 170, 220, 260, 300`
produced background p25 luma `119, 143, 172, 196, 213, 224` in that calibration
scene. The earlier live daylight calibration also reached p25 `226.81` at gain
`100` and shutter `38` (3.8 ms). A broader archive review is more representative:
204 retained daylight empty scenes had p25 median `231.48` and interquartile
range `227.19..235.16`. Together with the operator-approved daylight image near
gain `100` / shutter `30`, this supports keeping the existing target at `233`
and starting close to that useful daylight state instead of booting over-bright.
See [outside-archive-exposure-calibration-20261009.json](../../jetson/receipts/outside-archive-exposure-calibration-20261009.json)
for the stratified archive result.

When any person is tracked, Camera B makes no manual exposure correction at all;
the subject is not merely masked from the histogram. This prevents a glowing
backlit outline, flare or partial mask from steering the loop. After two clear
seconds, slow ambient metering resumes. The controller may extend shutter from
8 ms to 12 ms before requesting more
gain. This spends more photons before amplifying noise, but moving faces can
already smear at these settings. Above 12 ms, gain is preferred; the 18 ms
range remains an emergency step after gain is exhausted. Brightening uses a
moderate `0.40` response while ordinary darkening uses `0.20`. Because only
clear-background frames can steer Camera B, this still favors useful brightness
while letting a cloud-to-sun change settle back toward the `233` target without
subject-driven pumping.
If gain reaches
`16000` and shutter reaches `180` while the scene is still severely dark, the
camera can enter its firmware low-light auto mode. It returns to manual mode
after ambient p25 recovers to `170`, restores manual `80 / 100`, and then lets
clear-background metering settle normally toward the `233` target.

The `233` target and 18 ms ceiling belong to **manual adaptive control**. Bright
background clipping is not a reason to darken this camera. Firmware low-light
auto uses its own metering and shutter, so it can remain below our target at
dawn or dusk and can exceed the manual shutter ceiling. The existing health log
preserves luma, applied manual controls, limits, and firmware gain/shutter
readbacks; use those together with fresh-frame rate before changing limits. A
dark frame alone cannot distinguish an exhausted manual limit from firmware
metering. The Oct 3 inspection confirmed healthy daylight feedback and dark
retained dawn/dusk footage, but old logs lacked exposure fields, so the
historical actuator state could not be recovered.

The B0497 can continue reporting about 30 fresh FPS at long exposure values because the camera firmware clamps or changes behavior. That does not make those values safe for face recognition.

## Why the shutter limits are short

Estimate `blur_px = image_velocity_px_per_second × shutter_seconds`, so a
chosen blur budget gives `shutter_seconds <= blur_budget_px / image_velocity`.
Measure both in the same image scale. For recognition, scale native eye/nose
motion by `35.2377 / native_inter_eye_distance` into the aligned 112-pixel input.
This avoids assuming walking speed, distance or field of view.

The October 16 saved-face check found the following **sample** p95 velocities:

| Camera | Motion pairs | Aligned pixels/s | Predicted blur at 5 ms | Shutter for 2 aligned pixels |
| --- | ---: | ---: | ---: | ---: |
| Inside | 8 | 143 | 0.71 px | 14.0 ms |
| Outside | 30 | 779 | 3.89 px | 2.6 ms |

These sparse, selected pairs average motion over 0.25..1.5 seconds. They do not
bound instantaneous motion or establish recognition accuracy. Two aligned
pixels is an example budget, not an accepted quality threshold. The inside
5 ms preference is reasonable against this sample; the 17 ms fallback predicts
2.43 aligned pixels at its p95 velocity. Longer shutter limits protect dim-scene
visibility, not enrollment quality. Outside daylight control can settle far below
its 8 ms preference; do not treat that preference as the applied shutter.

Brightness still needs measured feedback. Locally, the ELP response is roughly
proportional to `shutter_ms × (gain + 63)`. Replacing 16.2 ms / gain 100 with
5 ms at the same response would need gain about 465, above the hardware maximum
of 100. Gain cannot restore photons or signal-to-noise ratio; processed luma also
depends on scene light and the camera's image processing. Keep the existing
calibrated loop and reject unsuitable face pixels instead of adding a motion
controller from this small sample. See [the measurement](../../jetson/receipts/face-capture-quality-20261016.json)
and [the sensor guidance](https://docs.baslerweb.com/optimizing-image-quality).

Thirty FPS cadence and motion-safe exposure are different constraints. A camera
can still deliver fresh 30 FPS frames while each frame contains too much smear.

## Durable measurements

- A forced reader-process exit on each installed backend resumed fresh frames in
  about 2.05 seconds without restarting the engine or resetting source indexes.
  Both streams later returned to 30 FPS. The [device check](../../jetson/receipts/camera-process-recovery-20261008.json)
  covers one process exit per camera, not cable loss or identity continuity.
- ELP fresh-frame rate stayed about 29.8 FPS through shutter `313`. At `500, 1000, 2000, 3130, 5000`, it fell to about `19.8, 9.9, 5.0, 3.2, 2.0 FPS`. This matches the 100 us exposure-unit interpretation.
- The ELP can retain the roughly 10 FPS timing state after dynamic framerate or aperture-priority experiments even when manual shutter reads back at `200`. Re-enabling Adaptive reopens only the inside capture, reapplies its configured manual controls, and requests a fresh 30 FPS negotiation; the outside camera is not restarted.
- B0497 fresh-frame rate stayed about 29.9 FPS across the checked shutter range, including values far above the production ceiling. Its brightness response flattened at high values, which points to firmware or sensor clamping.
- Raising capture rate does not shorten a manually selected exposure. It only asks for more frames and adds USB and decode work.
- Exposure metering samples a sparse region from the original camera frame. It does not resize or copy the whole 1920x1080 image.
- Dense-person masking uses exact sample-grid bounds; room metering runs once per update. Singleton quantiles preserve the original float32 result. Face-meter grids remain immutable and use a bounded cache. These changes reduce repeated CPU work without changing exposure decisions. Jetson measurements belong in the pipeline optimization receipt.
- On Aug 31, a manual gain-0 shutter sweep under the live room lighting was monotonic and repeatable in both directions. The visible pumping was therefore controller feedback/ROI instability rather than random ELP UVC behavior.

These measurements explain the policy. They are not a second copy of the policy itself. `pipeline/runtime/config.json` remains authoritative.

The [October 9 exposure-profile receipt](../../jetson/receipts/camera-exposure-profiles-20261009.json)
records the real room/outdoor geometry, final two-profile policy, focused tests
and the live Jetson stability soak.

## Calibration and diagnostics

Check the exact production capture boundary:

```bash
python jetson/hardware/camera_diagnostics.py --config pipeline/runtime/config.json
```

Use recorded pose-crop measurements and the engine's exposure readbacks when
comparing lighting at recognition distance. The retired standalone face-lighting
sweep loaded a separate face detector and did not represent the live pose route.

Recording exposure `gain` and `shutter` now use firmware readbacks while
`firmware_low_light` is true; an unavailable readback stays unknown. Recordings
before the October 16 telemetry fix retained manual shadow values in that mode,
so those values cannot establish actual shutter time. Even current metadata is
the latest controller/readback context, not sensor-stamped per-frame exposure.

When changing camera defaults, compare bright and low-light examples and restore the original controls after isolated tests. Shutter and gain limits protect motion and stability. Luma and face quality are the actual objective.

Capture reconnects immediately after a read returns an unexpected shape or dtype.
Only a reopened stream with the original layout can publish into the ring. The
capture-loop test verifies recovery, recovered pixels and release cleanup.
