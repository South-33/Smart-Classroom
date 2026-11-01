# Enrollment website

## Student flow

The student enters a name, allows the front camera, then captures four poses:
frontal, chin up, moderate left and moderate right. Frontal establishes the
neutral pose. Green means an exact camera frame passed browser capture checks.
The final success screen appears after all four uploads succeed and Convex accepts
the complete upload manifest. Jetson verification continues in the background.

## Browser loop

Keep this path simple. The browser renders the camera directly in `<video>`.
JavaScript never redraws the preview.

`requestVideoFrameCallback` owns tracking when available, with a small
`requestAnimationFrame` fallback for older browsers. A WebKit replay showed
`video.currentTime` can expose only about half of a 30 FPS video's distinct
updates, so do not replace rVFC with a `currentTime`-only loop. The frame is
copied once to a maximum-1920px source canvas. A 720px copy of that exact
frame runs MediaPipe. If the frame is accepted, those exact two canvases become
the source and processing upload inputs; there is no post-acceptance image copy
or second 720px resize. Full-resolution pixels remain available for candidate
quality checks and capture. On real
1080x1920 phone captures in WebKit, 720px tracking cut median model time from
about 19 ms to 12 ms without materially changing pose estimates. There is no
inference queue, FPS cap, worker hop, pose hold or candidate state.
A current 180-frame desktop replay also did not justify lowering it: 640 saved
only about 0.1 ms median / 0.4 ms p95 end-to-end versus 720 while yaw differed
from the 720 result by about 1.9 degrees at p95. Keep 720 unless a device-class
benchmark shows a material win without changing pose decisions.

The tracker overlay and heat are not React state. They update the canvas/CSS
directly. React handles product events only: camera/model readiness, accepted
poses, errors and page stages. Heat colors interpolate for 60 ms in CSS so
camera-frame noise does not make the oval/dots visibly snap; tracking and
capture decisions are not throttled or delayed by that visual transition.

MediaPipe Face Landmarker is pinned to `@mediapipe/tasks-vision@1.0.1`, the
runtime used by the stable August-October phone flow. Load and warm the model
while the name screen is visible. After name submission, camera startup can run
in parallel with any remaining model initialization. Use GPU first and fall back
to CPU only if GPU initialization or warm-up fails. On the real 30 FPS phone
video, a WebKit proxy measured warmed GPU tracking at about 18 ms median / 37 ms
p95 versus CPU at about 39 ms median / 65 ms p95. GPU warm-up was slower, so
start it on the name screen rather than slowing the live tracker. Keep
`numFaces: 2` so enrollment can reject a second visible person.

Camera constraints prefer front 1920x1080 at 60 FPS but are not requirements.
Accept the mode the browser actually negotiates. If preferred constraints fail,
retry once with only `facingMode: "user"`. Debug diagnostics show both actual
FPS and the track's advertised maximum (`@30 MAX60`, for example). Do not force
60 FPS after startup: Safari may only offer that rate by reducing capture
resolution, while a sharp 1080p source is more valuable for enrollment.

## Capture checks

Every analyzed frame can become a capture immediately. There is no hold timer or
multi-frame confirmation state. A frame must have one face, fit the oval, use a
sane face scale/center, match the requested neutral-relative pose, avoid severe
inner-face shadow or highlight clipping, and pass an exact-frame inner-face
focus check.

Pose/geometry is checked before full-resolution image quality. Lighting and focus
only run after a frame is already inside the requested pose band. The
focus/lighting crop comes directly from stable Face Landmarker points around
the eyes, nose and mouth, so hair, ears, jaw, shirt and background are excluded.
One 192x192 crop/readback supplies both exposure clipping and focus detail;
there is no separate lighting canvas.
Lighting rejects clipping rather than absolute mean face brightness: more than
30% of the crop near black or 20% near white fails. This avoids treating skin
tone itself as exposure. Detail loss from dim/noisy capture is still rejected by
the focus gate.
Focus uses nine inner-face tiles and requires both good median detail and enough
detail in the weaker quarter of the face, so glasses or one sharp eye cannot
carry an otherwise smeared frame. Frontal must score at least 100 because it
establishes the session reference. Later poses must score at least 70 and at
least 65% of the accepted frontal focus, capped at 200. This keeps a sharp
session strict while avoiding an absolute floor that is harder for oblique and
chin-up views even when they remain useful to AdaFace. Head speed is not a
capture gate: if the exact pixels are sharp they can be accepted. Speed only
changes a failed-focus message from "Wait for focus" to "Move slower". If a
frame fails, the next newest frame is checked automatically.

The November 1 iPhone replay in
[`receipts/iphone-motion-gate-20261101.json`](receipts/iphone-motion-gate-20261101.json)
keeps that split conservative. A slow 11.6-second source had frontal focus 107;
the new later floor was therefore 70 and the first valid up view scored 71,
completing all four captures at 4.47 seconds. An intentionally abrupt 15.43-second
source established frontal focus 135, so its later floor was about 88; its best
angle-matching left, right and up views scored only 75, 29 and 28 and remained
rejected. Keeping the sharpest passing frame until scan completion did not
improve the retained Session 4 recognition holdout, so the browser still accepts
the first exact frame that clears the gates instead of retaining a candidate
buffer.

The Jetson keeps a stricter focus >=100 requirement before it trusts browser
pose metadata. A later browser capture in the 70-99 range can still be useful,
but it must pass the Jetson's independent pose check rather than receiving the
looser browser-trusted pose path. Lowering the browser's later-pose floor does
not lower that server-side pose-trust boundary.

Left/right yaw is 20-30 degrees relative to frontal neutral. Chin-up pitch is
20-30 degrees relative to neutral. These are MediaPipe estimates, not calibrated
physical angles. The browser is only a usability gate; Jetson re-detects and
verifies the accepted images independently.

These bands were selected from a 30 FPS replay tournament using the real phone
enrollment video, current production enrollment embeddings, and 53 fixed
classroom probes from Sessions 2 and 4. The first valid 20-30 degree four-pose
set matched 47/53 probes with no wrong-identity accepts, versus 43/53 for the
older low-angle gates, while adding about 0.1 seconds to this scripted motion.

## Upload boundary

Each accepted pose immediately encodes a source JPEG up to 1920px and a maximum
720px processing derivative, then pre-uploads both to Cloudflare R2. Upload work
must not block tracking.

Pre-upload does not publish an enrollment. Only after all four captures and all
four uploads succeed does the browser call `enrollment:markFramesUploaded` once
with hashes, sizes, pose labels, timestamps and capture metadata. At that point
the browser shows success and the student is done. Only then does the Jetson
worker see the session as ready; its verification must not hold the student on
the Finishing screen.

If the student abandons a session, backend-owned expiry cleanup cancels the
unfinished session and removes its reserved R2 objects. Do not rely on browser
unload handlers for cleanup on iOS.

Upload Retry reuses already compressed photos and requests fresh signed URLs.
The browser must not force the student to repeat a successful scan because a
network upload failed.

## Jetson boundary

Jetson owns authoritative face re-detection, alignment, PAD, AdaFace embedding,
identity consistency and final acceptance. Browser pose metadata can help route
known capture buckets, but it never replaces Jetson verification.

The phone alignment receipt at
`../../jetson/receipts/phone-enrollment-20261031.json` covers retained phone
captures and 720px derivatives. It is not population or device-diversity proof.

## Verification

Run:

    pnpm --dir ui/enrollment test
    pnpm --dir ui/enrollment build
    pnpm --dir backend typecheck
    pnpm --dir backend test
    .\dev.ps1 test pipeline/recognition/test/test_hosted_enrollment.py -q

Use `?debug=1` only for device profiling. Diagnostics may contain camera mode,
tracker delegate, inference FPS and task latency; never include names, photos or
session capabilities.
