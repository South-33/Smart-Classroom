# Enrollment website

## Official student flow

On page load, begin fetching the pinned model and SIMD WASM in parallel with
page startup. Initialize MediaPipe Face Landmarker in a classic worker;
load the foreground SDK only if the browser needs compatibility fallback.
The student enters a name, then authorizes the front camera. Preferred mode
is 1080p/60 FPS with a 720p fallback. These are preferences; browsers and
cameras may deliver lower rates. FPS does not establish exposure or sharpness.
Until the first camera analysis returns, show a neutral oval and Preparing
your scan, with no red pose targets. Keep the preview composited during
preparation so camera frame callbacks continue. Live
tracking freezes one source frame, analyzes a 512-pixel view, and meters
the detected face at 32x24. Camera delivery schedules the next analysis only
after the previous one finishes; there is no queue or fixed analysis FPS cap.
The immutable source is released after the decision. Only eligible candidates
get a face sharpness measurement directly from that source. Only the best
eligible frame needs a full-size canvas copy. The saved JPEG uses
those same measured pixels, even if inference finishes after the head moves.
One model stays active. GPU tracking gets a short real-face timing sample;
only clearly slow tracking triggers one CPU trial. Keep CPU only for a clear
gain; otherwise restore GPU. Exclude cold calls and stop after that decision.
This bounds tuning cost and avoids repeated model changes. The
[delegate screen](receipts/delegate-screen-20261031.json) found different
winners across desktop browser engines. A later resolution check selected
512 pixels: more face detail at similar completed model cost, with better
agreement with a larger input. Neither check establishes phone speed or
calibrated head angles.
Full-size candidate canvases are released after encoding. Only compressed
blobs remain during upload and retry.

The oval warms as framing and lighting improve, then locks green only after
the hidden frontal capture passes its checks.
An unmarked NEUTRAL FRONTAL JPEG is selected automatically. The three
visible dots are CHIN UP, GENTLE LEFT, and GENTLE RIGHT. They start red and
heat toward yellow/green as head angles approach their targets. The phone
asks for 19–30° pitch for up and 18–29° yaw for left/right, with at least 18°
separation from the captured neutral reference. These are **MediaPipe
estimates**, not independently calibrated angles on every phone. A dot locks
only after a new full-resolution candidate passes angle, framing, lighting
and **face-only sharpness** checks: Laplacian variance on a 160-pixel facial
crop, provisional minimum 80. Measuring the face instead of expanded hair
or background prevents sharp background edges from hiding a soft face.
Every pose requires a 200ms steady window and at least three qualifying
camera frames, sampled at least 60ms apart. Angular speed must be <=18 degrees
per second and mean landmark movement <=.08 normalized image units/second.
Rates use elapsed source time, so the boundary does not change with tracker
FPS. A turn or loss of pose/framing resets the window. Choose the sharpest
qualifying frame, retaining its own pose metadata and capture time. This
reduces capture during turns; the sharpness threshold remains provisional
and cannot prove all visible softness is harmless. Keep blur warnings readable
while waiting.
Each frame has one inference. Stability comes from successive camera frames,
never a second inference of the same photo. The Jetson verifies untrusted
poses independently. Inference and motion checks use the source snapshot
clock. A selected earlier JPEG retains its own pose measurement and source capture time.

The browser reserves four Cloudflare R2 image slots when scanning starts.
Each accepted frame starts JPEG encoding and two R2 PUTs immediately:
one source JPEG (up to 1920 pixels, quality .92), one <=720px processing JPEG.
The backend receives exact capture metadata and SHA-256 checksums when all
four uploads finish. The capture UI closes the camera immediately after
validation and displays a clean Finishing page. Only Jetson-confirmed success
changes Finishing to a green check with Enrolled as "Name" and a Done button.
An error offers Retry and Start over;
previously encoded images remain available for retry without another scan.
A fresh run resets captured poses, network operations and completion state.

Recognition contract: New sessions use four views (frontal, vertical,
left_34, right_34), while the Jetson accepts old three- and seven-view
sessions. Frontal is kept because it matters for recognition even though
its capture is not shown as a dot. The up pose is a UX requirement,
not an independently established recognition improvement. The exploratory
pose study has limited independent visits and vertical examples. Do not
weaken Jetson recognition thresholds or claim equivalent accuracy.

## Production setup and failure diagnosis

The existing production Convex functions are compatible: the app reserves
four R2 slots before capture, then updates those SAME slots with their
measured pose metadata while the final JPEGs upload. Only then does it call
the existing markFramesUploaded mutation with source keys and checksums.
No Convex API/schema migration is required. Deploy the backward-compatible
Jetson worker BEFORE enabling four-view enrollment on Vercel. Vercel requires
only the public VITE_CONVEX_URL; R2 keys remain backend secrets.

Source verification streams and hashes up to four R2 bodies concurrently;
larger legacy sessions run in groups of four. Each image still requires the
complete byte count and SHA-256 match before enrollment proceeds. This removes
serial network waiting without another Jetson GPU task or whole-image buffers.
The [source verification check](../../backend/receipts/enrollment-source-verification-20261031.json)
retains unchanged hash/size results and the limits of its production timing sample.

Cloudflare R2 requires an explicit bucket CORS policy for browser uploads.
Replace the example origin with the exact production enrollment URL:

    [
      {
        "AllowedOrigins": ["https://enrollment.example.com"],
        "AllowedMethods": ["PUT"],
        "AllowedHeaders": ["Content-Type"],
        "MaxAgeSeconds": 3600
      }
    ]

A Safari Load failed/fetch TypeError can indicate a missing R2 CORS rule,
blocked network, or expired signed URL. Error text alone does not prove the
cause. The app retries with fresh signed URLs. Inspect Cloudflare R2 CORS
and the browser's failed preflight request before blaming Jetson. Preserve
the original JPEGs in private R2 storage for future model changes; do not
expire the enrollment/ prefix except under the institution's biometric
retention and erasure policy.

For device profiling, append ?debug=1 to the enrollment URL. Copy diagnostics
retains the build, browser, actual WebGL renderer, camera settings and measured
preview/tracking rates, plus snapshot, resize, task, transfer/guidance, tuning
and snapshot-to-result timings. It includes current pose, lighting and hold
state, but no name, session token or photos. The next-animation-callback wait
is not a physical camera-to-screen measurement. Camera settings do not prove
measured delivery. A high-performance GPU hint cannot force a discrete GPU.
The [browser hill climb](receipts/browser-hill-climb-20261031.json) separates
actual RTX measurements from software rendering and an integrated-GPU app run.
Keep two-face tracking: one-face mode saved about 2ms on the RTX task check,
but changes detection/smoothing behavior and needs a separate multi-face
safeguard. The continuous-notification scheduler did not give a consistent
benefit in its limited comparison, so retain the simpler after-analysis loop.
Normal student UI does not show it. The 11.6-second real head-turn video
completed all four captures in desktop Chromium, while a deliberately
defocused copy was rejected. This threshold has **not** been calibrated
across phones or demographics. Desktop Chromium does not establish
iPhone Safari speed or real backend completion.

If a worker initializes but cannot process camera frames on Safari, the
scan retries once, then switches to the foreground compatibility
tracker automatically. A worker timeout immediately triggers fallback
because its worker instance is already terminated. If foreground frame
processing also fails, the scan stops and shows Retry, rather than
continuing to consume CPU in an error loop.
Retry closes the failed tracker and creates a fresh model. Model assets use
an explicit version rather than a moving `latest` URL.

The Jetson retains its shared, deadline-aware pose/AdaFace queue. When a phone
selfie contains no detected body, its enrollment worker uses the packaged
MIT-licensed YuNet CPU model to require exactly one face and align its five
observed landmarks for AdaFace. Multiple detected people still fail. The
[Jetson check](../../jetson/receipts/phone-enrollment-20261031.json) accepted
seven retained phone JPEGs and their 720px derivatives, produced finite unit
embeddings, and rejected empty and two-face images. This isolated check is
not a loaded-capacity, cloud-completion or real-iPhone speed measurement.

`ui/enrollment/` owns the React/Vite browser enrollment UI, face guidance and
capture interactions, tests and static assets. `backend/` owns the shared
Convex API and functions; the browser does not run Jetson inference. Do not
move dashboard enrollment administration here: it is an operator-only page
inside the single dashboard application.

Run `pnpm --dir ui/enrollment test` and `pnpm --dir ui/enrollment build` from
the repository root. The **enrollment Vercel project** uses Root Directory
`ui/enrollment`, with its own `vercel.json` (output `dist`).
Keep **Include source files outside of the Root Directory in the Build Step**
enabled in Vercel: this pnpm workspace imports the shared `backend/` package
from the repository root. Vercel's monorepo-aware install uses the root
`pnpm-workspace.yaml` and `pnpm-lock.yaml`; do not copy dependencies here.
The project runs Node 24 and invokes the pinned pnpm through npm for install
and build. Keep both projects' `vercel.json` pins aligned with the root
`packageManager`; do not override these commands in the Vercel console.
MediaPipe is pinned exactly: its package version also selects the matching
WASM assets, so upgrading the JavaScript package cannot leave an older runtime.
Supply only the authorized public `VITE_CONVEX_URL` to the frontend; never
put a backend admin key or other secret in a `VITE_` variable. Vercel builds
the frontend, not the Convex backend deployment. See the
[two-site setup](../dashboard/dashboard.md#two-vercel-projects).
