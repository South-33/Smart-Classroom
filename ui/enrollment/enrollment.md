# Enrollment website

## Official student flow

On page load, preload MediaPipe Face Landmarker (classic worker preferred;
fallback for unsupported WebKit). The student enters a name, then authorizes
the front camera. Preferred mode is 1080p/30 FPS with a 720p fallback. Live
tracking freezes one source frame, analyzes a 512-pixel view, and meters
the detected face at 32x24. Camera delivery schedules the next analysis only
after the previous one finishes; there is no queue or fixed analysis FPS cap.
The immutable source is released after the decision. Only eligible candidates
get a full-size canvas copy and sharpness measurement. The saved JPEG uses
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
Head angular velocity must be <=90°/second, with a short on-screen hint for
fast turns or failed sharpness. Both defocus and motion smear are rejected.
The hidden frontal view gets two separate sharp candidates; the sharper is
saved and uploaded.
Each frame has one inference. Stability comes from successive camera frames,
never a second inference of the same photo. The Jetson verifies untrusted
poses independently. When the second frontal candidate is less sharp, the
earlier JPEG retains its own pose measurement and source capture time.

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

For device profiling, append ?debug=1 to the enrollment URL. It displays
the camera track's reported FPS setting, tracker worker/fallback type,
measured analysis FPS and average/maximum snapshot-to-result latency. The camera setting
is not a measured display frame rate.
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
