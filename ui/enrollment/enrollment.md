# Enrollment website

## Official student capture flow

The phone now captures **three face directions automatically**: forward,
gentle left (approximately 14â€“30 degrees of yaw), and gentle right
(approximately 14â€“30 degrees). The student keeps the phone steady and turns
their head gently; they do **not** need deep side profiles, 90-degree turns,
or vertical chin movements. The phone retains the best quality-approved image
for each direction, then uploads three source images and their processing
derivatives. All three dots start red. Each dot moves independently from red through
yellow toward green as the face approaches its target angle. A dot stays green
after one sharp, correctly angled frame. The oval changes between red and green
according to framing and image quality, independently of pose. Five small
tracking markers show that face landmarks are updating.
The dots, completion check and Convex target count all
use the same three-pose contract. The worker produces center, left, right and
global identity templates; it also accepts an earlier seven-pose session to
finish an upload started before the change.

**Decision, October 30, 2026:** Minimize the required head movement rather than
the number of automatic frame captures. A small head sweep is easier than
turning 50â€“65 degrees or tilting up/down. In the exploratory single-person
Session 4 replay, front + both moderate sides matched roughly 89% of 35
correlated visit crops with two automatic frames per pose; seven directions
matched roughly 91%. This one-frame difference is not an independent
population accuracy result. Extra up/down captures were poorly sampled, and
the replay relied on a previously identified track and an offline crop path.
The shorter path is therefore the **chosen product UX**, not a claim that its
recognition quality is proven equal to seven poses. Maintain the existing
quality and ambiguity thresholds; verify future independently labeled visits
and different-person cases before expanding or removing safety rules. A
rejected three-pose scan is retried; there is no unverified automatic fallback
to deep side turns. Private diagnostic evidence is retained under the ignored
`pipeline/recognition/output/full-enrollment-video-20261030/` folder; the
movement audit is `movement-review.md`.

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

## Mobile camera and source-image contract

The app starts downloading MediaPipe Face Landmarker as soon as the page opens,
while the student enters their name. **No camera permission is requested until
name submission.** The browser prefers a **1080p / 30 FPS** front camera,
with 720p front-facing, basic front-facing and generic camera fallback.
These are preferences, not guaranteed sensor output. The actual resolution
and FPS come from the camera track settings. The preview appears as soon
as the stream is attached instead of waiting for a first-frame callback.
The preview uses the browser camera stream, while face/quality inference is limited to roughly 15 FPS on
a downscaled maximum-512-pixel image. MediaPipe tries GPU then CPU.

Each input camera frame is copied **before** inference, so the pixels
retained for an accepted pose are exactly the pixels checked by the tracker,
blur and light gates. One sharp, correctly angled frame is kept per pose
(maximum 1920 pixels on the long side). The oval guides framing; size limits
reject only extreme distance outliers. Moving the head is not itself a failed
capture: the captured pixels are checked for blur. If browser stability is
above the old trust threshold, Jetson must independently verify the pose.

After capture the browser encodes **three JPEG source images** at quality 0.96
and three maximum-720-pixel JPEG derivatives. Presigned URLs upload both
versions to the private Cloudflare R2 bucket. Convex stores verified source
metadata and checksums. Jetson processes verified media, creates AdaFace
embeddings and publishes derived templates. The source JPEGs remain in R2 for
future re-embedding when the face recognition model changes. No automatic
deletion rule should apply to the R2 enrollment/ prefix. Local Jetson copies
are transient; the R2 originals are authoritative. A future re-embedding
migration tool is a separate task, not part of capture. Follow institutional
biometric consent, access and erasure policies.

Face Landmarker uses a **classic Web Worker** where supported. The
MediaPipe WASM loader failed in a Vite module worker, while the classic
worker passed a real-video Chromium test. If WebKit cannot initialize the
worker, the app uses prewarmed main-thread inference. Runtime worker failures
also trigger a compatibility fallback; failures show a retry instead of
silently stopping. Only one frame can be in flight, so stale frames cannot
accumulate. Frame scheduling uses requestAnimationFrame and caps analysis at roughly
15 FPS, avoiding browser-specific video callbacks and stale camera timestamps. A small overlay renders five tracking markers
instead of a dense face mesh.

This was tested with a recorded turn video and a simulated camera stream
in desktop Chromium, plus unit tests. **Physical iPhone performance and
real backend enrollment completion remain unverified.**
