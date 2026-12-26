# Dashboard

The dashboard is the responsive React/Vite UI for both operator and shared access. [Pipeline](../../pipeline/pipeline.md) owns live models, attendance meaning, and recording evidence. [Jetson](../../jetson/jetson.md) owns service operation.

## Navigation and local checks

The approved dashboard runs at `/`. Both listeners serve the same build. Home shares Health's read access; the server remains the authority for data and available actions.

- **Desktop:** Home, Health, Attendance, and Recordings are shared tabs. The timeline calendar opens Recordings. Operators also have Cameras, Room, Enrollment, Profiles, and the engine and LCD controls in the header.
- **Phone:** The bottom tabs are Home, Attendance, and Health. Home shows both cameras, the live room count, today's attendance, recent crossings, and a link to Recordings. Operators get the door confirmation on Home, direct light and AC controls, and a More menu for additional pages and system controls. Shared viewers cannot change devices, identities, live overlays, or services.
- **Phone work views:** Home, Health, daily Attendance, Room and Cameras show live feeds side by side. Enrollment, Profiles and the Recordings browser use the full screen without requesting live feeds. In landscape on short screens, they stay beside Attendance or Health while the list scrolls. Tap either to enlarge. Day view expands a student’s times in place. Month, Year and Custom replace the camera pair with a searchable roster. Select a student for the report, then open a date to see the day’s evidence. Health shows camera and recorder rates, space above reserve, and service warnings without needing to expand Device readings.
- **Phone playback:** Open a crossing or saved moment for a dedicated player. The scrubber, transport, and Timeline options (including permitted local overlays) appear only during playback. Back restores the previous list and scroll position. Live overlay editing stays on the operator desktop.
- **Timeline:** Day, 1 hr, and 10 min scales share the same player. Crossings are grouped by space on the ruler. Attendance opens exact footage when available; missing footage is not silently replaced by a nearby event.

For local development from the repository root, `./ui/dashboard/start.ps1` opens the operator development server on port 1431; `./ui/dashboard/start.ps1 -Shared` selects the shared listener on port 1432. Both bind to loopback and proxy **real** APIs, so operator actions can affect the classroom. Use the mocked tests for control checks. Run `pnpm --dir ui/dashboard test` and `pnpm --dir ui/dashboard build` for the dashboard, or `./dev.ps1 verify` for all local checks.

For a static-only Jetson release, test and build first. From the repository root:

1. Run `./dev.ps1 jetson plan ui/dashboard/dist/assets ui/dashboard/dist/favicon.svg ui/dashboard/dist/index.html`. Check the target and file list.
2. Run `./dev.ps1 jetson sync ui/dashboard/dist/assets ui/dashboard/dist/favicon.svg`. Verify the new assets before publishing the HTML that references them.
3. Run `./dev.ps1 jetson sync ui/dashboard/dist/index.html`. Fetch both listener roots and assets without caching and compare SHA-256 hashes with `dist`. Confirm the signed-out shared root still requires a PIN. Static changes need no service restart.

## What runs

- **Stack**: one React + TypeScript + Vite build (no UI kit, router, query/state library, CSS framework, or animation framework). On Jetson, Starlette + Uvicorn serve static files and APIs (no Node server). API responses use streaming-safe gzip, authenticated bootstrap can include `initial_status`, attendance/calendar/profile polls short-circuit on unchanged revisions, candidate face images support ETag `304`, and `RecordingLibrary` keeps a disk-backed calendar cache, per-slot decoder locks, and an LRU frame cache.
- **Desktop wrapper**: `smartcampus` opens the Jetson URL in a thin Tauri window with no bundled dashboard build, API client, service worker, or PWA cache. Enlarged live and saved views fit a 16:9 frame above the timeline. The image stays uncropped; unused space falls outside the frame.
- **Single media/model owner**: the engine owns cameras and models; the dashboard reads IPC and owner APIs (`pipeline.attendance.store.read_attendance_day`, `RecordingLibrary`). Never add another attendance ledger, video archive, or per-viewer model owner.
- **Campus timezone**: all attendance/recording dates, event clocks, and day boundaries use `Asia/Phnom_Penh` (`UTC+07:00`), never browser local time. Midnight belongs to the new campus day; recordings spanning midnight are clipped only in the review timeline without altering source timestamps.
- **Attendance semantics**: month cells count distinct students with an entry, exit or inside sighting. Outside sightings alone do not count. Entry/exit totals include both named and unnamed confirmed crossings, once per stable Passage ID, including journal-only crossings after footage expires. Neither total estimates current occupancy. Only the operator can recover names from recording metadata; the shared day view uses journal names and an aggregate movement count. Missing shared evidence is shown as unavailable, not a measured zero.
- **Attendance history**: Search by current student name. Each student counts once per campus day. History can use inside and outside sightings to complete a visit. The daily event trail times only paired crossings, so its total may differ. Breaks and incomplete visits add no time. Missing times remain unknown. Year opens months, and Month offers a list or calendar of recorded days.
- **Attendance review**: The student trail groups a camera switch within 5s as one unconfirmed activity unless there is a confirmed crossing. Expand same-side observations within 10s to inspect the exact journal and recording timestamps. Confirmations keep their own time; two confirmations never merge. Unnamed totals count crossing IDs, not people. Within each campus hour the view splits by direction into groups of at most 12 crossings in a two-minute span.
- **Saved-footage playback & deep links**:
  - Desktop keeps the roster alphabetical across periods. Select the date for the campus calendar, then expand observations for the original timestamps. The calendar uses journal identity first and only fills missing passage IDs from recording evidence.
  - Exact retained footage is located on demand (`/api/v1/recordings/locate?at=...`); a missing recording offset is never treated as second zero.
  - A new seek cancels the superseded frame request. Each camera decodes as it arrives; the viewer publishes one pair together, marking the previous moment during the wait. Requests time out after 10s. Missing footage is distinct from a transient error and does not loop on retries.
  - Changing months in Recordings selects the latest indexed day in that month, or its first day if empty. Playback and 10s skips look up exact coverage beyond the loaded pages. A new catalog revision discards older pages.
  - Portable exact-open URL: `/?page=recordings&session=<id>&at=<seconds>&wall=<unix-ms>` (all three must be valid; `wall` selects the campus day only; carries navigation coordinates, not identity truth).
  - A missing exact timestamp never jumps to a substitute clip. The player requests same-day gap boundaries with `gap=1` and offers an explicit **Resume** at the next indexed recording. Source targets and preview limits are separate; overlapping loaded clips prefer indexed timing, then event/context over background, then the higher rate.
  - Playback supports 0.5x/1x/2x/4x capped at **8 frame-pair requests/s** with 1 pair in flight (skips obsolete moments rather than exhausting Jetson CPU; 15 FPS review drove remote service CPU from ~54% to ~71% of one core).
  - Drag left from the timeline’s live edge for saved review. Return to the right edge of today to resume live video. Retained coverage renders as one green band (no separate rate/rotation bands or height-changing gap banners).
- **Room & header boundaries**:
  - The private header shows the engine state. Health distinguishes low light from signal loss, delayed status from an offline service, and free disk from recording space above the reserve. The horizontal strip shows used, recordable and reserved space (free-space breakdown only if total is unavailable).
  - Room light commands keep the accepted target visible while Tuya relay readback catches up; AC/IR has no physical readback, so edits buffer locally until **Save** transmits the full IR state. AC and F3 light errors (`ac_error`, `lights_error`) stay independent (`available=false` only if both fail). Manual door override (`manual_unlocked`) sits alongside automatic policy unlock.
- **Profiles**: defaults to current persisted `half:*` automatic profiles (`frozen-v5` lifecycle; stale derived state is read-only preview). Naming sends the exact displayed encounter/source IDs + `half:*` ID for server revalidation, and can either create an enrollment or confirm sightings on an existing enabled source-backed person without changing enrollment vectors. Review groups (Same person / Separate / delete) remain operator-only and never feed automatic routing. Both naming paths require >=2 distinct eligible source faces and publish <=5 images. Vectors and similarity scores stay server-side.

## Streaming

- **Live cameras**: `smartcampus-media.service` encodes one demand-driven **640x360, 30 FPS, 1,800 kbps H.264 baseline/fMP4** stream per requested camera (`pipeline/runtime/config.json:preview`), converting BGR→YUV420 once before FFmpeg x264. Both listeners fan out the same fragments; demand leases are per camera and per listener with a 2.5s grace period. When the inside detector reports unusable light, viewers release that preview until light returns or someone selects **View live**. Outside firmware compensation keeps its feed active. Dark, noisy frames get spatial noise reduction in the encoder’s private I420 buffer only. Detection and recordings keep the original pixels. Returning from 960x540 to 640x360 reused detector-prepared frames and reduced media CPU ([resolution comparison](../../jetson/receipts/dashboard-resolution-comparison-20261030.json)).
- **Browser player**: Fetch/`ReadableStream` → `MediaSource` (or Safari `ManagedMediaSource` with remote playback disabled; still needs physical iPhone verification). Half-second keyframe fragments; keeps only the newest pending fragment; reconnects after 5s without a frame (10s stalled GET timeout) and clears ready state on MediaSource release. Both listeners must allow `media-src 'self' blob:` in CSP.
- **Tab return**: polling skips hidden tabs. A 900 ms grace period avoids restarting live decoders for a quick switch. Longer absences release streams and require a fresh status response before showing saved media again. No camera snapshots are persisted. A 401 clears pending and prefetched reads and exits the viewer.
- **Timing**: live A/B cameras arrive independently (not synchronized). Source age is computed on Jetson before sending; never subtract Jetson monotonic timestamps from browser clocks. Outside low-light firmware state is projected as one Boolean (no camera controls exposed to shared viewers).
- **Physical LCD stream**: `smartcampus-media.service` captures the full X11 `:0` surface (native 600x1024 rotated, JPEG quality 85, 4 FPS) on demand via Pillow ([LCD evidence](../../jetson/receipts/lcd-stream-20261005.json), [popup probe](../../jetson/receipts/lcd-full-display-stream-20261020.json); [MSS/XShm rejected](../../jetson/receipts/lcd-xshm-rejected-20261018.json)). Drawn into one persistent canvas (no blank frame swaps). Verifies X11 scanout only, not post-scanout DP/cable/panel faults. LCD popup exposes one flat control row (`On/Off`, `Auto`, `Daytime`, close) via `/api/v1/display` and never wakes the screen on open.
- **Bandwidth & fanout**: 1,800 kbps is an encoder ceiling (~3.6 Mbps per viewer for both cameras). Keep 30 FPS and one rendition unless measured public-viewer load justifies changing it. Note: Chrome's network-emulation toggle does not throttle already-open Fetch streams.

## Live overlays & Health semantics

- **Overlays**: operator live switches change the Jetson preview for all viewers (buttons show pending intent immediately, but only reported state counts as confirmed); recording-viewer overlays are local per viewer. Diagnostics (off after engine restart) shows admitted detector count, active/lost IDs, and 2 recent transitions (12s, bounded caches expire after 15 frames) without rerunning models. Operator diagnostics and shared live viewing are mutually exclusive so debug IDs never leak to shared viewers. Saved review boxes use the same 2px non-antialiased stroke as live preview.
- **Health metrics**:
  - Host resources are sampled at most once per second on demand and shared across viewers; CPU requires two consecutive readable counters from the same interval (missing counter clears history → unknown, never zero).
  - No observations means `count=0, duration=null` (distinct from a measured zero).
  - Pose counts only real model calls (idle camera updates do not dilute mean/percentiles).
  - Camera resize/pad (CPU), YOLO tensor upload/conversion (GPU), and camera `read_ms` (includes sensor wait) overlap. Never sum them as one cycle.
  - CPU and GPU dials average available samples over the last 12 seconds when host timestamps are provided. Duplicate samples are ignored. Without timestamps, the current readings are shown. Missing values are not counted as zero.
  - Health flags unknown and offline services separately. The storage gauge shows the share of **free** space above the reserve target, not disk utilization. Recording capacity is `max(0, free - reserve)` when both are known. Only the operator sees total and used space.

## Data available to clients

| Data | Owner and endpoint | Meaning and limits |
| --- | --- | --- |
| Live cameras | `/api/v1/stream/{slot}` (H.264/fMP4) | Source identity/freshness; independent arrival is not synchronization. |
| Live state | `/api/v1/status` | Rates, tracks, recognition/PAD, exposure, model/queue health; latest state only. |
| Current presence | `status.presence` | The engine counts usable inside tracks, never daily entries minus exits. The authenticated shared projection includes only count, availability, a stale flag, and the last indoor detection rounded to a minute (Unix seconds). No live identities, track metadata or monotonic clocks. Missing counts are null, not zero. |
| Named attendance | `/api/v1/attendance?date=...`, `/api/v1/recordings/locate?at=...` | Confirmed named Passage crossings (journal + recording recovery); sightings remain openable supporting evidence. |
| Attendance history | `/api/v1/attendance/history?start=YYYY-MM-DD&end=YYYY-MM-DD` | Inclusive range up to 366 days. One row per identity and campus day. Shared reports use journal names only. |
| Month calendars | `/api/v1/attendance/calendar?month=...`, `/api/v1/recordings/calendar` | Distinct named-crossing students per day; unioned saved coverage seconds (no double-counting overlapping classes). |
| Unnamed attendance | `/api/v1/attendance/unnamed?date=...` | Unresolved confirmed Passage crossings deduplicated by event ID (not generic unknown tracks). |
| Saved footage | `/api/v1/recordings?date=...&include_days=false&view=review`, `/api/v1/recordings/{session}/frame/{slot}?at=...` | Paginated 24-session catalog + on-demand MP4 decode/overlay/JPEG (<=640px, JPEG 70, source-indexed timing). |
| Profiles | `/api/v1/face-gallery/review` | `frozen-v5` persisted `half:*` naming + operator review groups (private listener only; revision-short-circuited). |
| Room | `/api/v1/room` | Relay readback, AC virtual state, door/automation policy. |
| Health & telemetry | Bounded telemetry + service stats | Excludes identities/pixels; shared listener uses strict allowlist. |

The shared server rejects status documents older than 3 seconds and withholds the count if the inside frame itself is older than 3 seconds, stopped or unusable. A last detection is historical context, not evidence of current occupancy. The shared UI clears stalled readings after 4 seconds (one polling interval plus a 3-second response budget).

## Query costs

- Named, unnamed and monthly attendance readers use the recorder's completed evidence index, falling back to session discovery when it is absent. The shared listener coalesces the movement and unnamed reads. Operator warmup loads the same first 24-session review page as the player.
- Current-day attendance and recording queries share `RecordingLibrary`'s manifest cache ([manifest reuse receipt](../../jetson/receipts/dashboard-manifest-reuse-accepted-20261014.json): warm catalog 1.27s→0.48s). Live revisions do not invalidate unchanged manifests; 1-minute fingerprint rechecks bound external backfill staleness, and operator corrections invalidate immediately.
- Hovering over or focusing an Attendance date for 150 ms warms just its named and unnamed reads. Warm reads are single-use, in memory only, with at most four entries for four seconds. The viewer does not speculatively fetch footage.
- Attendance, both calendars and both profile views share one polling implementation. Each mounted query keeps its own bounded in-memory cache. Only the last accepted response for a key supplies its next revision; late responses from superseded requests cannot replace it.
- Shared API enforces GET/HEAD-only (except PIN unlock), safe projections, finite numeric telemetry, short coalescing caches, a 2-read historical-I/O budget, 24-session pages, and a bounded 1-worker saved-frame lane (max 8 queued jobs, HTTP 429 on overflow, deduplicated identical requests).

## Access, security, and Vercel distribution

### Two Vercel projects

Use two Vercel projects linked to the same Git repo (both pin Node 24 + pnpm via npm, keep **Include source files outside of the Root Directory in the Build Step** enabled for shared `backend/` workspace lockfile, and leave console Install/Build overrides disabled):

| Project | Root Directory | Behavior |
| --- | --- | --- |
| Enrollment | `ui/enrollment` | Builds React + Convex frontend (`dist`). Set only the public `VITE_CONVEX_URL`, never secrets. Building Vercel does not deploy Convex functions. |
| Public dashboard | `ui/dashboard` | Sends **307 redirects** to `https://jetsonorinnanosuper.tail8497ad.ts.net/` so streams, seeks, and SameSite cookies stay on one origin. Never proxy streams or pass `/share/<token>` URLs through Vercel. |

### Two Jetson authority listeners

- **Operator** (`smartcampus-remote.service`, Tailscale `:8765`): full routes; optional bearer token lives in browser `sessionStorage` only. Never expose `:8765` publicly.
- **Shared** (`smartcampus-shared.service`, `127.0.0.1:8766`): serves the same Vite build with `/api/v1/bootstrap` hiding unavailable tabs, enforced by omitting admin/control routes from the server route table. Point replaceable public HTTPS ingress (e.g., Tailscale Funnel) at `127.0.0.1:8766` only.
- **Shared auth**: unauthenticated visitors see only the PIN form (`/api/v1/status` returns 401). `smartcampus-share set-pin` stores a salted scrypt digest on Jetson; `/api/v1/share/unlock` issues a 12-hour `Secure, HttpOnly, SameSite=Strict` signed cookie (rate-limited: 5 attempts / 5 min per client + global cap). Rotating/revoking credentials closes already-open long-running streams on fragment revalidation. Legacy `smartcampus-share issue` links remain supported if enabled, but a 4-digit PIN is convenience access, not strong authentication.
- **Headers**: CSP (including `media-src 'self' blob:`), frame, referrer, content-type, CORP, and permissions headers; hashed Vite assets immutable, HTML revalidated, APIs/media `no-store`/`private`.

## Qualification receipts

- [Oct 30 deployed browser check](../../jetson/receipts/dashboard-browser-qualification-20261030.json): Chrome operator + isolated shared playback, 6 simultaneous camera decoders near 30 FPS + 4 FPS LCD, Funnel unauthenticated 401.
- [Oct 30 H.264 resolution comparison](../../jetson/receipts/dashboard-resolution-comparison-20261030.json): 640x360 selected over 960x540 (28.92/23.25 vs 27.89/21.73 busy/overload FPS; 51.1% vs 71.2% media CPU).
- [Oct 20 redesign qualification](../../jetson/receipts/dashboard-redesign-qualification-20261020.json): historical prior-JPEG stream reference.
- Open limits: physical iPhone/Android playback and thermal/battery behavior remain unverified (phone checks used 390x844 Chrome).
