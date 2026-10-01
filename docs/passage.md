# Passage

Passage answers one question from the two doorway cameras: **did a person cross, and in which direction?**

The production person stack already runs YOLO, full-frame pose, SFSORT and synchronized camera timing. Passage should consume that causal numeric stream. It must not become another vision stack, identity system or tracker.

## Product target

The desired end state is deliberately simple:

1. one causal neural network;
2. input is the sequence already produced by YOLO + pose + SFSORT + timing + camera role;
3. output is entry/exit crossing evidence over time;
4. small enough to run comfortably on the Jetson alongside the existing pipeline;
5. synthetic data trains the model;
6. real recordings evaluate it and reveal missing synthetic cases;
7. the real benchmark keeps growing as more retained footage is reviewed.

The model may use camera-local track IDs as temporary evidence handles. It must not match identity across cameras. Do not add ReID, a second tracker, new sensors, or a raw-pixel side model to repair Passage.

A benchmark passing does not make Passage "finished". The benchmark is a growing measurement set.

## One workflow

Use one front door:

```powershell
.\dev.ps1 validate passage --help
```

The active commands are intentionally limited to:

```text
status   show model/deployment/benchmark state
review   catalog and inspect retained recordings
video    prepare/manage whole-video review packages for video-capable agents
label    freeze one visual review into source-bound ground truth
bench    audit or score the reviewed-real benchmark
train    train the synthetic-only Passage model
```

Deployment stays with the existing hardware front door:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson alignment
.\dev.ps1 jetson passage-benchmark --help
```

Generated contact sheets, replay traces, reports and model experiments belong under `output/`. Canonical labels and the active real benchmark manifest belong under `pipeline/validation/ground_truth/`.

## Real-recording review

The recording archive is much larger than the benchmark. Do not watch it linearly.

There are now **two evidence transports over the same authoritative review state**:

- **image-only agents** use the existing adaptive timeline/sheet/refine harness;
- **video-capable agents** use the whole-video transport below, then write decisions with the exact same `passage-review label|apply|freeze` commands.

Do not fork truth or review state by model capability. A session reviewed by a video-capable agent must remain resumable by an image-only agent and vice versa.

### Video-capable agents

For an agent that can inspect video directly, keep the workflow simple: claim with the normal planner, pull one compact paired overview, let the agent watch it with its normal media/file tool, and let the **agent decide** whether any interval needs another look, what interval to inspect, and what temporal density is useful. Then write decisions through the normal review API.

```powershell
.\dev.ps1 jetson passage-review day --date 2026-09-30
.\dev.ps1 jetson passage-video prepare --session <session-id> --selection-integrity candidate_blind_navigation
```

The second command renders a single H.264 MP4 with **INSIDE on the left and OUTSIDE on the right**, preserving the saved video frame rate while capping each camera at **480 px wide by default**. It writes `review.mp4` plus a small `package.json` under `output/passage/video_reviews/<session-id>/`. The package binds both source MP4 SHA-256 hashes, records pair-skew/source-timing diagnostics, and contains no Passage candidate output. The Jetson transport directory is deleted immediately after the package is pulled; the recording archive and authoritative `output/passage/reviews/<session-id>` state are untouched.

This is intentionally analogous to Google's agentic-video pattern, but it does **not** require Gemini API integration. Google's current Gemini video documentation says normal static video processing samples about **1 FPS**, while agentic processing dynamically navigates the timeline and adjusts frame rate/resolution around relevant segments. Antigravity's `view_file(review.mp4)` path was verified as the native media-ingestion step through CLI `stream-json` traces. Treat `review.mp4` as a fast **overview**, not guaranteed every-frame proof.

If a possible crossing, false transfer or doorway disappearance could change interpretation between one-second samples, refine that short window before deciding:

```powershell
.\dev.ps1 validate passage video refine `
  --package output/passage/video_reviews/<session-id> `
  --start 204 --end 207 --inspection-fps 8
```

`refine` does not make an image sheet. It samples the selected overview interval at the requested inspection rate and spaces those unique source frames one second apart in a normal MP4. A media reader that samples about one frame/second therefore sees roughly 8 original temporal samples/second when `--inspection-fps 8` is used. **Eight is a measured default, not a rule.** The agent may choose any supported rate from **2 to 30 FPS**, use no refinement at all, refine more than one genuinely ambiguous window, or switch to the image/native-frame harness when that is the better proof. Keep each source window focused: the harness refuses refinements whose slowed output would exceed two minutes. The goal is enough evidence for a conservative decision, not mechanically maximizing FPS.

When the reviewer quotes a timestamp from the slowed refinement, map that clock too:

```powershell
.\dev.ps1 validate passage video map-refine-time `
  --refinement output/passage/video_reviews/<session-id>/refinements/<refine>.mp4 `
  --refine-time 10 --refine-end 14
```

Measured Antigravity/Gemini 3.8 Flash Medium runs support **480 px per camera as a strong default overview**, not a mandatory resolution. In final-schema checks, a two-crossing clip completed in **28.9 s / 30.4k input tokens** with 2/2 certified crossings found, and a pure hard-negative clip completed in **25.5 s / 29.8k tokens** with zero crossing violations. A longer crossing-plus-hard-negative clip completed in **46.3 s / 47.0k tokens** and found the correct event/negative, but its overview crossing interval was coarse. An 8 FPS refinement of the 0.2-second certified transfer completed in **31.0 s / 30.4k tokens** and reduced midpoint error from about **2.0 s to 0.25 s**. A 15 FPS refinement took slightly longer/more tokens and produced a less useful interval **on that case**. That result justifies the 8 FPS default; it does not ban 15 FPS or other rates when an agent judges them useful. Earlier full-width runs of similar material exceeded the 90-second headless timeout with much higher token use. Use measured defaults to start cheaply, then let the reviewer choose the evidence it needs.

The harness can print the concise agent operating prompt directly:

```powershell
.\dev.ps1 validate passage video prompt
```

That prompt intentionally describes the available evidence/tools and conservative truth rules without prescribing a fixed sequence of refinements. The model owns the review strategy inside those safety/provenance boundaries.

The paired transport is also much smaller than pulling both source videos. On a measured five-minute 15 FPS Campus recording, the two source MP4s were **13.66 MiB** total and the default CRF-24 side-by-side package was **2.16 MiB**, about **6.3x smaller**, while retaining the full encoded 15 FPS motion sequence. Do not lower quality further just to save bytes unless a real transfer measurement shows it is necessary.

For coding agents such as Antigravity, do not place truth, package metadata or old answers beside the review MP4 before the visual decision. Use an isolated workspace when practical:

```powershell
.\dev.ps1 validate passage video stage `
  --package output/passage/video_reviews/<session-id> `
  --workspace output/passage/video_workspaces/<session-id>
```

`stage` exposes only `review.mp4`; package/provenance metadata remain outside the agent-visible workspace until after the visual decision. This prevents a smart coding agent from accidentally "reviewing" metadata or a previous answer instead of pixels.

For the video-native path, **`review.mp4` player seconds are the Passage label clock**. Recorder source timing remains audit metadata only. `map-time` is therefore a validator/bounds check, not a second clock conversion:

```powershell
.\dev.ps1 validate passage video map-time `
  --package output/passage/video_reviews/<session-id> `
  --video-time 120.0 --video-end 121.0
```

The command returns the same player/session seconds plus the nearest encoded frame and pair-skew diagnostics. Only slowed refinement clips have a different player clock; convert those with `map-refine-time` before labeling.

The local video packages are a **disposable cache**, not evidence authority. Keep storage bounded with:

```powershell
.\dev.ps1 validate passage video inventory --root output/passage/video_reviews
.\dev.ps1 validate passage video clean --root output/passage/video_reviews --max-age-hours 48 --max-total-gb 4 --dry-run
.\dev.ps1 validate passage video clean --root output/passage/video_reviews --max-age-hours 48 --max-total-gb 4
```

`clean` deletes only directories carrying the explicit `passage_video_native_review_package` + `disposable_review_cache` marker. It never deletes the Jetson recording archive, canonical truth, or authoritative review state.

### Image-only agents

For image-only models, the normal workflow remains `day`, `inspect`, and `label`. For high-throughput image review, prefer **batched first looks** so SSH/SCP setup is amortized across several independent sessions:

```powershell
.\dev.ps1 jetson passage-review batch --date 2026-09-22 --count 4 --frames 8
```

One batch claims distinct sessions, renders their normal first-look timelines in one Jetson process, builds a compact mosaic for batch triage, and mirrors one **lean transport bundle** under `output/passage/jetson_review_batches/<batch-id>`. Only review/index state plus agent-visible images are copied into that disposable bundle; large internal evidence JSON remains beside the archive on the Jetson. The normal per-session `output/passage/reviews/<session-id>` directories remain authoritative. The measured default is **four sessions with four bounded workers**: live Sep-22 four-session batches ranged from about **5.6 s** for ~14 MiB of source work to **8.6 s** for ~72 MiB, versus about 2.9 s for one first look through the old one-at-a-time remote loop. A fresh eight-session Sep-23 batch took about **14.1 s** and produced two mosaic pages; larger batches increased latency and visual load without a useful interactive advantage. Four is therefore the default sweet spot.

First-look timelines also report a conservative pixel-only `possible_low_texture_occlusion:<camera>` quality flag when at least 80% of sampled frames have very little structure/contrast. This exists only to save review time on cases such as a lens being physically covered: it may justify **skipping dense refinement or leaving the interval UNKNOWN**, but it must never create `no_crossing` truth or suppress visual inspection by itself. A real Sep-22 covered inside camera measured 100% low-texture with p05-p95 range ~6, while a dim-but-usable classroom measured ~123 and was not flagged.

First-look batching also has a default **96 MiB source-work budget** for fresh Passage-selected breadth-first work. Candidate video sizes are checked before leases are acquired; sessions that would push the batch over the budget are skipped for that batch and remain available to other agents. A single candidate larger than the whole budget is **deferred while smaller fresh sessions can fill the batch**, instead of monopolizing the first slot. If nothing smaller can be packed, the highest-ranked oversized candidate is still rendered as an explicit singleton fallback, so large sessions cannot starve forever. Once a homogeneous batch is in the `review_started` cleanup tier, the effective budget automatically doubles to **192 MiB**. Candidate-blind no-Passage breadth-first batches use **384 MiB** when the caller keeps the default budget; those recordings are often longer, and a live Sep-22 check filled 4/4 blind slots in about 10 seconds instead of letting one roughly 95 MiB recording force a singleton. An explicit `--max-source-mb` remains an explicit override. Batch stdout reports the base/effective budgets, packing/underfill counters, elapsed render time and staged transport bytes so future tuning is measured rather than guessed.

Each first-look batch is also **homogeneous in provenance and review tier**. Once the first selected candidate establishes `selection_integrity`, candidates from another selection regime are skipped rather than mixed into the same transport/review batch. A session that already has meaningful review state under a different provenance is also skipped **before a lease is taken**, instead of failing later during render and wasting a batch slot. Likewise, a batch that starts from `unreviewed` work does not backfill remaining slots with `review_started` cleanup just because those sessions are smaller and fit the byte budget; partially reviewed work waits for its own later batch. In particular, Passage-selected audit windows and candidate-blind discovery work cannot silently share one batch receipt. The skipped provenance/review-status counts are surfaced in stdout so filtering is visible rather than implicit.

After inspecting a first-look batch locally, escalate only the ambiguous subset in one remote call instead of one session at a time:

```powershell
.\dev.ps1 jetson passage-review refine --batch <batch-id> --fps 8 --frames 64 --sessions <id1>,<id2>
```

`refine` inherits and renews the source batch leases, renders the selected dense sheets concurrently (four workers by default), and mirrors one new refinement bundle. Unknown session IDs fail loudly instead of producing an empty success. Dense/native visual indexes are bounded to **four sheet pages per overview image**; short refinements retain the familiar `dense_overview_<session-id>.jpg`, while long native runs produce numbered overview chunks. This avoids turning 20+ native pages into one unreadably tall image while preserving every original sheet page for exact timing checks. Open individual pages only around a transition that needs tighter timing. Dense pages stay JPEG because a WebP experiment cut transfer bytes substantially but increased Jetson encode latency enough to make the end-to-end refine slower; the lean transport bundle was the better optimization. Refinement receipts include sheet-page count, render seconds and staged bytes.

After visually reviewing exact intervals, write several decisions in one round trip instead of one SSH call per label. The local JSON may be an array or `{ "decisions": [...] }`. For a legacy empty review whose evidence packet predates review-level provenance, the object form may also carry `"selection_integrity": "candidate_blind_navigation"` or `"passage_output_selected_audit"`; `apply` records it only before any findings, reviewed intervals, deferrals, or retractions exist and refuses later provenance changes. A normal truth decision contains `session_id`, `truth`, `start_seconds`, `end_seconds`, optional `case_id`/`notes`, and optional `camera_role`. When a window has genuinely been inspected but remains unresolved, use `action: "defer"` with the same interval plus `reason` (`ambiguous`, `camera_occluded`, `insufficient_evidence`, `needs_native`, `source_unavailable`, or `other`) instead of inventing truth. If later review shows an existing finding was wrong, use `action: "retract"` with its `case_id` and a `reason`; the finding is removed from active truth, its original content is retained in `retractions`, and reviewed coverage is rebuilt from the remaining active findings:

```powershell
.\dev.ps1 jetson passage-review label-batch --batch <batch-id> --decisions decisions.json
```

`label-batch` uses the existing idempotent per-session label writer and the same authoritative `review.json` for non-truth deferrals and audited retractions. Deferred spans are stored under `deferred_intervals`; they are **not** added to `findings` or `reviewed_intervals`, never promote as benchmark truth, and never imply `no_crossing`. Retractions stay in `retractions` for audit but are ignored by queue de-duplication and promotion. Successful labels/deferrals/retractions release only their own source-batch lease and are mirrored back in one receipt bundle. A failed session remains claimed for correction rather than silently losing work. When a batch is intentionally abandoned or all useful cases have been handled, release any remaining leases without deleting review state: `.\dev.ps1 jetson passage-review release --batch <batch-id>`.

The normal `day`/`batch` sweep skips Passage emissions inside deferred spans so ambiguous or camera-occluded windows do not cycle forever through the low-hanging-fruit pass. The day summary reports `deferred_interval_count` and `deferred_passage_event_count` separately from reviewed truth. Use `--include-deferred` on `day` or `batch` for an explicit later cleanup/native pass; the defer records remain visible in the summary even when included again.

If several first looks need the same dense escalation, refine the batch instead of issuing one remote inspect per session:

```powershell
.\dev.ps1 jetson passage-review refine --batch <batch-id> --fps 8 --frames 64
```

Use `--sessions id1,id2` to refine only ambiguous members. This reuses the original selected ranges and provenance, keeps the same per-session review state/leases, and mirrors the dense sheets in one transfer. At equal candidate priority, `day` prefers **fresh unreviewed sessions before `review_started` sessions**, so a breadth-first daily sweep does not keep looping on partially reviewed clips; unfinished windows remain available for a later cleanup pass. Do **not** use dense refinement as an automatic truth step: pixels still decide the label. Native saved FPS remains a targeted per-session proof step for the few intervals still ambiguous or for explicit every-saved-frame certification.

Review packets keep a stat-validated SHA-256 cache beside each review to avoid re-reading large immutable MP4s on every timeline→refine→native revisit. The cache is keyed by resolved path, byte size, and nanosecond mtime and is invalidated when those stats change. This cache is **not** accepted as final benchmark provenance: `freeze` recomputes source fingerprints and hashes the actual videos again. On a measured 63 MiB session, the same review revisit fell from about 6.8 s when populating the hash cache to about 1.9 s on a cache hit, including SSH and evidence mirroring.

The retained production archive lives on the Jetson. **Do not mirror whole recording sessions to the workstation by default.** Run inventory, sidecar triage and video rendering beside the archive, then mirror only the generated evidence packet. This keeps latency predictable even when one retained MP4 is unexpectedly large. The normal archive workflow is:

```powershell
.\dev.ps1 jetson passage-review day --date 2026-09-22
.\dev.ps1 jetson passage-review inspect --session <session-id> --from <start> --to <end>
.\dev.ps1 jetson passage-review label --session <session-id> --truth entry --start <start> --end <end>
```

When source retention has already removed a day's recordings, audit completion from canonical review state instead of trusting source-backed `day --peek` counts: `.\dev.ps1 jetson passage-review audit --date YYYY-MM-DD`. The audit ignores scratch directories, cleans expired claims, and reports zero-state canonical reviews, active deferrals, active claims, unresolved missing provenance, and invalid review JSON. Legacy review copies already represented in the canonical benchmark are reported separately, while benchmark audit remains the provenance authority for their frozen truth. A day is review-state complete only when the unresolved sets are empty; this does not imply that unknown spans became negative truth.

`passage-review` sends the current local harness source over SSH without deploying or restarting services. The Jetson keeps the authoritative generated review state at `output/passage/reviews/<session-id>`, so another agent can resume without redoing reviewed work. Remote `day` also takes a short **session-level lease** on the returned work item; simultaneous agents therefore receive different recording sessions and cannot race on the same `review.json`. A lease also writes an expiring marker beside the source recording, allowing recorder retention to protect a clip while it is actively being reviewed; renewal extends the same deadline and release/expiry removes the protection, so review cannot pin archive footage indefinitely. Use `day --peek` for a read-only inventory that does not reserve work. Inventory reports distinguish total pending work from work currently available after active leases. Batched/refined workstation mirrors **merge interval-keyed evidence** into the existing session mirror instead of deleting earlier evidence, while newer same-path state such as `review.json` still overwrites the old copy. Single-session `inspect` uses the same idea but stages only the newly rendered packet plus current state before transfer, so an old native review tree is not downloaded again on every refinement. State-only actions such as `label`, `retract`, `resolve-defer`, and `apply` mirror only `review.json`. Full-directory mirroring is reserved for explicit `sync` and freeze workflows. This matters when raw source later expires and keeps transfer cost proportional to new work rather than review history. The wrapper also reports transfer MiB and seconds. The day planner receives the local canonical benchmark SHA-256 and fails closed if the Jetson benchmark manifest has drifted, rather than silently re-offering already-certified work.

Carry `next_action.selection_integrity` from `day` into `inspect --selection-integrity ...` when the queue used candidate output for selection. In particular, Passage-fired audit windows must remain `passage_output_selected_audit`; they must never be rewritten as candidate-blind truth. For sessions where one visual packet yields multiple reviewed findings, use `label --keep-claim` on intermediate findings and let the final label release the session lease.

The measured transport pattern on retained footage is intentionally evidence-first: an 8-moment first-look timeline is typically a few hundred KiB, while complete recording sessions varied from about 6 MiB to 116 MiB. A 116 MiB no-Passage session was triaged in place into three four-second windows and mirrored as about 1.35 MiB of evidence instead of transferring the raw recording. Dense refinement is deliberately selective: inspect the sparse batch first, then request 8 FPS/native evidence only for unresolved sessions. Pull raw MP4 only for an explicit exceptional investigation or later reproducible benchmark materialization.

Do not materialize source video or run the installed-person-stack replay after every visual decision. Review and freeze several sessions first; then promote only the useful/diverse benchmark candidates at a checkpoint. Source pulling and replay are reproducibility/bookkeeping work for benchmark inclusion, not part of the latency-sensitive review loop. Passage-selected audit cases stay diagnostic/non-aggregate unless a separate candidate-blind review supports aggregate use.

When reviewed truth is ready for benchmark promotion, keep provisional review separate from frozen truth. The expert remote step re-hashes the source videos on the Jetson before producing the source-bound candidate:

```powershell
.\dev.ps1 jetson passage-review freeze --session <session-id>
```

The frozen candidate is mirrored as `output/passage/jetson_reviews/<session-id>/frozen_truth.json`; adding it to the canonical benchmark remains an explicit reviewed-data change. `freeze` is not part of the normal first-look loop.

For recordings already materialized locally, the same harness remains available directly. Start with one day; the default local archive root is `output/automatic_recordings`:

```powershell
.\dev.ps1 validate passage review day --date 2026-09-22
```

`day` is intentionally cheap. It reads recorder manifests, skips already-certified work, skips already-reviewed Passage events inside partially reviewed sessions, merges nearby Passage emissions into short review windows, and returns the next useful action. A tight reviewed **crossing** interval gets a **0.75 s queue-only de-duplication margin only when Passage direction matches the reviewed crossing direction**, because recorder/candidate timestamps can lead or lag the visually frozen interval by several decoded frames. Nearby opposite-direction emissions remain reviewable. If either side lacks direction, the conservative fallback remains 0.25 s. No margin is ever applied to `no_crossing` findings, and none of these queue rules expand certified truth; they only prevent the same reviewed crossing from being offered again. Passage-fired windows are an audit queue, not candidate-blind benchmark discovery. Person-active recordings with no Passage event remain in the inventory for false-negative search. Use `day --deep` only when it is worth streaming safe YOLO/pose/SFSORT sidecars. Deep navigation plans are cached under generated `output/` state and reused while the sidecar size/mtime signature is unchanged; this cache never replaces exact-SHA source binding for truth.

Then inspect the suggested session/window:

```powershell
.\dev.ps1 validate passage review inspect `
  --session <recording-session>
```

Blind `inspect` may use candidate-independent YOLO/pose/SFSORT/timing metadata to find useful spans, but it never reads Passage or identity output. Whole active/no-event recordings are reduced to a small set of visual windows first. The default visual is an **aligned camera timeline**: chronological timestamps run left-to-right, with OUTSIDE and INSIDE rows aligned at each time. Four timestamps are shown across each block, so the first eight moments fit in one roughly landscape image without shrinking the person into dozens of tiny tiles. This has been clearer and faster for the agent than either a generic contact-sheet grid or a motion trail on clean entry/exit and same-side negative examples.

The tested visual policy is:

- **timeline / auto** - first look. Target about 3 visual samples/second, clamped to 6-12 moments, with 8 as the normal focused default. Best for clean single-person transfer, same-side behavior and deciding whether deeper review is worth the image budget;
- **sheet** - dense chronology when body state, occlusion or multiple people make the timeline ambiguous. Pages default to at most 8 paired timestamps. In reviewed examples, 8-12 timestamps/page was the useful range; larger pages made people unnecessarily small;
- **trail** - optional motion-localization diagnostic. It is useful for "where did motion occur?", but long/large-person trails smear actions together and it is not final truth evidence. In local real-clip tests it was also several times slower to render than the aligned timeline;
- **meta** - zero-pixel expert drill-down into the same navigation metadata the harness uses. In blind mode it exposes safe YOLO/pose/SFSORT/timing summaries plus explicit recording/detector availability and dark-gate luma diagnostics. An unavailable sample is an observation gap: the harness does not turn it into a track loss/birth, hard-negative candidate, or `no_crossing` cue. Use `--meta-bin 0.25` or `0.1` for finer temporal detail. With a bounded `--from/--to` range, `--full` also includes up to 64 sanitized per-sample rows with bbox/pose/track/timing fields; Passage and identity fields stay hidden.

Focused cadence should escalate rather than start dense. Around **2 FPS is too sparse for reliable direction** on short crossings. **4-6 FPS** is a good normal focused view, **8 FPS** is the ambiguity escalation, and **native saved FPS** is the final every-saved-frame proof mode. `--fps native` means native; it is not silently reduced to the `--frames` budget. Native pages are presentation chunks only. Explicit focused ranges use range/cadence-specific evidence directories so tightening one subspan no longer overwrites a different focused review from the same session.

The main expert controls stay on the same command: `--from/--to` (aliases for `--start/--end`), `--fps <number>|native`, `--frames`, `--camera inside|outside|both`, `--view auto|timeline|sheet|trail|both|meta`, `--camera-width`, grid columns and explicit mixed `--segments`. A segment recipe may also use `"fps": "native"`. Generated/rendered frames are not called reviewed until the reviewer actually inspects them.

The bottom edge of a person box is only a camera-proximity cue: sustained bottom-edge contact raises priority, verified person boxes that stay far from the edge can lower priority, and missing/filtered person boxes remain unknown. None of those metadata cues decide crossing truth. Camera-close people who do not cross are valuable hard negatives after pixel review.

After inspecting pixels, record the decision without editing JSON by hand:

```powershell
.\dev.ps1 validate passage review label `
  --review output/passage/reviews/<session-id>/review.json `
  --truth entry `
  --start 4.0 `
  --end 5.2 `
  --notes "visible outside-to-inside transfer"
```

`--truth` is `entry`, `exit`, or `no_crossing`. The command is idempotent, records the reviewed interval and evidence provenance, and lets the day inventory avoid duplicate work later.

For a benchmark-quality label, review both cameras and record only what was actually inspected. Then freeze it:

```powershell
.\dev.ps1 validate passage label `
  --review output/passage/reviews/<session-id>/review.json `
  --output pipeline/validation/ground_truth/passage_<session-id>_blind.json
```

A ground-truth file contains source video SHA-256 hashes, FPS/frame counts, review provenance, explicit crossing windows and explicit hard-negative intervals. Unreviewed time is **unknown**, not automatically negative.

When practical, use `--mode blind` and freeze truth before opening the candidate Passage output. A window selected because deployed Passage fired is explicitly marked as Passage-selected audit evidence, not candidate-blind selection. Candidate metadata may be used later for failure diagnosis, never to rewrite truth around the model.

## Canonical real benchmark

There is exactly one active real benchmark manifest:

`pipeline/validation/ground_truth/passage_current_real_benchmark.json`

Audit it without loading a model:

```powershell
.\dev.ps1 validate passage bench --audit
```

The audit validates the manifest, ground-truth schema, source video hashes, review provenance and replay-source hash binding. It also reports what the benchmark actually contains. Aggregate sessions must additionally have candidate output confirmed hidden before truth, candidate-blind selection provenance (explicitly recorded or preserved by a legacy `blind_review` record), and at least 10 FPS source evidence. Candidate-seen, nonblind-selected, legacy-unknown, and lower-rate material may remain in the manifest for diagnosis but must be `aggregate_metrics: false`.

For a label-centered pixel challenge of the frozen benchmark itself, use:

```powershell
.\dev.ps1 validate video audit-benchmark-labels --output-dir output/passage/benchmark_label_audit
```

This command renders synchronized inside/outside pixels around every frozen crossing and hard-negative interval without opening Passage candidate output. It is a **re-audit surface**, not new candidate-blind discovery: the windows are selected from already-frozen truth so an agent can challenge existing labels quickly. Missing source material remains in the inventory as `source_unavailable` instead of silently disappearing.

Current inventory after the October 2 quality re-audit:

| Item | Count |
| --- | ---: |
| sessions | 48 |
| aggregate sessions | 40 |
| labelled crossing events, all | 36 |
| labelled crossing events in aggregate metrics | 23 |
| reviewed hard-negative intervals, all | 59 |
| reviewed hard-negative intervals in aggregate metrics | 45 |
| video-agent reviewed sessions | 42 |
| older reviews whose reviewer identity was not recorded | 6 |

All 48 current benchmark sessions have frozen source hashes and all 48 replay traces bind back to those hashes. Source recordings are currently materialized for 47/48 sessions; the old July legacy source is no longer materialized locally. The October 2 label-centered re-audit accounted for all **95 frozen labelled intervals**: 87 intervals across those 47 source-ready sessions were re-rendered into 54 compact synchronized audit pages and visually challenged, with no obvious crossing/direction contradiction or hard-negative transfer found. The remaining eight frozen intervals belong to the source-unavailable July legacy session, which is diagnostic-only. This re-audit is a consistency challenge on top of the original dense/native visual reviews; it does not turn sparse challenge pages into new no-crossing truth.

The current aggregate set contains **28 explicitly provenance-tagged candidate-hidden sessions** and **12 older candidate-hidden `blind_review` sessions**. The latter retain older-format provenance but explicitly record candidate output as unopened and a blind review path/tag; they remain aggregate-eligible without inventing retroactive `selection_integrity`. The benchmark audit currently reports no quality-contract failures, provenance errors or source/replay hash errors.

Eight sessions are intentionally non-aggregate. The legacy four-crossing session remains diagnostic because candidate blinding was not recorded; the Sep-26 post-hoc exit remains diagnostic because candidate output was already seen; and the Sep-26 `20260926_120949_d2392550`, Sep-29 `20260929_134622_30e4d0cd`, and October 1 `20261001_072441_0b491fda` sources are below the aggregate source-rate floor. The crowded Sep-29 multi-crossing session remains diagnostic because candidate metadata was seen during its earlier review, and the Sep-22 live-audit session remains diagnostic because deployed Passage output selected its review window before truth. The Sep-18 `20260918_141559_90d3b065` truth is visually valid, but its own provenance states that a historical Passage-event count selected the session for review, so it is diagnostic rather than candidate-blind aggregate evidence. All eight remain useful for diagnosis without affecting aggregate metrics.

The current development reference, `scene-crossing-p043-dense-crowd-mixed-cadence.pt`, reports **19 TP / 2 FP / 4 FN** on the 23 quality-eligible aggregate truth events, with no wrong-direction or duplicate event. That is **0.905 reviewed-coverage precision, 0.826 recall and 0.864 F1**. The four false negatives are the Sep-25 small-group exit (`20260925_151035_8665c90a`), the second exit in the Sep-25 sequential-exit session (`20260925_114149_dd541aaa`), the candidate-blind Sep-30 crowded exit (`20260930_085835_5de6c168`), and the October 1 simultaneous-people entry (`20261001_073012_609c24ff`). The Sep-30 miss is especially useful because its reviewed hard-negative immediately before the crossing contains multiple people without a transfer; P043 stays quiet there, then peaks only around **0.413** on the true exit against its **0.45** event threshold. Do not tune that threshold from real data. The two reviewed false positives are `20260923_083353_8a514ddc` and `20260923_071725_e6362a98`. The candidate-blind Sep-30 two-exit sequence (`20260930_095735_ab7965ce`) is detected cleanly at 2 TP / 0 FP / 0 FN despite another person already being outside. The October 1 false-transfer hard negative (`20261001_090435_bb92036c`) remains especially informative: its P043 neural entry peak reaches **0.622** against the **0.45** threshold, yet runtime support suppresses the event. These real recordings remain evaluation-only; no reviewed real labels entered training, epoch selection, decoder selection or thresholds.

The benchmark should still grow substantially. The important next dataset task is to review more dates/hours from the retained archive, especially clean low-crowd positives, entry/exit balance, crowded multi-person cases, simultaneous distinct people across cameras, near-door same-side behavior, tracker churn, partial-body/occlusion, and lighting/timing gaps.

## Benchmark validity contract

A real benchmark entry is valid only when:

- crossing/no-crossing truth came from visual review of the actual two-camera pixels;
- the ground truth binds to source video SHA-256 hashes;
- only explicitly reviewed spans are scored;
- entry/exit direction is explicitly labelled for crossings;
- replay bytes are bound back to the same source hashes;
- low-rate or otherwise non-production-equivalent evidence is marked diagnostic instead of silently aggregated;
- real labels are not used to fit model weights, calibration or thresholds.

Generated replay traces are caches, not truth. If a trace disappears, regenerate it from the source recording. If source bytes change, the benchmark must fail closed.

## Training boundary

Training, fine-tuning and parameter/threshold calibration are synthetic-only.

Real recordings have three jobs:

1. measure generalization;
2. expose a concrete failure;
3. tell us what physical situation the synthetic generator is missing.

After a real failure is understood, reproduce the situation synthetically and change the synthetic curriculum/model. Do not train directly on the real benchmark or optimize a threshold until those real sessions pass.

No separate research-state authorization file is required. The guardrail is simpler: **real data never enters the optimizer**.

### Developer laptop performance profile

The main Windows development laptop currently has a Ryzen 5 7640HS (6C/12T),
about 15.2 GiB usable RAM, and an RTX 4060 Laptop GPU with 8 GiB VRAM. Passage
development should use the host resource policy in
`smartcampus.passage.training.resource_policy` rather than launching unconstrained
Python pools.

Measured October 1, 2026 settings for this host:

- synthetic generation: **2 process workers**, one compute thread per worker,
  chunksize 1, below-normal process priority;
- neural training: CUDA, deterministic float32, **batch size 16**;
- CUDA batches: pinned host memory plus non-blocking host-to-device transfers;
- only one heavy Passage `train` or `bench` command at a time.

A representative 28-world synthetic build took 20.6 s with the old worker setup,
and the tuned two-worker/single-thread setup completed the same-size representative
build in 16.3 s. Three or four workers were slower and drove system memory into the
94-97% range. On the current 130-example GPU throughput probe, pinned/non-blocking
batch-16 training improved from about 49.9k to 67.2k valid temporal steps/s. Batch
32 was no faster and batch 64 was substantially slower. TF32 was roughly 11% faster
in the isolated GPU loop, but is not the default because the total workflow is
CPU-generation dominated and preserving comparable deterministic float32 training
is more valuable than that small end-to-end gain.

The front door auto-selects the host worker count. Override only when needed with
`SMARTCAMPUS_PASSAGE_DATASET_WORKERS`; set it to `1` for a quieter low-CPU run.
Concurrent heavy jobs are rejected unless
`SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT=1` is set deliberately.

## Model input contract

The future single model may consume causal information already emitted by the production person stack:

- YOLO person bbox geometry and confidence;
- full-frame pose keypoints/confidence/missingness normalized to the person box;
- SFSORT camera-local track state, lifecycle and association diagnostics;
- bbox motion/history already available to the tracker/feature stream;
- frame timestamps, age/gaps and sampling cadence;
- camera role: inside or outside.

Input should be represented as a bounded sequence/set sequence. The architecture can change as needed, but the Jetson runtime must remain bounded/latest-only and must not wait for future observations.

The training target should ultimately let the neural model own the crossing decision rather than accumulating a growing pile of event-specific hand rules around it.

## Current reference versus production

The best validated development reference today is:

`output/passage/scene-crossing-p043-dense-crowd-mixed-cadence.pt`

P043 keeps the same compact continuous joint-scene architecture and anonymous camera-local person/track inputs as V46. Its weights were first fine-tuned on a synthetic dense-crowd curriculum and then on synthetic 15/20/30 FPS domain variation. The runtime keeps motion-qualified anonymous support around the neural logits. A confirmed event whose neural evidence time falls outside its later observed source-departure/destination-arrival support pair is timestamped at that pair's midpoint; evidence already inside the physical handoff interval is left unchanged. This conditional timing rule preserves P043's current **0.864 F1** quality-clean benchmark result while restoring the fresh two-entry qualification from 1/2 to 2/2.

This is an **interim reference**, not the desired final architecture, because crossing settlement still contains hand-coded logic outside the neural network.

October 1-2 architecture probes still do not justify replacing P043, but camera-local per-track temporalization is now the strongest neural direction rather than a rejected idea. The pilot uses local SFSORT IDs only to route recurrent state, never as numeric features or cross-camera identity. It exactly reproduces P043 at epoch 0 and improves an untouched 211-world synthetic holdout from **252 TP / 7 FP / 8 FN** to **255 / 6 / 5**. The previously recorded direct-neural real comparison (**20 TP / 8 FP / 3 FN** to **21 TP / 6 FP / 2 FN**) used the pre-October-2 aggregate boundary and is retained only as a historical experiment result, not as the current canonical benchmark score. It recovered the October 1 simultaneous-people entry, but still emitted too many reviewed false positives to replace the supported P043 runtime. Synthetic camera-wise counterfactual mixing provides a valid no-crossing failure family and reproduces crossing-like false scores without real labels, but counterfactual fine-tunes, live-only recurrence, live/lost partitioning, gated partitioning, anonymous all-pairs relational pooling, role-conditioned pooling, and synthetic-only decoder recalibration all traded away useful recall or failed their promotion gate. The higher-value next step is broader quality-eligible candidate-blind benchmark coverage before another architecture redesign; the next design should be driven by repeated real mechanisms rather than another suppressive residual around the same synthetic set.

P043 is now the shadow candidate in both root `config.json` and the live Jetson runtime. The live Jetson model SHA-256 (`92ebb90958fa36b263039b2a3f5fc910b27bbe8471f589dd04f0671064618ac9`) matches the validated development checkpoint exactly. A 98-world off-path Jetson runtime replay and the identical laptop seed produced the same five failure worlds and the same **122 TP / 1 FP / 4 FN**, one duplicate, zero wrong-direction result (**0.980 F1**). The Jetson core-service health check is passing with zero service restarts. This is still **shadow deployment**, not an authoritative Passage decision path. The older live checkout currently lacks `output/deploy/source_manifest.json`, so the normal deployment-alignment helper cannot yet attest the whole checkout even though the live Passage config/model bytes were verified directly.

Check this at any time:

```powershell
.\dev.ps1 validate passage status
```

## Current known limits

The Sep-18 short-gap entry has an observation-matched no-crossing counterexample under the present detector/pose/SFSORT/timing stream. That makes it an information-boundary example for the current observable set, not a useful real-data tuning target.

A separate Sep-29 long-gap exit is retained only as a 2 FPS diagnostic because the available saved context is not production-rate tracking evidence.

Neither case is a reason to stop expanding the benchmark.

## Housekeeping rules

Keep the active surface small:

- one Passage CLI;
- one active real benchmark manifest;
- one production config;
- one review/label format;
- one current model-training path.

Old experiment results belong in Git history or generated receipts, not in active state machines or duplicate benchmark manifests. Delete dead helpers when their useful behavior has moved into the active path.

Treat `output/passage/` as a working set, not a museum. Preserve source/replay roots referenced by the canonical benchmark, authoritative `reviews/` and `jetson_reviews/` state, and the current reference model/report. Synthetic dataset caches, temporary review transport batches, rejected checkpoints, probe scripts and old reports are disposable once their useful conclusion is captured in this document or Git history. Never apply that cleanup rule to the Jetson recording archive itself.

Before committing a Passage change, run the focused tests for the touched runtime/harness, `passage bench --audit`, and `git diff --check`. Before a deployment claim, also run the Jetson alignment/performance checks.
