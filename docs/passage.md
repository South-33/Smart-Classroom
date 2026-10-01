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

The normal agent workflow has three commands: `day`, `inspect`, and `label`. For high-throughput agent review, prefer **batched first looks** so SSH/SCP setup is amortized across several independent sessions:

```powershell
.\dev.ps1 jetson passage-review batch --date 2026-09-22 --count 4 --frames 8
```

One batch claims distinct sessions, renders their normal first-look timelines in one Jetson process, builds a compact mosaic for batch triage, and mirrors one **lean transport bundle** under `output/passage/jetson_review_batches/<batch-id>`. Only review/index state plus agent-visible images are copied into that disposable bundle; large internal evidence JSON remains beside the archive on the Jetson. The normal per-session `output/passage/reviews/<session-id>` directories remain authoritative. The measured default is **four sessions with four bounded workers**: live Sep-22 four-session batches ranged from about **5.6 s** for ~14 MiB of source work to **8.6 s** for ~72 MiB, versus about 2.9 s for one first look through the old one-at-a-time remote loop. A fresh eight-session Sep-23 batch took about **14.1 s** and produced two mosaic pages; larger batches increased latency and visual load without a useful interactive advantage. Four is therefore the default sweet spot.

First-look timelines also report a conservative pixel-only `possible_low_texture_occlusion:<camera>` quality flag when at least 80% of sampled frames have very little structure/contrast. This exists only to save review time on cases such as a lens being physically covered: it may justify **skipping dense refinement or leaving the interval UNKNOWN**, but it must never create `no_crossing` truth or suppress visual inspection by itself. A real Sep-22 covered inside camera measured 100% low-texture with p05-p95 range ~6, while a dim-but-usable classroom measured ~123 and was not flagged.

First-look batching also has a default **96 MiB source-work budget**. Candidate video sizes are checked before leases are acquired; sessions that would push the batch over the budget are skipped for that batch and remain available to other agents. A single candidate larger than the whole budget is **deferred while smaller fresh sessions can fill the batch**, instead of monopolizing the first slot. If nothing smaller can be packed, the highest-ranked oversized candidate is still rendered as an explicit singleton fallback, so large sessions cannot starve forever. This prevents a run of 100+ MiB clips from turning a breadth-first sweep into repeated one-session batches. Batch stdout distinguishes `oversized_source_candidate_count` (all oversized candidates encountered) from `skipped_oversized_source_candidate_count` (oversized candidates actually left out), reports whether an oversized singleton fallback was used, and exposes `source_budget_underfilled` / `source_budget_unfilled_slots` when the requested batch size could not be packed under the cap. On a live Sep-22 check the packer skipped two oversized candidates, still filled all four requested slots under the cap, and completed in about **5.7 s**.

Each first-look batch is also **homogeneous in provenance and review tier**. Once the first selected candidate establishes `selection_integrity`, candidates from another selection regime are skipped rather than mixed into the same transport/review batch. Likewise, a batch that starts from `unreviewed` work does not backfill remaining slots with `review_started` cleanup just because those sessions are smaller and fit the byte budget; partially reviewed work waits for its own later batch. In particular, Passage-selected audit windows and candidate-blind discovery work cannot silently share one batch receipt. The skipped provenance/review-status counts are surfaced in stdout so filtering is visible rather than implicit.

After inspecting a first-look batch locally, escalate only the ambiguous subset in one remote call instead of one session at a time:

```powershell
.\dev.ps1 jetson passage-review refine --batch <batch-id> --fps 8 --frames 64 --sessions <id1>,<id2>
```

`refine` inherits and renews the source batch leases, renders the selected dense sheets concurrently (four workers by default), and mirrors one new refinement bundle. Unknown session IDs fail loudly instead of producing an empty success. Each refined session also gets one uniquely named `dense_overview_<session-id>.jpg` made from the original sheet pages; this is a fast LLM visual index, not replacement evidence. Open an individual sheet page only when the overview shows a handoff that needs closer timing. Dense pages stay JPEG because a WebP experiment cut transfer bytes substantially but increased Jetson encode latency enough to make the end-to-end refine slower; the lean transport bundle was the better optimization.

After visually reviewing exact intervals, write several decisions in one round trip instead of one SSH call per label. The local JSON may be an array or `{ "decisions": [...] }`. A normal truth decision contains `session_id`, `truth`, `start_seconds`, `end_seconds`, optional `case_id`/`notes`, and optional `camera_role`. When a window has genuinely been inspected but remains unresolved, use `action: "defer"` with the same interval plus `reason` (`ambiguous`, `camera_occluded`, `insufficient_evidence`, `needs_native`, or `other`) instead of inventing truth:

```powershell
.\dev.ps1 jetson passage-review label-batch --batch <batch-id> --decisions decisions.json
```

`label-batch` uses the existing idempotent per-session label writer and the same authoritative `review.json` for non-truth deferrals. Deferred spans are stored under `deferred_intervals`; they are **not** added to `findings` or `reviewed_intervals`, never promote as benchmark truth, and never imply `no_crossing`. Successful labels/deferrals release only their own source-batch lease and are mirrored back in one receipt bundle. A failed session remains claimed for correction rather than silently losing work. When a batch is intentionally abandoned or all useful cases have been handled, release any remaining leases without deleting review state: `.\dev.ps1 jetson passage-review release --batch <batch-id>`.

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

`passage-review` sends the current local harness source over SSH without deploying or restarting services. The Jetson keeps the authoritative generated review state at `output/passage/reviews/<session-id>`, so another agent can resume without redoing reviewed work. Remote `day` also takes a short **session-level lease** on the returned work item; simultaneous agents therefore receive different recording sessions and cannot race on the same `review.json`. The lease expires automatically after 20 minutes if an agent disappears. Use `day --peek` for a read-only inventory that does not reserve work. Inventory reports distinguish total pending work from work currently available after active leases. After `inspect` or `label`, only that small review/evidence directory is mirrored to `output/passage/jetson_reviews/<session-id>` on the workstation. The day planner also receives the local canonical benchmark SHA-256 and fails closed if the Jetson benchmark manifest has drifted, rather than silently re-offering already-certified work.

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

Focused cadence should escalate rather than start dense. Around **2 FPS is too sparse for reliable direction** on short crossings. **4-6 FPS** is a good normal focused view, **8 FPS** is the ambiguity escalation, and **native saved FPS** is the final every-saved-frame proof mode. `--fps native` means native; it is not silently reduced to the `--frames` budget. Native pages are presentation chunks only.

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

The audit validates the manifest, ground-truth schema, source video hashes, review provenance and replay-source hash binding. It also reports what the benchmark actually contains.

Current inventory after the October 1 benchmark expansion:

| Item | Count |
| --- | ---: |
| sessions | 33 |
| aggregate sessions | 30 |
| labelled crossing events, all | 27 |
| labelled crossing events in aggregate metrics | 20 |
| reviewed hard-negative intervals, all | 50 |
| reviewed hard-negative intervals in aggregate metrics | 43 |
| video-agent reviewed sessions | 27 |
| older reviews whose reviewer identity was not recorded | 6 |

All 33 current benchmark sessions have frozen source hashes; the audit verifies all locally materialized source recordings and replay traces against those hashes. The benchmark audit currently reports no provenance errors or warnings.

Three sessions are intentionally non-aggregate. Two Sep-29 sessions are diagnostic-only because one has only 2 FPS saved context for pixel re-tracking and one crowded multi-crossing session had candidate metadata seen during earlier review. A Sep-22 live-audit session is also diagnostic-only because deployed Passage output selected its review window before truth. All remain visible for diagnosis without affecting aggregate metrics.

The latest expanded scoring run of `scene-crossing-v46-lost-tracklets.pt` on the 20 aggregate truth events reports **14 TP / 2 FP / 6 FN**, plus one wrong-direction candidate and four emitted events outside labelled coverage. The new Sep-25 additions include one correctly detected exit, one missed entry, and one clean simultaneous-distinct-people hard negative. This is evaluation evidence only; it is not a reason to fit the model to these real sessions.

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

`output/passage/scene-crossing-v46-lost-tracklets.pt`

It is a ~209k-parameter continuous joint-scene model using anonymous camera-local people/track history. P037 adds motion-qualified anonymous settlement around the V46 logits. P037 materially reduced the reproduced same-side pass-by false-positive family and removed the motivating Sep-28 real false positive without reducing the paired synthetic true positives.

This is an **interim reference**, not the desired final architecture, because crossing settlement still contains hand-coded logic outside the neural network.

Production deployment is a separate fact. At this cleanup point, root `config.json` still selects the older `retirement_residual` Passage candidate in shadow. Do not describe V46+P037 as deployed until `config.json`, Jetson payload alignment and Jetson runtime checks prove it.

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

Before committing a Passage change, run the focused tests for the touched runtime/harness, `passage bench --audit`, and `git diff --check`. Before a deployment claim, also run the Jetson alignment/performance checks.
