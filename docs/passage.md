# Passage

Passage is the pilot's anonymous doorway-crossing detector: it uses the existing two-camera YOLO, pose, SFSORT and timing observations to emit entry/exit evidence. It runs inside the production engine. Root `config.json` selects its model and runtime settings.

## Run the pilot

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

Normal deployment builds the dashboard, syncs the payload, starts the services, and checks hardware, live health and deployed bytes. It does not require training, a benchmark pass, a review campaign or a separate promotion step. Deployment and recovery details belong in [the Jetson runbook](../jetson/jetson.md).

Check the configured model and local benchmark inventory with:

```powershell
.\dev.ps1 validate passage status
```

`status` reads local config and files; it does not attest the live Jetson. Use `jetson health` for live operation and `jetson alignment` for exact deployed-payload verification. Keep changing scores, session counts and service-health snapshots in command output or generated receipts rather than this document.

Passage runs through one bounded worker outside the camera path. `config.json` needs only `enabled` and `model_path`. Its anonymous crossings are separate from [live presence and named attendance](engineering.md#attendance-and-presence).

## Review recordings when useful

The loop is **inventory → pull → watch → save → repeat**. The retained Jetson archive is the primary source; the committed benchmark is only the portion reviewed so far. Reviewer instructions are printed by `dev.ps1 jetson passage-review prompt`; a normal labeling run does not require reading harness code or auditing the whole project.

```powershell
.\dev.ps1 jetson passage-review --help
.\dev.ps1 jetson passage-review status
.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch
.\dev.ps1 jetson passage-review save --decisions batch.json
```

Check `status` once and choose the oldest pending requested day. Run `pull --watch` in a background terminal: it keeps a six-session buffer filled as reviewed packages retire. Each ready item is returned immediately with its complete clip list; start watching while the rest download. Without `--watch`, pull fills one batch and returns its ready items, including existing local packages. Finish when `pull` reports `done: true` and the queue is empty. Session leases prevent duplicate work.

`status` derives per-day retained, completed, filtered, pending and claimed session counts from the current archive and saved review state. Use `--date YYYY-MM-DD` to focus one day and `--full` for session details. Coverage updates through `save`; there is no manually maintained session/day ledger. A completed review can contain deferred spans, and a filtered session has no truth label.

Prepared videos show **outside on the left, inside on the right** and retain every selected source frame. A session is a physical recorder file, not a crossing or person. Each video covers one continuous metadata-selected window; long windows stay intact, with no arbitrary playback-duration cuts. Watch every listed video before completing the session. `pull --inspection-fps 4` defaults to 4× slowdown for a 1 FPS consumer. Choose 1 or 8 when useful; low-rate footage cannot gain missing frames. Four is a practical default, not a measured accuracy optimum. The agent chooses how closely to inspect; the harness never calls a model or decides truth.

Each video prints the recorded date/time at UTC+07:00, source frame number and short `T…` references on saved boxes. Copy the printed absolute timestamps into `start_at` and `end_at`, including milliseconds and timezone. Both endpoints are included; identical timestamps label one source frame. The clock comes from the recorder's wall/monotonic anchor and each pair's source offset. It stays attached to its original frame through trimming, slowdown and refinement. If older timing is unavailable, the video says so: use its printed `start_frame`/`end_frame`, never derive wall time from the filename or encoded FPS.

Decisions name the exact returned media. `save` resolves printed timestamps through the source timing index; no reviewer timestamp arithmetic is required. For a shorter excerpt or closer look, use `refine --session SESSION_ID --media CLIP.mp4 --start S --end E --inspection-fps 8`. Bounds are player seconds relative to that video and may reach neighboring package clips; a negative start requests preceding context. The returned relative path is valid for saving labels. Recorded clocks survive cutting and slowdown, and padded encoding tails do not expand source coverage. Source/clock/media hashes are checked before saving.

The recorder indexes per-track bottom contact episodes and substantial box movement. Navigation pairs boundaries/movement on both cameras within ten source seconds and keeps two seconds of context. Unpaired contact near a physical file edge is retained with `boundary_context_required` because the other camera's evidence may be in the adjacent file. A long stationary person on each side does not retain the whole recording. Older indices are rebuilt from native metadata when available; unavailable metadata keeps full footage. Omitted gaps never become reviewed negatives. These are navigation filters, never labels, and do not prove exhaustive crossing recall.

Pixels decide crossing, direction, same-person membership and reviewed absence. Record one event per physical crossing, including separate events for repeats and overlapping people. Its timestamp bounds describe crossing-time uncertainty, not an entire track's lifespan. Entries can have simultaneous visibility; exits sometimes have a hidden gap. Neither disappearance nor a gap is required.

Set `tracks` to the printed references that visibly belong to that event; the harness resolves camera, tracker run, original ID and observed frame ranges automatically, limited to the reviewed media. These are truth associations, never identity features fed into Passage. A tracker that switches people within a fragment needs explicit membership bounds, for example `{"ref":"T4","start_at":"2026-09-23T09:03:51.400+07:00","end_at":"2026-09-23T09:03:52.000+07:00"}`. Keep uncertain associations unassigned even if the crossing is clear. `inspect --session SESSION_ID --media CLIP.mp4 --start S --end E` supplies the anonymous boxes, pose and lifecycle observations. Keep candidate output hidden until truth is recorded. A crossing clipped by a physical file boundary needs adjacent footage or defer.

For clipped source-file boundaries or deliberate re-review, `pull --session SESSION_ID` downloads the full retained recording without metadata trimming. Neighboring recordings are still distinct evidence: use their printed clocks, never assume continuous coverage. If needed pixels are gone, defer rather than infer. Preparation checks paired-frame/timing alignment, and pull checks the Jetson clock.

Save only decisions supported by the footage:

```json
{
  "sessions": [
    {"session_id": "SESSION_ID", "media": "EXACT_RETURNED_CLIP.mp4",
     "reviewed_media": ["EXACT_RETURNED_CLIP.mp4"], "decisions": [
      {"truth": "exit", "start_at": "2026-09-23T09:03:51.400+07:00", "end_at": "2026-09-23T09:03:52.000+07:00",
       "tracks": ["T1", "T4", "T18"], "notes": "one exit through a brief hidden gap"},
      {"action": "defer", "start_at": "2026-09-23T09:04:20.000+07:00", "end_at": "2026-09-23T09:04:23.000+07:00", "reason": "doorway occluded"}
    ]}
  ]
}
```

Prefer one event per visible crossing; optional positive `count` records an inseparable same-direction group without pretending to know individual times or associations. Its references describe group support rather than same-person membership. The harness stores resolved track fragments and input-clock provenance in `details`, which also accepts scenario observations. Nested `start_seconds`, `end_seconds` and `at_seconds` follow the local player clock. Free-text defer reasons are accepted. Crossing decisions cannot span omitted gaps; only explicitly reviewed negative spans establish absence.

For multi-video sessions, `reviewed_media` lists every watched original filename; each decision can specify its own `media`, including a refinement. This explicit acknowledgement prevents completing a session after watching only its first video. To correct an old review, pull its full source, re-review it, and set `replace: true` on that session's save payload. This replaces its labels/deferred spans, keeps the prior findings in review history, and updates the same source-bound benchmark entry. Never hand-delete truth or edit harness code to save a correction.

`save` accepts one session or a batch, stages labels in one remote process, mirrors anonymous observations, updates the benchmark, then acknowledges completion and deletes disposable review media. A failed save preserves the footage for retry. Benchmarking reuses recorded perception/timing without rerunning models. Deferred-only sessions finish without invented truth. `--decisions -` and `--decisions-json` also work; `--timebase session` is only for deliberately already-mapped source times. Image and metadata inspection remain optional capabilities of the same harness.

## Data ownership

| Location | Role and retention |
| --- | --- |
| Jetson `output/automatic_recordings/<session>/` | Original paired pixels, timing and recorder sidecars; recorder retention owns deletion |
| `output/passage/video_reviews/<session>/` | Bounded, disposable review workspace; retired by `save` |
| Jetson `output/passage/reviews/` | Authoritative per-session review state; preserve |
| Laptop `output/passage/jetson_reviews/` | Durable mirror of review state and anonymous source-bound observations; preserve |
| Manifest-referenced `output/passage/benchmark_sources/`, `output/passage/replays/` | Existing benchmark pixels/traces; preserve while referenced |
| `pipeline/validation/ground_truth/` | Committed source-hash-bound labels and the single `passage_current_real_benchmark.json` manifest |

New reviews retain labels plus anonymous observations, not duplicate source videos. Existing benchmark pixels remain available for deliberate label re-audits until their referenced evidence is migrated. Preserve the current model/report and explicitly referenced reconstruction sidecars. Use `output/passage/scratch/<name>/` for temporary probes and remove rejected artifacts after recording useful conclusions. The recorder owns Jetson archive retention.

## Evaluate or improve the model

These are development tools, not deployment prerequisites:

```powershell
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench --help
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

The audit reads the canonical manifest and checks review provenance, source hashes and replay binding without loading a model. Score only explicitly reviewed spans. Anonymous event scoring matches direction and evidence time one-to-one, including overlapping same-direction events; additional matching predictions are duplicates. This measures crossing events, not person-association accuracy. Aggregate evidence requires candidate output hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Candidate-seen, unknown-provenance and lower-rate sessions remain diagnostic with `aggregate_metrics: false`. Older `blind_review` records can retain their recorded provenance without inventing new fields. Missing or changed source bytes must stay visible in the audit.

To challenge existing frozen labels from pixels, use:

```powershell
.\dev.ps1 validate video audit-benchmark-labels --output-dir output/passage/scratch/benchmark_label_audit
```

Those windows come from existing labels, so this is a label re-audit rather than new candidate-blind discovery. Missing sources are reported as `source_unavailable`.

Training, fine-tuning, epoch/decoder selection and threshold calibration use **synthetic data only**. Real footage measures generalization and reveals physical failure modes to reproduce synthetically. Start model work for a concrete repeated failure, then compare on the reviewed benchmark and target hardware. A benchmark pass does not end the pilot or the review loop.

The model consumes causal YOLO boxes/confidence, full-frame pose, SFSORT camera-local state/lifecycle/association diagnostics, motion history, timestamps/gaps/cadence and camera role. Keep state bounded and decisions causal. Do not add ReID, cross-camera identity, another tracker, new sensors or a raw-pixel branch to patch a crossing error.

The P043 reference uses a compact continuous scene model with motion-qualified event settlement. Camera-local per-track temporalization remains an unpromoted development direction; broader reviewed coverage should drive the next model change. Event settlement still includes hand rules, so the intended single neural decision model remains a development goal. Source-rate-limited and observation-ambiguous cases are diagnostic evidence, not threshold-tuning targets.

The existing `training.resource_policy` chooses bounded workers, single compute threads and one heavy `train`/`bench` job at a time. Use `SMARTCAMPUS_PASSAGE_DATASET_WORKERS=1` for a quieter run. Concurrent jobs require an intentional `SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT=1` override. Machine-specific throughput measurements belong in receipts or code rationale.

Keep retired results in Git history. Use focused checks for runtime/harness changes, benchmark audit when changing evaluation evidence, and live health/alignment after deployment.
