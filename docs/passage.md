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

An agent can start with a requested date or date range. The retained Jetson archive is the primary source; the committed benchmark is only the portion reviewed so far.

```powershell
.\dev.ps1 jetson passage-review --help
.\dev.ps1 jetson passage-review status
.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch
.\dev.ps1 jetson passage-review save --decisions batch.json
```

Run `pull --watch` in a background terminal: it keeps a six-session buffer filled as reviewed packages retire. Each ready video is announced immediately. Without `--watch`, pull fills one batch and returns. Finish when `pull` reports `done: true` and the queue is empty. For a date range, start with the oldest retained requested day. Session leases allow parallel reviewers without duplicate work.

`status` derives per-day retained, completed, filtered, pending and claimed session counts from the current archive and saved review state. Use `--date YYYY-MM-DD` to focus one day and `--full` for session details. Coverage updates through `save`; there is no manually maintained session/day ledger. A completed review can contain deferred spans, and a filtered session has no truth label.

Prepared clips show **outside on the left, inside on the right**, retain every selected source frame and last at most 120 player seconds. `pull --inspection-fps 4` is the default: a reviewer sampling at 1 FPS sees four source frames per second through 4× slowdown. Choose 1 or 8 when useful; low-rate source footage cannot gain missing frames. Four is a practical default, not a measured labeling-accuracy optimum.

Decisions must name the exact clip returned by the tool and use that clip's player seconds. `save` maps those times and nested `details` timestamps back to source media automatically. For an unclear moment, `refine --session SESSION_ID --media CLIP.mp4 --start S --end E --inspection-fps 8` creates a denser bounded clip; name its returned relative path when saving. Clip filenames bind source hashes, selected intervals and playback density, and saves verify the reviewed bytes. Reprepare and review changed media. No reviewer timestamp arithmetic is required.

The recorder indexes per-track bottom contact episodes and substantial box movement. Navigation pairs boundaries/movement on both cameras within ten source seconds and keeps two seconds of context. Unpaired contact near a physical file edge is retained with `boundary_context_required` because the other camera's evidence may be in the adjacent file. A long stationary person on each side does not retain the whole recording. Older indices are rebuilt from native metadata when available; unavailable metadata keeps full footage. Omitted gaps never become reviewed negatives. These are navigation filters, never labels, and do not prove exhaustive crossing recall.

Pixels decide crossing, direction and reviewed absence. `inspect --session SESSION_ID --media CLIP.mp4 --start S --end E` supplies anonymous saved boxes, pose and camera-local track fragments for the same interval. Describe fragmentation or overlap in `details`; IDs on different cameras do not identify the same person. Keep candidate output hidden until truth is recorded and defer uncertainty instead of guessing. A crossing clipped by a physical file boundary needs adjacent footage; neither a single-side appearance nor a filtered file certifies absence.

Preparation rejects paired-video FPS/frame-count mismatches and a present timing index with a different row count. Pull also checks the Jetson's configured timezone and clock synchronization. Relative frame alignment comes from monotonic/source timing; unavailable older geometry or clock provenance stays unknown.

Save only decisions supported by the footage:

```json
{
  "sessions": [
    {"session_id": "SESSION_ID", "media": "EXACT_RETURNED_CLIP.mp4", "decisions": [
      {"truth": "exit", "start_seconds": 12.4, "end_seconds": 13.0, "count": 2,
       "notes": "two visible departures and arrivals",
       "details": {"scenario": "back to back", "track_fragments": [{"camera": "inside", "track_id": 7, "at_seconds": 12.5}]}},
      {"action": "defer", "start_seconds": 41.0, "end_seconds": 44.0, "reason": "doorway occluded"}
    ]}
  ]
}
```

Prefer one interval per visible person; optional positive `count` records an inseparable same-direction group without pretending to know individual times. `details` accepts scenario and anonymous track-fragment observations. Its `start_seconds`, `end_seconds` and `at_seconds` fields follow the same local player clock as the decision. Free-text defer reasons are accepted; they become notes with an internal `other` reason. Crossing decisions cannot span omitted gaps.

`save` accepts one session or a batch, stages all durable labels in one remote process, transfers one archive of review state and anonymous observations, wires the benchmark, then acknowledges completion and retires disposable media. A failed wire leaves durable truth and review media available for retry. Benchmarking reuses recorded boxes, pose, tracker state and capture timing rather than rerunning perception. Deferred-only sessions finish without inventing truth. `--decisions -` and `--decisions-json` also work; `--session SESSION_ID` accepts a single-session payload. `--timebase session` is for deliberately already-mapped source timestamps. Image inspection remains available through the same harness.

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

The audit reads the canonical manifest and checks review provenance, source hashes and replay binding without loading a model. Score only explicitly reviewed spans. Aggregate evidence requires candidate output hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Candidate-seen, unknown-provenance and lower-rate sessions remain diagnostic with `aggregate_metrics: false`. Older `blind_review` records can retain their recorded provenance without inventing new fields. Missing or changed source bytes must stay visible in the audit.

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
