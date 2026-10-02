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

The loop is **inventory → background pull → watch → inline save → repeat**. Run `dev.ps1 jetson passage-review prompt` for the short reviewer instructions. Normal review does not require reading harness code.

```powershell
.\dev.ps1 jetson passage-review --help
.\dev.ps1 jetson passage-review status
.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch
.\dev.ps1 jetson passage-review save --decisions-json $json
```

Check `status` once and choose the oldest pending requested day. Start `pull --watch` in a background terminal: it downloads sequentially and keeps six sessions ready as saves retire packages. Watch each ready item immediately, save it, and take the next while downloads continue. Watch every listed clip. Finish the day when pull reports `done: true` and the buffer is empty. Without `--watch`, pull fills one batch and returns. Leases prevent duplicate review work.

`pull` returns absolute video paths, each clip's labeling `bounds`, watched-media filenames and boundary context. `inspect --session ID` returns the same packet for cached footage. Package and clock sidecars are internal; normal reviewers need no file reads or Python timestamp lookups. `save` owns normalization.

`status` derives per-day retained, completed, filtered, pending and claimed counts from the current archive and saved review state. `save` updates that state automatically. Use `--date YYYY-MM-DD` and `--full` for details. Inventory lives in command output, never this document or a manually edited ledger. Completed reviews can contain deferred spans; filtered footage has no truth label.

Videos show **outside on the left, inside on the right**. A session is a physical recorder file; each video covers one continuous metadata-selected window. Long windows stay intact. Default inspection density is 4 source frames/sec for a 1 FPS consumer; choose 1 or 8 when useful. Low-rate footage cannot gain missing frames. Four is a practical default, not a measured accuracy optimum. The agent decides truth.

Copy the video's printed UTC+07:00 timestamps into `start_at`/`end_at`, including milliseconds and timezone. Both endpoints are included; equal timestamps label one frame, wider bounds express crossing-time uncertainty. The recorder's wall/monotonic anchor and per-pair timing bind the clock to its source frame through trimming and slowdown. If no recorded clock exists, use printed `start_frame`/`end_frame`. Never derive source time from player seconds, filenames or encoded FPS.

Optional `refine --session ID --media CLIP.mp4 --start S --end E --inspection-fps 1|4|8` cuts/replays footage. Bounds use that clip's player seconds and can reach adjacent package clips; negative start requests preceding context. Add `--crop X Y WIDTH HEIGHT` for enlarged detail below the original view/clock. Coordinates are normalized to the paired picture without its clock band: `0 0 0.5 1` selects outside. Zoom enlarges existing pixels. Save with the exact returned media path; source-clock mapping and hashes are checked automatically.

Both cameras are mounted at head height beside the doorway. For the ordinary upright crossings this pilot covers, a person's bounding box reaches the bottom of **both** camera views within about one or two seconds. Bottom contact means `bbox.y2 >= 0.95 × source_frame_height`; use recorded boxes, not pixels or pose. An outside passby plus seated people inside does not qualify when the inside boxes never reach the bottom. Simultaneous visibility is allowed; a brief hidden gap, more common on exits, is also allowed.

Metadata navigation pairs bottom-contact/movement episodes within **two source seconds**, keeping two seconds of visual context. At a file edge, check neighboring contact metadata on the recorded clock before downloading pixels; an unmatched edge alone is insufficient. Missing metadata stays unknown. Filtering chooses review candidates, never creates negative truth or proves exhaustive recall. Omitted gaps stay unlabeled.

Pixels decide crossing, direction, same-person membership and reviewed absence. Label one event per crossing, including repeats and overlapping people. Entries can have simultaneous visibility; exits sometimes have a hidden gap. Neither disappearance nor a gap is required. Label only explicitly watched `no_crossing` spans; defer uncertain spans with a plain-language reason.

For a fully watched clip, `{"media":"CLIP.mp4","truth":"no_crossing","whole_clip":true}` supplies the entire retained span automatically. `whole_clip` also supports `action:"defer"` with a reason; crossings and partial labels use printed timestamps or source frames. Do not combine `whole_clip` with time fields. Omitted gaps stay unlabeled.

`tracks` lists printed `T…` references visibly belonging to the same crossing person. The harness resolves camera, tracker run, original ID and observed ranges. Leave uncertain associations unassigned. Bound reused trackers with `{"ref":"T4","start_at":"…","end_at":"…"}`. Optional positive `count` handles an inseparable group; its references describe group support. `notes`/`details` accept useful scenario observations. Associations are truth, never model input identity features. Keep candidate predictions hidden until truth is saved.

For clipped file boundaries or re-review, `pull --session ID` fetches the full retained recording. Fetch neighboring footage when needed; never assume continuous coverage. If required pixels are gone, defer. Optional `inspect --session ID --media CLIP.mp4 --start S --end E` returns anonymous observations. Pull checks the Jetson clock; preparation checks paired timing.

Pass JSON directly, without creating a decision file:

```powershell
$json = @'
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
'@
.\dev.ps1 jetson passage-review save --decisions-json $json
```

For multi-video sessions, `reviewed_media` lists every watched original filename; decisions can override `media` for other clips/refinements. Crossing decisions cannot span omitted gaps. Nested `start_seconds`/`end_seconds`/`at_seconds` use the local player clock. After re-reviewing, set `replace: true` on the session to replace labels/deferred spans while preserving history and updating the same benchmark entry.

`save` accepts one session or a batch. It retains labels and anonymous observations, updates the benchmark/coverage, then deletes local review footage. Failed saves leave footage for retry; deferred-only reviews finish without invented truth. Original Jetson recording retention remains the recorder's responsibility. `--decisions FILE` or `--decisions -` are optional input methods for large submissions. Benchmarking reuses saved perception/timing. `--timebase session` is only for deliberately already-mapped source times.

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
