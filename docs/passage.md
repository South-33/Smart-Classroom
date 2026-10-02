# Passage

Passage detects anonymous entry/exit events from the existing two-camera perception stream. It runs in the pilot engine; it is separate from named attendance and live room presence. The development rule is **train and calibrate on synthetic data; review and benchmark on real recordings**.

## Model development loop

1. Review retained Jetson footage and save source-bound truth through the review CLI. Expand coverage beyond the current benchmark; do not select footage because a candidate model predicts a crossing.
2. Benchmark the current model on reviewed spans. Pick one repeated physical failure and inspect its recorded observations, not just the aggregate score.
3. Reproduce that mechanism in a procedural synthetic world. Use a fixed seed to demonstrate the unchanged model's failure before training. Reconstruct the cause, not an exact copy of a real person's trajectory.
4. Generate a varied family around it: both directions, nearby non-crossings, camera overlap/hidden gaps, crowding, detector loss, track fragmentation, timing and cadence. Keep the broader synthetic mixture so fixing one scenario does not erase another.
5. Train with independent synthetic training/development seeds. Choose epochs, thresholds and decoder settings on synthetic development data only; freeze them before the real benchmark.
6. Benchmark the original real failure again, then check the wider reviewed suite for misses, false positives, duplicates and wrong direction. Measure runtime cost on the Jetson before claiming a Jetson performance improvement.
7. Keep an improvement when the evidence supports it. Otherwise record the mechanism, outcome and useful lesson here, remove the rejected experiment, and return to the next concrete failure.

Real labels never enter an optimizer, fine-tuning batch, epoch selection or threshold calibration. They reveal what physical worlds to generate next and measure generalization. A better real score is not permission to tune against that recording until it passes.

Start model work once there is a clearly reviewed failure to reproduce and enough varied positive/negative evidence to notice regressions. There is no magic minimum session count. A small suite supports a specific diagnosis; it does not establish broad accuracy or exhaustive coverage.

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench --help
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

The audit checks provenance and source/replay binding without loading a model. An empty manifest means no reviewed benchmark yet; it is not a perfect score. Score only explicitly reviewed spans. Additional predictions matching an already matched event are duplicates; predictions in unlabeled spans are not invented false positives. Event scoring measures crossings, not person-association accuracy.

## Model boundary and current direction

Inputs are causal YOLO boxes/confidence, full-frame pose/confidence/missingness, SFSORT camera-local lifecycle and association diagnostics, motion history, camera role and recorded timestamps/gaps/cadence. Local IDs route bounded recurrent state; their numeric values and reviewer's same-person associations are not identity features.

Keep decisions causal and state bounded. Do not patch a crossing failure by adding ReID, cross-camera identity, a second tracker, another vision model or a raw-pixel branch. Same-person links in review truth help identify which observation fragments belong to a crossing and expose fragmentation; the runtime must infer from its allowed observations.

The configured P043 checkpoint uses the compact joint-scene model developed from the V46 architecture, with dense-crowd synthetic coverage and mixed 15/20/30 FPS training. Runtime event settlement still uses motion-qualified hand rules. Removing those rules in favor of one learned decision model remains a development goal, not an achieved property.

Camera-local per-track temporalization remains a promising direction, not a replacement established by the previous experiments. Keep a clear baseline and a concrete failure mechanism rather than another parallel production route. `config.json` selects the installed model; `status` reports that actual path.

## Lessons worth keeping

These are prior experimental conclusions, not current scores or qualification claims. Git history holds the retired runs and labels.

| Approach or constraint | What to carry forward |
| --- | --- |
| Per-track temporal state | Improved synthetic behavior and could reproduce P043 at the initial checkpoint, but did not establish a replacement against the real false positives. Test a specific mechanism before promoting it. |
| Counterfactual camera mixing | Useful synthetic non-crossing worlds. Fine-tuning to suppress those cases traded away crossing recall; retain matched positives and measure the tradeoff. |
| Live-only recurrence; live/lost and gated state partitions | Did not resolve the generalization problem without recall loss. More recurrence partitions are not a substitute for an observation-level diagnosis. |
| All-pairs relational pooling; camera-role-conditioned pooling | Did not establish a better real replacement. Revisit only with new evidence about what the existing representation loses. |
| Decoder/threshold calibration | Synthetic improvements did not reliably generalize; tightening the decoder could hide false positives by losing true crossings. Real recordings remain evaluation, not calibration data. |
| Short-gap entry versus independent lookalikes | The retained paired synthetic controls can produce identical allowed observation tapes with different physical truth. This is an information limit, not a threshold bug. Keep that equivalence check when changing features. |
| Low-rate recordings | Slowing 2 FPS footage exposes its existing frames to the reviewer; it cannot recover missing motion. Treat rate-limited ambiguities as diagnostic evidence. |

The short-gap controls in `pipeline/validation/reconstructions/` remain useful synthetic specifications. Their physical mechanisms survive the review reset; they make no current claim about a real session's truth.

The training resource policy bounds dataset workers and compute threads and permits one heavy training/benchmark job at a time. Use `SMARTCAMPUS_PASSAGE_DATASET_WORKERS=1` for a quieter run. Machine-specific throughput and individual run scores belong in generated receipts, not this owner.

## Camera geometry and review selection

Both cameras are mounted at head height beside the doorway. For the ordinary upright crossings covered by this pilot, the person's box reaches the bottom of both views within about one or two seconds. Navigation uses recorded boxes with `bbox.y2 >= 0.95 × source_frame_height`, paired within two source seconds. An outside passby plus seated people inside does not qualify if the inside boxes never reach the bottom.

Entry may be visible in both cameras simultaneously. Exit more often has a brief hidden interval. Neither simultaneous visibility nor disappearance is required to label a crossing. Back-to-back people and repeated crossings are separate events.

The metadata filter keeps context around qualifying episodes and checks neighboring contact metadata at file edges. Contact elsewhere in a file cannot qualify an unrelated window. Its resolved windows go directly to the encoder; preparation must not reintroduce unpaired file-edge windows. Refresh older neighboring indexes from available metadata before treating them as unknown. Filtering does not create negative truth or prove exhaustive recall. A physical recorder file is a storage boundary, not a semantic crossing boundary. Fetch neighboring footage or defer when an event is clipped.

## Review recordings

The CLI owns the complete reviewer instructions and JSON example:

```powershell
.\dev.ps1 jetson passage-review prompt
.\dev.ps1 jetson passage-review status
.\dev.ps1 jetson passage-review --help
```

The loop is **inventory → background buffered pull → watch → batch inline save → next**. Pull refills sequentially as saves retire packages and returns one video per recording, joining the retained windows during its single encode. Save the ready batch together to share network round-trips. `refine` cuts, replays or zooms; bounds, density and crop remain optional controls. Timestamp jumps show omitted source gaps, which stay unlabeled. Four source frames/sec is the default inspection density for a 1 FPS video consumer, not a measured accuracy optimum.

Copy the video's printed source timestamp, including milliseconds and timezone, or its source frame into the label. Save owns normalization through trimming and slowdown and accepts timestamp rounding within half a retained frame interval. It cannot snap labels across omitted footage. Package/clock sidecars are internal; reviewers do not need Python lookups or player-time arithmetic. Clip packets show factual bottom-contact track references and source bounds; these cues do not decide crossing, same-person links or absence.

Label one entry/exit per physical crossing with an approximate source-time interval and the printed track references visibly belonging to that person, including fragmented tracks. Bound reused tracks when needed; leave uncertain associations unassigned. Label explicitly watched absence and defer uncertain evidence. Notes may describe useful scenario details. Group counts are available when people cannot be separated reliably. Never invent identities or labels for omitted gaps.

Inventory and completion live in CLI status, not in this document. Save retains labels and anonymous observations, updates the ledger and canonical benchmark automatically, then deletes disposable review pixels. Failed saves retain footage for retry. The agent writes truth, not benchmark predictions, and does not edit the harness during a review run.

## Evidence ownership

The Jetson recorder owns original footage retention. Review saves do not delete that archive. Local review videos are disposable; saved labels and source-bound non-pixel observations are durable locally and on the Jetson. The single committed `passage_current_real_benchmark.json` manifest selects active evaluation evidence. Do not keep parallel label inventories or duplicate benchmark videos.

Aggregate claims require candidate predictions hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Lower-rate or uncertain-provenance cases remain useful diagnostics without aggregate metrics. Audit checks binding, not the visual correctness of a label. A reviewer's same-person grouping is truth evidence, never an extra runtime identity input.

Keep current weights and useful synthetic mechanisms. Remove rejected outputs after recording their lesson; Git history owns retired results. Temporary probes belong under `output/passage/scratch/` and should be cleaned when finished.

## Run the pilot

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Normal deployment syncs and verifies the payload, prepares required engines, starts services and checks live health. It does not require a review campaign, research qualification cycle or separate promotion step. Passage runs through one bounded worker outside the camera path. Local `status` is not live attestation; health and alignment check the Jetson. Operations belong in [the Jetson runbook](../jetson/jetson.md), shared inference and attendance in [engineering notes](engineering.md).
