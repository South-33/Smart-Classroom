# Passage

Passage detects anonymous entry/exit events from the existing two-camera perception stream. It runs in the pilot engine; it is separate from named attendance and live room presence. The development rule is **train and calibrate on synthetic data; review and benchmark on real recordings**.

## Model development

### Outcome and quality bar

Emit one anonymous event per physical crossing, with direction and evidence time. Handle several people, close successive crossings and one person going back and forth without merging events or counting one crossing twice. Named attendance and room presence have separate owners.

Initial engineering targets are **at least 99% precision and 95% recall on reviewed crossings**, with **Passage worker computation at or below 5 ms p99 on the Jetson**. These are goals, not achieved claims or routine deployment gates. Measure feature building, inference and settlement together, under ordinary and crowded live workloads. Report queue lag, drops, memory and event delay separately; a fast neural forward alone does not meet the runtime target.

A short decision delay is acceptable when it buys useful evidence. Keep it bounded and report it from physical crossing to emitted event; do not wait for an empty scene, track retirement or the end of a recording. The existing delay and model size are implementation choices, not hard product constraints.

Break results down by direction, crowding, close crossings, fragmentation, overlap/hidden gaps and hard negatives. Report misses, false events, duplicates and wrong direction, not F1 alone. A gain that merely exchanges misses for false alarms needs an explicit reason. Scores on selected review windows describe that coverage; broader reliability needs several days and independently selected negative footage, including samples outside the normal metadata filter.

### Development loop

1. **Observe:** freeze the current model/runtime and reviewed benchmark. Expand candidate-blind real coverage. Pick a repeated failure worth fixing and look at its pixels, labels and recorded boxes/pose/timing.
2. **Diagnose:** trace what survived perception, person admission, feature encoding, temporal state, model scores and event settlement. State a testable cause and a competing explanation. Separate a weak model score from a good score vetoed by the decoder, missing observations or uncertain truth.
3. **Reconstruct:** build a deterministic procedural world that reproduces the observable mechanism and the unchanged model's failure. Check the model-visible traces against the real case. A synthetic failure caused by different geometry or noise does not explain the real failure.
4. **Vary:** expand physical and perception parameters around that base case, with matched crossings and non-crossings, both directions, crowded/back-to-back motion, track fragmentation and source timing/cadence. Keep the broader mixture and independent seeds so a family cannot teach a shortcut or erase previous behavior.
5. **Change:** make the smallest justified improvement to the world, supervision, representation, decoder or execution. Select epochs and operating settings on synthetic development runtime behavior, then freeze the candidate. Test model capacity when evidence points to underfitting; more parameters or more worlds are not progress by themselves.
6. **Verify transfer:** replay the original real failure and the wider reviewed suite, inspect regressions and compare exact-payload Jetson cost. Keep untouched days for stronger generalization checks once an inspected case has guided development.
7. **Decide:** retain a demonstrated improvement, or record the failed hypothesis and what would make it worth revisiting. Remove rejected active machinery. A useful diagnosis or an eliminated hypothesis is meaningful progress; a training run with no answered question is not.

This loop leaves architecture and experiment design open. Agents may replace an approach when evidence supports it; they should explain the mechanism and tradeoff rather than accumulate modes or patch individual recordings.

Real labels and recorded feature tapes never enter an optimizer, fine-tuning batch, epoch selection or threshold calibration. Real evidence can inform physical reconstruction parameters and perception error envelopes. Generate new procedural observations for training; do not rename a replay of real boxes/poses as synthetic data.

Start model work when a reviewed failure can be reproduced and the suite can expose regressions. There is no minimum session count to wait for. A small diverse suite supports diagnosis; hundreds of easy copies do not establish broad accuracy. Grow coverage by mechanisms and days, not just totals.

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench --help
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

The audit checks provenance and source/replay binding without loading a model. An empty manifest is not a perfect score. Score only explicitly reviewed spans. Additional predictions matching an already matched event are duplicates; predictions in unlabeled spans are not invented false positives. Event scoring measures crossings, not person-association accuracy.

### Inputs and current direction

Inputs are causal YOLO boxes/confidence, full-frame pose/confidence/missingness, SFSORT camera-local lifecycle and association diagnostics, motion history, camera role and recorded timestamps/gaps/cadence. Local IDs route bounded recurrent state; their numeric values and reviewer's same-person associations are not identity features.

Keep decisions causal and state bounded. Do not patch a crossing failure by adding a ReID/identity service, a second tracker, another vision model or a raw-pixel branch. Learning anonymous relations between the two views is allowed. Same-person links in review truth identify the fragments belonging to a crossing; the runtime must infer those relations from its allowed observations.

The configured P043 checkpoint uses the compact joint-scene model developed from the V46 architecture, with dense-crowd synthetic coverage and mixed 15/20/30 FPS training. It pools person features before learned scene temporal processing; per-track motion history is already present. Runtime event settlement still uses motion-qualified hand rules. One learned crossing decision with simple event emission remains a goal, not an achieved property.

Camera-local per-track temporalization remains a promising direction, not a replacement established by the previous experiments. Keep a clear baseline and a concrete failure mechanism rather than another parallel production route. `config.json` selects the installed model; `status` reports that actual path.

### Reconstructing useful synthetic worlds

The useful shape is **one physical world → two camera observations → production tracking/pose matching → the same runtime features**. Crossing truth comes from physical traversal. Boxes and poses must agree about the body, visibility and camera; independent random feature arrays can create physically impossible lessons.

Use a reconstruction specification with a fixed base seed, physical parameters and bounded variation axes. The existing family generator already supports actors/trajectories, geometry, visibility, detector artifacts, pose and cadence, with independent split seeds and requested world counts. Improve that owner rather than adding another simulator or a per-recording training path.

"1:1" means reproducing the observed mechanism closely enough to explain the failure, not matching every noisy pixel or copying a person's recorded trajectory. Compare per-camera box scale/clipping/motion, pose confidence and missingness, population changes, fragment lifetimes and timing at the feature boundary. Then vary the cause while preserving the intended crossing/non-crossing truth. Keep matched negative controls: unrelated activity on the other camera must not automatically become a crossing.

Current geometry includes assumed inside FOV/pitch, and the default pose profile was derived from older RTMPose output. Validate these assumptions against the installed YOLO pose observations before calling a family reality-like. Generic dense-crowd generation stops at the model's person budget and crowds the destination view for exits; real failures include larger crowds in the source classroom. Vary crowd size and side independently, including source crowding and back-to-back traversal.

The current capped token count also feeds event settlement, hiding population changes above the person budget; recent lost tokens have no room when active tokens fill it. Preserve actual population/lifecycle evidence separately from bounded person admission when testing a replacement. A changed feature contract needs corresponding training, not reinterpretation of installed weights.

### Experiment memory

Keep this as living decision memory, not a run log: **question/mechanism, outcome and limitation, evidence/date, revisit condition**. Merge superseded lessons. Keep successful mechanisms and failed ideas that prevent costly repetition; remove stale prescriptions. Detailed scores and inventories belong in receipts and status commands. The historical conclusions below are not current benchmark claims.

| Approach or mechanism | Outcome and limitation | Revisit when |
| --- | --- | --- |
| Per-track temporal state | Improved synthetic behavior and reproduced P043 at initialization; did not establish a replacement against real false positives. | A reproduced failure shows person history lost by current pooling, with matched positives and negatives. |
| Counterfactual camera mixing | Useful non-crossing controls; fine-tuning suppression traded away crossing recall. | The mixture preserves corresponding true crossings and the transfer tradeoff can be measured. |
| Live-only recurrence; live/lost and gated partitions | Did not resolve generalization without recall loss. | A specific lifecycle failure explains why the existing shared state is insufficient. |
| All-pairs or camera-role-conditioned pooling | Did not establish a better real replacement. | Evidence identifies a relation the current representation cannot preserve. |
| Reusable event lanes | Improved close/multiple crossings; duplicates remained a weakness. [Sep 29 comparison](../pipeline/validation/receipts/passage-continuous-scene-crossing-review-20260929.json). | Changing representation or emission, preserve close-event capacity and test duplicate control together. |
| Permutation-invariant set loss; ordinal multiplicity | Set loss reduced duplicates but lost lane persistence/recall; ordinal targets starved the second lane. [Set loss](../pipeline/validation/receipts/passage-setloss-rejection-20260929.json), [ordinal](../pipeline/validation/receipts/passage-ordinal-multiplicity-rejection-20260929.json), Sep 29. | A denser objective represents near-simultaneous events without suppressing the second crossing. |
| More generic synthetic worlds | Earlier scale-up did not improve fresh runtime results; current crowd and pose envelopes have concrete mismatches. [Oct 3 audit](../pipeline/validation/receipts/passage-model-audit-20261003.json). | A fixed reconstructed mechanism and observation fit justify the additional variation. |
| Decoder/threshold tightening | Could hide false positives by losing real crossings; synthetic calibration did not reliably transfer. | The cause is demonstrated on synthetic runtime controls; settings still stay synthetic-only. |
| Short-gap entry versus independent lookalikes | Retained paired controls can yield identical allowed observation tapes with different physical truth. | A changed allowed feature actually breaks the equivalence; size alone cannot. |
| Low-rate recordings | Slowdown exposes existing frames and cannot recover missing motion. | Higher-rate source evidence resolves the ambiguity; rate-limited cases remain diagnostic. |

The short-gap controls in `pipeline/validation/reconstructions/` remain useful synthetic specifications. Their physical mechanisms survive the review reset; they make no current claim about a real session's truth.

The training resource policy bounds dataset workers and compute threads and permits one heavy training/benchmark job at a time. Use `SMARTCAMPUS_PASSAGE_DATASET_WORKERS=1` for a quieter run. Machine-specific throughput and individual run scores belong in generated receipts, not this owner.

## Recording review

### Camera geometry and selection

Both cameras are mounted at head height beside the doorway. For the ordinary upright crossings covered by this pilot, the person's box reaches the bottom of both views within about one or two seconds. Navigation uses recorded boxes with `bbox.y2 >= 0.95 × source_frame_height`, paired within two source seconds. An outside passby plus seated people inside does not qualify if the inside boxes never reach the bottom.

Paired contact is necessary for this selection rule, not sufficient evidence of crossing. A nearby seated person's box can also reach the bottom while an unrelated person passes outside; keep that as a useful negative control.

Entry may be visible in both cameras simultaneously. Exit more often has a brief hidden interval. Neither simultaneous visibility nor disappearance is required to label a crossing. Back-to-back people and repeated crossings are separate events.

The metadata filter keeps context around qualifying episodes and checks neighboring contact metadata at file edges. Contact elsewhere in a file cannot qualify an unrelated window. Its resolved windows go directly to the encoder; preparation must not reintroduce unpaired file-edge windows. Refresh older neighboring indexes from available metadata before treating them as unknown. Filtering does not create negative truth or prove exhaustive recall. A physical recorder file is a storage boundary, not a semantic crossing boundary. Fetch neighboring footage or defer when an event is clipped.

### Review loop and labels

The CLI owns the complete reviewer instructions and JSON example:

```powershell
.\dev.ps1 jetson passage-review prompt
.\dev.ps1 jetson passage-review status
.\dev.ps1 jetson passage-review --help
```

The loop is **inventory → background buffered pull → watch → batch inline save → next**. Pull refills sequentially as saves retire packages and returns one video per recording, joining the retained windows during its single encode. Save the ready batch together to share network round-trips. `refine` cuts, replays or zooms; bounds, density and crop remain optional controls. Four source frames/sec is the default inspection density for a 1 FPS video consumer, not a measured accuracy optimum.

Video is the usual starting point when the agent's tools support it. Any agent can use `inspect --session ID --format image` for comparisons, close inspection or image-only review: it returns separate chronological paired frames in small pages and a next-page command. It supports excerpts, density and zoom without custom scripts or large contact sheets. Agents may mix video and images. `inspect` alone lists ready cached videos. The built-in prompt owns both paths; the user need only request review and labeling.

Label the burned-in **Frame** as integer `start_frame`/`end_frame`; session ID identifies the original paired recording. The counter is painted from original recording indexes before edits, then carried through trimming, slowdown, zoom and image extraction. It is not a player-frame counter or an estimate calculated from playback FPS. Equal bounds mark one source frame; a wider interval expresses uncertainty. Save validates the source/media binding and resolves frames through the saved recording timing. Sampling can skip numbers, while omitted source gaps stay unlabeled and crossing labels spanning them are rejected. Existing timestamp labels and normalized benchmark truth remain valid; recording dates, timezone and cadence stay in metadata. Package/clock sidecars and contact metadata are internal. Whole-clip absence requires watching the whole retained video or every image page.

Supply `media` once per session; its decisions inherit it, with per-decision overrides for other clips/refinements. Invoke the CLI directly from the current PowerShell using the built-in here-string example. Another native `powershell -File` hop can strip JSON quotes; file/native-stdin submission is available when crossing that boundary.

Label one entry/exit per physical crossing with an approximate source-frame interval. Its optional `tracks` list contains `{ref,start_frame,end_frame}` segments visibly belonging to that person, including every matched ID switch. Segment bounds describe person ownership and can extend before/after the crossing. A tracker can switch people without disappearing: split its ownership by frame, and repeat a reference for separate portions when needed. Bare IDs are rejected because they silently claim the whole track lifetime. Leave uncertain identity portions unassigned; a clear crossing still earns a label. Label explicitly watched absence and defer uncertain crossings. Notes hold useful observations; group counts handle inseparable people. Previously saved normalized labels remain readable; incorrect identity links require visual correction.

Inventory and completion live in CLI status, not in this document. Save retains labels and anonymous observations, updates the ledger and canonical benchmark automatically, then deletes disposable review pixels. Failed saves retain footage for retry. The agent writes truth, not benchmark predictions, and does not edit the harness during a review run.

### Evidence ownership

The Jetson recorder owns original footage retention. Review saves do not delete that archive. Local review videos are disposable; saved labels and source-bound non-pixel observations are durable locally and on the Jetson. The single committed `passage_current_real_benchmark.json` manifest selects active evaluation evidence. Do not keep parallel label inventories or duplicate benchmark videos.

Aggregate claims require candidate predictions hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Lower-rate or uncertain-provenance cases remain useful diagnostics without aggregate metrics. Audit checks binding, not the visual correctness of a label. A reviewer's same-person grouping is truth evidence, never an extra runtime identity input.

Keep current weights and useful synthetic mechanisms. Remove rejected outputs after recording their lesson; Git history owns retired results. Temporary probes belong under `output/passage/scratch/` and should be cleaned when finished.

## Pilot operation

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Normal deployment syncs and verifies the payload, prepares required engines, starts services and checks live health. It does not require a review campaign, research qualification cycle or separate promotion step. Passage runs through one bounded worker outside the camera path. Local `status` is not live attestation; health and alignment check the Jetson. Operations belong in [the Jetson runbook](../jetson/jetson.md), shared inference and attendance in [engineering notes](engineering.md).
