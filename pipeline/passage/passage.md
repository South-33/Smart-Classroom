# Passage

Passage detects doorway entries and exits in real time from the two installed doorway cameras (outside + inside). Its settled events feed downstream tracking and identity attribution (e.g., *"John entered at T, Linda left at T"*).

This document is the primed context window for Passage work. Keep it concise, current, and free of stale run logs.

## Current checkpoint — December 31

- **Live production model:** **`TriPassage v11`** (`pipeline/passage/tri_passage_v11.pt`, SHA256 `320c404c7219...`) expands `TrackPair` from a 5-member to a 10-member fused-`bmm` `BiGRU` ensemble (`v9_5m` `scale=3.5` + `v16_gru_v18clean_hn` `scale=3.5` with `--clean-joint --hard-neg-prob 0.30 --half-neg-mix-prob 0.25 --linger-floor-hn-prob 0.20 --brief-src-prob 0.12`, synthetic-only) while keeping `TriPassage v10`'s frozen `SceneCrossing`, `DoorwayFlow`, and fusion thresholds intact, plus fixing `dual_passage.py`'s `weak_tp` buffer to record only unemitted weak candidates and consume them 1-to-1. Faster than `v10` (`1.23 ms/update` aggregate on Laptop vs `1.66 ms/update`).
- **Measured 661-session canonical benchmark (`479` truths):** `TriPassage v11` scored **451 TP / 21 FP (dup=5, wd=0) / 28 FN** (**95.55% P / 94.15% R / 94.85% F1**, `unlab=64`) vs `TriPassage v10` **452 / 23 (dup=5, wd=0) / 27** (**95.16% P / 94.36% R / 94.76% F1**), gaining **+0.39% P / +0.09% F1** (`202609`: `95.29%`, `202610`: `91.67%`, `202611`: `94.38%`, `202612`: `93.07%→94.95%`) with zero wrong-direction errors.
- **General-purpose 3D simulator:** `pipeline/passage/training/general_world.py` (covered by `test/test_general_world.py`) generates seeded 1–22 actor doorway worlds with 10 dynamic Markov behaviors, social-force bursts, and causal depth-sorted camera projection; it already trains and benchmarks `Hybrid-TrackTrack++` and is ready to wire into `TrackPair` training.
- **Provenance & continuous-run integrity:** Historical receipts (`passage-progress-audit-20261203.json`, `passage-runtime-integrity-result-20261203.json`, `research-audit-20261225.json`), `tri_passage_v6.pt`, and `tri_passage_v7.pt` remain intact. Training/calibration caches bind their recipes, source, and inputs; unbound legacy caches require a new path and must never have hashes refreshed. Labels and observations in `pipeline/passage/review/` are durable data.

## 1. Mission, Targets & Constraints

- **Live runtime goal**: Predict doorway `entry` and `exit` events accurately and efficiently on the **Jetson** at **~30 FPS live** (with real-world variable FPS, jitter, and occasional frame drops).
- **Capture rate note**: Historical recordings were captured at **15 FPS** (2 FPS background). You have full permission to inspect and adjust capture/recording cadence (including **30 FPS capture**) if needed to align recording and live inference.
- **Prioritize higher quality with lower complexity.** Keep the Jetson runtime fast and simple (`<= 7 ms` mean / `10 ms` p95 per paired-camera update, zero Passage queue drops, `>= 10` loaded FPS per camera).
- **Reference controls**: **P065** (`pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt`), **`TriPassage v7`** (`pipeline/passage/tri_passage_v7.pt`), **`TriPassage v8`** (`pipeline/passage/tri_passage_v8.pt`), **`TriPassage v9`** (`pipeline/passage/tri_passage_v9.pt`), **`TriPassage v10`** (`pipeline/passage/tri_passage_v10.pt`), and **`TriPassage v11`** (`pipeline/passage/tri_passage_v11.pt`, active in `pipeline/runtime/config.json`).
- **Historical P065 reference (267 truths; current comparison uses the explicit saved manifests in the audit, not the growing canonical manifest)**:
  - **P065 baseline**: **232 TP / 24 FP / 35 FN** (**90.63% precision, 86.89% recall**).
  - **First milestone**: **96% precision / 93% recall** (~249 TP, <= 10 FP on the 267-truth suite).
  - **Stretch target**: **99% precision / 95% recall** on fresh, prediction-blind real footage plus Jetson real-time performance. This is the North Star goal we push toward — not a blocker against deploying real improvements.
- **Deployment rule**: The agent decides which verified model is best overall. Whenever a candidate is empirically better than the currently deployed model (with acceptable precision/recall trade-off and live latency), promote it to a new versioned checkpoint (preserving prior checkpoints referenced by receipts), update `pipeline/runtime/config.json`, and deploy selectively with `.\dev.ps1 jetson engine-deploy ...` without disrupting recording or unrelated services.
- **Scientific rules**:
  - Use only the installed cameras and hardware. Keep live recording and unrelated Jetson services undisturbed during laptop research and selective deploys.
  - Fit weights, architectures, and thresholds **strictly on synthetic data** on the laptop. Use real footage and labels for evaluation, failure diagnosis, and label-quality verification -- never to fit weights or tune thresholds.
  - Report measured event-level accuracy separately from tooling, speed, or simulator progress.

## 2. Full Permission to Rethink Everything

You have **explicit, permanent permission** to rethink Passage from the bottom up:

- **Architecture & weights**: Redesign or replace any layer, parameter, temporal model, pooling mechanism, feature representation, loss function, decoder, or settlement logic (or edit/initialize weights directly). You are not bound to the current `v46`/`v60` TCN or its training loop.
- **Research**: Read and apply relevant papers and modern sequence/set/tracking/spatiotemporal architectures whenever they offer better generalization with lower complexity.
- **Data & capture**: Redesign the synthetic generator, import or author new 3D animations and scene layouts, adjust recording/capture FPS, and audit/improve real label quality.
- **Diagnose the real bottleneck first**: Before running another large training sweep, ask *why* the model is failing to generalize -- is it data diversity, simulator-to-real distribution shift, missing features, architectural inductive bias, or loss design?

### Operating Mindset: Be Proactive, Bold & Unafraid to Fail

- **Act like the lead researcher, not a cautious assistant.** Do not wait for the user to ask *"what's the biggest blocker?* or tell you what to try next. Proactively audit the stack, identify the highest-leverage bottleneck, design a decisive test, run it, and act on the result.
- **Be free -- do not be scared of failing, trying bold ideas, or throwing away bad ones.** You have a local GPU; failing fast on a bold architectural or simulator bet is far better than playing it safe with tiny hyperparameter tweaks on a broken design.
- **Prioritize higher quality with lower complexity.** Delete dead code/experiments once a bet is settled, keep the codebase clean, and let real measured evidence (never sunk cost) drive every pivot.
- **Only three hard guardrails**: (1) never fit weights or tune thresholds on real labels, (2) deploy verified improvements cleanly via `.\dev.ps1 jetson engine-deploy` without disrupting live recording or unrelated services, and (3) protect `pipeline/passage/review/` labels and observations. Everything else is fair game.

## 3. Findings that should change the next decision

- **Crowded input selection matters.** SceneCrossing has eight person slots. High-confidence seated students can displace an occluded doorway crosser. Retained proximity selection fixes that overflow case without changing selection at eight or fewer active tracks. Pooling recently-lost tokens ahead of active people regressed three reviewed crossings and was rejected; do not restore it without a different mechanism and regression evidence.
- **Use complementary camera-visible evidence.** TrackPair represents camera-local lifecycle endpoints and matches anonymous crossing candidates; SceneCrossing represents continuous scene activity; DoorwayFlow supplies motion corroboration. Their fusion produced the measured gains above. Two endpoints near a reviewed crossing are a useful diagnostic, not proof that arbitrary crowds are observable or unambiguous.
- **Trace each side before changing fusion.** For a reproducible double-entry stress case use `w = generate_local_multiplicity_worlds(6, split="compare", base_seed=5678)[0]` and `CurriculumWorld("local_multiplicity", w, {"fps": fps})` at 8/15/30 FPS. Frozen v7 counted one of two entries 321 ms apart. A positive scorer endpoint does not guarantee two-camera evidence: the second actor had 12/20/42 outside detections, all at most 0.193 vs the 0.30 new-track gate. Adding only `"detector": {"difficult_confidence_scale": 1.0}` restored 10/17/39 outside track observations with identical boxes. Frozen v7 then recovered the second event at **all three** rates, without any extra crossings on the single-crossing/confuser and pass-by controls. This isolates a simulated failure, not a field miss or a reason to lower live thresholds. Keep the low-confidence arm and single-crossing/pass-by controls.
- **Offline count only.** Run `dev.ps1 validate passage weak-source --seed 821944 --groups 6 --background moving --output pipeline/passage/benchmark/output/check-moving`; repeat with `still` and `occluded` in fresh directories. Both actual arrival tracks must be new and visible together; an occupant or unrelated third person cannot stand in for either. Compared with v7 on the **same routes**, weak doubles improved from 12 to 21/24 with moving or still bystanders, and 13 to 18/24 under occlusion and jitter. This stricter check gives up one recovery in each condition versus `851d735c`. It recovers the 321 ms case at 8/15 FPS, not 30. No new FP across the 51 regression scenes (36 weak, 12 paired controls, three reference rates). Local receipt: `benchmark/output/weak-source-arrival-close-20261213/`.
- **Opportunity, not field accuracy.** Of 52 eligible Dec 10–12 clips, only four showed distinct people on both sides alongside sustained weak detections. Even the looser probe (`851d735c`) added no count on these four. Seek independently labelled close doubles with both detector streams and a visible second arrival. Do not tune on the 15-clip crowd diagnostic.
- **A pause can hide both time and direction changes.** See the [matched blind-zone controls](test/test_failure_reconstruction.py). Two synthetic exits 6.66 s apart gave identical detector rows and identical 720-tick runtime tapes. No single timestamp can meet the ±3 s scoring rule for both. A same-side turn also matched a 1.1 m hallway round trip when the outside actor was occluded. With both views v7 correctly emitted the exit and return. Do not train contradictory examples as if a more confident classifier could separate them.
- **Do not widen or veto blindly.** Widening the pair horizon to 8 s recovered no additional truth and added 3 FP across 24 simulated pause and noncrossing cases. Waiting for a sustained destination track on `tri_flow_scene_joint` cut 8→2 FP on 16 new synthetic noncrossings, but added up to 3.8 s on matched positives and would discard a true simulated exit under full destination occlusion. Only one of 36 distinct saved confirmations across Dec 10–12 used that fallback; its destination already had a sustained track by the event timestamp +1 s. A visible return alone cannot veto an event, and censoring all dark handoffs lost 3/6 simulated crossings without clearing a false count. Keep uncertain cases separate from negatives and seek independent visibility before changing settlement.
- **Train physical time, not source-frame shortcuts.** Physical-time TCN taps addressed the 8/15 FPS transfer failure. Preserve actual delivery timing and test irregular cadence. Changing the benchmark clock to help one checkpoint is not a model improvement. Track lifetime and inter-camera gap also became synthetic shortcuts. Match their physical distributions and confusable negatives instead of teaching the model that an unfamiliar duration means no crossing.
- **Synthetic fit is not generalization.** More TrackPair capacity/data and several DoorwayFlow variants improved synthetic loss while worsening real diagnostic results. This rejects those recipes, not every larger model. Better source coverage, close groups, independent motion and track fragmentation remain measured questions.
- **Use production settlement for qualification.** Cached synthetic score approximations propose calibration settings; new runtime gates, overflow logic or dedup behavior need a complete causal replay on held synthetic families before a frozen real comparison. Real results diagnose failures; never tune thresholds or weights on them. Repeated real comparisons are consumed diagnosis and need new confirmation.

Individual candidate progression is recoverable from Git and saved owner outputs. Use the current checkpoint and the [physical-time research summary](benchmark/receipts/physical-time-mixed-cadence-v17-to-v42-summary-20261129.json) rather than repeating closed sweeps or maintaining parallel rejected implementations.

## 4. Synthetic-to-Real Indistinguishability & Simulator Audit

The model does **not** consume raw RGB pixels -- it consumes camera-projected **2D bounding boxes, pose keypoints, motion/velocity, and visibility/occlusion**.

**North star**: Make synthetic observations **indistinguishable from real observations** on the signals the model consumes, so the model cannot tell real from synthetic -- then scale variation freely.

### Target Simulator Properties
- **3D map & camera variation**: Build from the 3D classroom and doorway hardware geometry; randomize camera position, yaw, pitch, FOV, and scale around the installed envelope.
- **Rich human & scene diversity**: Vary person height, body scale, walking speed, and animations (walking, stopping, loitering, sitting at tables/desks, standing, turning, jumping, spinning, retreating, close groups, counterflow, and pass-bys). Add realistic room furniture (tables, chairs, obstacles).
- **True camera-projected occlusion (no X-ray vision)**: Project 2D bounding boxes from each camera's actual viewpoint with real depth/obstacle/person occlusion. Only emit a detection when at least **~5-10%** of the person is visible in the camera frustum; model realistic detector noise, truncation, and track fragmentation.
- **Dynamic / variable FPS**: Vary frame cadence dynamically (8-30 FPS, jitter, bursts, and dropped frames) rather than assuming a locked frame rate.

### Current Simulator Audit (`pipeline/passage/training/`)
- **Already implemented**:
  - 3D classroom map and doorway geometry: `classroom_scene.py`, `geometry.py` (camera intrinsics/extrinsics, FOV/yaw/pitch variation, furniture/obstacle definitions, occlusion helpers).
  - Fast procedural multi-FPS world generator: `synthetic.py`, `worlds.py`, `crowded_worlds.py`, `physical_worlds.py` (height/speed/camera/FPS variation, sitting/furniture hooks, occlusion/visibility, cadence jitter).
  - Blender RGB + visible-instance-mask renderer: `rendered_observation_blender.py`, `rendered_observation.py`, `actor_masks.py`, using `assets/human-motion/` (`locomotion.glb`, `gestures.glb`).
- **Known gaps to close**:
  - The Blender path currently uses `Walk_Loop` only and lacks tables/furniture, sitting/jumping/spinning animations, and variable FPS jitter.
  - The procedural path needs a direct distribution audit against real camera observations (box aspect/scale distributions, partial-occlusion cutoff thresholds, detector jitter/dropouts, loitering/retreat kinematics, and 15-30 FPS timing) so synthetic inputs match real inputs tightly.

## 5. Real Data, Visual Inspection & Labeling

All real labels, heldout confirmation batches, and saved source-bound observations live under `pipeline/passage/review/` (protected -- never delete).

- **Diagnostic benchmark**: `pipeline/passage/review/labels/passage_current_real_benchmark.json` (267 truths / 245 sessions).
- **Visual review & labeling**: Visually inspect clips to verify label quality and diagnose failure modes. Left is outside; right is inside. Label one traversal per person using source frame bounds (`F N`), or `no_crossing` / `defer` when appropriate.
- **Blind timing triage**: `catalog --quality` reads timing indexes for paired contacts and boundary candidates without decoding video. Compare distinct source frames on the paired capture clock, not the writer clock during lookback flush. A later clip can be 15 FPS yet have a `seam_gap` (>500 ms missing before it). Review both sides of a boundary; a missing crossing interval is not a negative label. On Dec 10–12, 2026, 52 of 61 complete same-file contact clips cleared the full-file cadence/gap checks; none exceeded six simultaneous tracks per camera. Keep crowded (>8), pause, retreat and file-boundary checks separate.
- **Reusable crowd diagnostic**: The [15-session recipe](benchmark/receipts/crowd-diagnostic-20261213.json) pins existing labels and original-clock traces by hash, not model predictions. Five close-crossing clips, five crowded single-crossing clips and five crowded negatives. Both frozen v6 and v7 found 10/12 close-group crossings and 2/5 crowded singles, with one duplicate, no emissions on crowded negatives and two unscored emissions outside reviewed intervals. Reuse for diagnosis only. Do not train, tune or claim independent confirmation from it. Missing or changed evidence must stop the run, not trigger recollection.
- **Cadence vs. coverage**: Before requesting faster video, check dense sidecars. In the 52 Dec 10-12 paired clips, median per-camera track cadence was 29.1 FPS, though 30 clips still had a camera gap over 200 ms. For a navigation check (two plausible same-side tracks at the bottom 3% for at least 60 ms; other-side contact within 2.5 s), dense vs main tracks found 16 vs 15 candidate clips, the same 13 with 2 s context on both sides. These are cues, not labels. Raising global event FPS would double background acquisition too: at 30 FPS the 8 s raw lookback needs ~718 MiB before overhead, above the recorder's 640 MiB limit.
- **Frame navigation**: Seek by encoded frame index / media FPS. Use paired camera capture time for physical proximity and recorded event timestamps. Do not bridge missing clocks, blackouts, or source gaps over 500 ms. On those 52 clips (12,085 rows), checking the first 64 frame indices in each contact window corrected 22 of 66 misaligned selections, including two with no overlap. Requiring fresh sustained contact removed all 55 paired cues on empty doorways (140 → 67 paired cues before review limits). These are navigation checks, not accuracy or crossing labels.
- **Independent evidence**: Use `--selection-integrity candidate_blind_navigation` on day/batch planning for a model-independent queue. The default discovery queue checks model output even for activity *without* an event. Hiding that output when showing the frames does not make such selection blind. Do not mix the two in a review directory.
- **Unconfirmed audit**: `unconfirmed` reports counts, not IDs, labels or leases. Compare raw offsets with capture coverage, not elapsed writer time or the nearest displayed frame. Dec 10-12 had **30 confirmations in 25 of 52** eligible clips; four more preceded the clip and had been clamped to zero for navigation. Of the other 27 clips, 10 had interior transfer cues and five needed edge context. These are leads, not misses. The separate day counter checks all retained summaries for missing confirmation numbers **between** observed numbers in each engine run. It cannot locate missing events, prove a crossing or measure attendance; do not sum days to cover overnight gaps.
- **Raw replay clocks**: Give `recorded_runtime_tape` or `recorded_30fps_runtime_tape` the paired rows in recorder order. Camera counters are independent and dense subframes share a sample index. On 53 Dec 10-14 contact clips (25,268 dense rows, face points omitted), grouping by row instead of camera counter removed 55 backward steps and reproduced 31/32 in-coverage saved confirmations within 0.5 s versus 8/32. There were 18 replay-only events, 17 in clips closed on health suspension. This measures agreement with saved history, not detection accuracy. Frozen benchmark traces already use aligned indices; keep unavailable frames on the review clock, not in detector evidence.
- **Replay availability**: Explicit camera blackouts and unusable detector rows are unknown, not empty scenes. Ignore stale tracks on that camera, censor open tracks at the last available sample, and use a fresh tracker baseline on return. One-sided 30 FPS subframes do not advance the absent camera. Missing legacy status flags are not proof of an outage.
- **Key commands (Laptop)**:
  ```powershell
  # Status & real review workflow
  .\dev.ps1 validate passage status
  .\dev.ps1 jetson passage-review status
  .\dev.ps1 jetson passage-review catalog --date YYYY-MM-DD --quality
  .\dev.ps1 jetson passage-review unconfirmed --date YYYY-MM-DD
  .\dev.ps1 jetson passage-review pull --session SESSION_ID
  .\dev.ps1 jetson passage-review inspect --session SESSION_ID --format image --sheet
  .\dev.ps1 jetson passage-review save --decisions FILE

  # Local CPU diagnostic, aggregate only. For an isolated checkout add --review-root PATH_TO_ORIGINAL_REVIEW.
  .\dev.ps1 validate passage crowd-probe --audit
  .\dev.ps1 validate passage crowd-probe  # defaults to v6 vs v7; repeat --scene-crossing-model for alternatives

  # Paired real benchmark (audit first, then baseline vs. candidate on the same frozen manifest)
  .\dev.ps1 validate passage bench --manifest pipeline/passage/review/labels/passage_current_real_benchmark.json --audit
  .\dev.ps1 validate passage bench --manifest pipeline/passage/review/labels/passage_current_real_benchmark.json --report pipeline/passage/benchmark/output/baseline.json
  .\dev.ps1 validate passage bench --manifest pipeline/passage/review/labels/passage_current_real_benchmark.json --scene-crossing-model PATH_TO_MODEL.pt --report pipeline/passage/benchmark/output/challenger.json

  # Jetson off-path runtime benchmark (only after an accuracy winner is verified on laptop)
  .\dev.ps1 jetson passage-benchmark --help
  ```

## 6. Key Lessons from Prior Work (Closed Branches)

Summarized in `benchmark/receipts/physical-time-mixed-cadence-v17-to-v42-summary-20261129.json` so we do not repeat closed dead ends:

1. **Physical-time causal taps (`v60`) work structurally**: Replacing frame-index dilations with millisecond-interpolated taps (`physical_time_linear_v1` in `scene_crossing.py`, tested in `test_physical_time_model.py`) fixed 8/15 FPS cadence dilation. Loading P065's exact weights zero-shot into `v60` gained `+10 TP` on 8 FPS dev and scored `22/0/6` (`+2 TP, 0 FP`, `7/8` counterflow) vs. P065 `20/0/8` on 16 unseen 15 FPS scenes.
2. **Why the V17-V42 fine-tuning loop plateaued (now retired)**:
   - Three unseen 15 FPS final tests missed the `+3 TP, <= P065 FP` gate (`V17: 20/0/6 vs 21/0/5`, `V21: 23/1/5 vs 21/0/7`, `V38: 20/2/8 vs 20/0/8`).
   - Repeatedly selecting checkpoints and thresholds on small (32-40 scene) rendered dev sets caused adaptive dev overfitting (`84/1/28` dev -> `20/2/8` unseen).
   - Pure focal fine-tuning of `P065(v60)` reached `100/126` dev TP (`proc_dev 141/14` vs. P065 `132/27`) with near-zero non-negative FP, but simultaneous **bilateral retreats** (one person retreating into the hall while another retreats into the room) spiked entry probability to `0.68-0.74`; heavy `peak_loss` / OHEM suppressed those retreats only by collapsing positive and counterflow recall.
3. **Closed dead ends**: 8-FPS frame-step evolution strategies, hard-freezing P065 spatial/temporal layers, heavy `co_occurring_upsample >= 3`, and setting `overflow_entry_th == primary_entry_th` (causes Lane-1 duplicate FPs on single-person retreats).

## 7. Codebase Map

- `pipeline/passage/scene_crossing.py` -- Streaming causal model (`v46` P065 and `v60` physical-time), feature buffering, and `SceneCrossingRuntime`.
- `pipeline/passage/track_pair.py` -- Track-centric continuous-time `TrackPairCrossingModel` (`track-pair-v1`, 86k params) and `TrackPairRuntime` (bipartite one-to-one matching, dispatched via `SceneCrossingRuntime`).
- `pipeline/passage/doorway_flow.py` -- Zero-cap (`MAX_SLOTS=24`) strictly causal 15 Hz `DoorwayFlowModel` and `O(1)` streaming `DoorwayFlowRuntime` (`doorway-flow-v1`).
- `pipeline/passage/dual_passage.py` -- 2-stream / 3-stream causal fusion runtime (`dual-passage-v1`) combining `TrackPair` + `SceneCrossing(v60)` + optional `DoorwayFlow`.
- `pipeline/passage/training/train_track_pair.py` -- Synthetic-only pair extraction, domain randomization, GPU training, and streaming dev calibration for `TrackPair`.
- `pipeline/passage/training/train_doorway_flow.py` -- Synthetic-only trainer for `DoorwayFlowModel`.
- `pipeline/passage/training/calibrate_dual_passage.py` -- Synthetic-dev-only threshold calibrator for 2-stream / 3-stream `DualPassageRuntime`.
- `pipeline/passage/settlement.py` -- Bounded event settlement and downstream endpoint-track support (identity attaches after settlement).
- `pipeline/passage/features.py`, `track_sequence.py` -- Person/camera feature extraction and track sequence utilities.
- `pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt` -- Production P065 checkpoint (do not modify).
- `pipeline/passage/tri_passage_v6.pt` -- Prior TriPassage v6 checkpoint preserved for receipt provenance (`TrackPair v12` + `SceneCrossing v60` + `DoorwayFlow v2`; superseded in production by `tri_passage_v7.pt`).
- `pipeline/passage/training/` -- 3D classroom simulator, procedural worlds, Blender renderer, motion assets, and training utilities.
- `pipeline/passage/tri_passage_v7.pt` -- Prior TriPassage v7 (`v11_tiered`) checkpoint preserved for receipt provenance (`5.2 s` long-gap tier; `442 TP / 23 FP / 37 FN` = `95.05% P / 92.28% R / 93.64% F1` on the 661-session canonical benchmark; superseded in production by `tri_passage_v8.pt`).
- `pipeline/passage/tri_passage_v8.pt` -- Prior TriPassage v8 checkpoint preserved for provenance (`443 TP / 23 FP / 36 FN` = `93.76% F1`; superseded in production by `tri_passage_v9.pt`).
- `pipeline/passage/tri_passage_v9.pt` -- Prior TriPassage v9 checkpoint preserved for provenance (`450 TP / 26 FP (dup=7, wd=0) / 29 FN` = `94.54% P / 93.95% R / 94.24% F1`; superseded in production by `tri_passage_v10.pt`).
- `pipeline/passage/tri_passage_v10.pt` -- Prior TriPassage v10 checkpoint preserved for provenance (`452 TP / 23 FP (dup=5, wd=0) / 27 FN` = `95.16% P / 94.36% R / 94.76% F1`; superseded in production by `tri_passage_v11.pt`).
- `pipeline/passage/tri_passage_v11.pt` -- Active production TriPassage v11 checkpoint: 10-member fused-`bmm` `BiGRU` (`v9_5m` + `v16_gru_v18clean_hn`, both `scale=3.5`, synthetic-only) + frozen `v10` `SceneCrossing`/`DoorwayFlow`/fusion + unemitted-only `weak_tp` fix (`451 TP / 21 FP (dup=5, wd=0) / 28 FN` = `95.55% P / 94.15% R / 94.85% F1` on the 661-session canonical benchmark).
- `pipeline/passage/benchmark/` -- Real/synthetic benchmark runners, replay/audit tools, and experiment receipts.
- `pipeline/passage/review/` -- Real footage review CLI, canonical benchmark manifest, blind labels, and saved observations.
- `pipeline/passage/test/` -- Unit and parity tests (`pytest pipeline/passage`).
