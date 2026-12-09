# Passage

Passage detects doorway entries and exits in real time from the two installed doorway cameras (outside + inside). Its settled events feed downstream tracking and identity attribution (e.g., *"John entered at T, Linda left at T"*).

This document is the primed context window for Passage work. Keep it concise, current, and free of stale run logs.

## Current checkpoint — December 3

The [progress audit](benchmark/receipts/passage-progress-audit-20261203.json) separates measured gains from unqualified claims. Historical summaries below are consumed diagnostic research, not untouched confirmation.

- **Retained candidate:** the committed doorway-proximity selection at `70b384db` scored **425 TP / 22 FP / 37 FN**, versus P065 **397 / 62 / 65**, on matching reviewed evidence. This covers **609 aggregate sessions out of 642 evaluated**, with 462 truths. Precision is **95.08% within reviewed event coverage**, with **64 emitted events unlabelled**; recall is 91.99%. These are historical candidate scores, not a new full-suite score for the runtime repairs below.
- **Lost-token overflow was rejected:** its completed original-suite result was **241 / 10 / 26**, versus **244 / 11 / 23** for the retained candidate. Losing three crossings for one fewer FP lowered F1. The proposal is removed; its exact source is recoverable at `archive/passage-lost-token-rejection-20261203`. Keep its measured evidence, not a parallel implementation.
- **Continuous-run repairs:** fusion now consumes lifetime event counts across rolling-buffer wraps. Event histories and consumed dedup IDs are bounded while lifetime counters continue. Offline replay preserves the complete event sequence for scoring. A producer overrun/reset raises an explicit error rather than silently losing events.
- **Evidence repairs:** aggregate benchmarks retain runtime, replay-report and trace bindings and verify source/data stability across the suite. Training and calibration caches bind their recipes, source and inputs; unbound legacy caches remain evidence and require a new output/cache path for new runs. Never refresh their hashes to authorize reuse. New checkpoints record their cache lineage.
- **Production remains unverified:** repo config selects TriPassage v6; the offline Jetson's installed payload is unknown. The historical 5.37 ms mean / 8.75 ms p95 run had at most two people per camera and an older checkpoint; its crowded bucket measured 9.14 ms mean / 41.21 ms p95. There is no qualified zero-cost claim for the latest selection change. Keep the installed services and recording unchanged.
- **Next research decision:** first read the [repair closeout](benchmark/receipts/passage-runtime-integrity-result-20261203.json) and any existing result. After correctness checks, freeze one complete candidate and evaluate new prediction-blind confirmation footage. Candidate-blind label creation does not make repeated diagnostic selection independent. The current diagnostic scores do not meet the 99% precision / 95% recall promotion bar. All 652 canonical label sessions passed provenance checks; labels and observations are durable data.

## 1. Mission, Targets & Constraints

- **Live runtime goal**: Predict doorway `entry` and `exit` events accurately and efficiently on the **Jetson** at **~30 FPS live** (with real-world variable FPS, jitter, and occasional frame drops).
- **Capture rate note**: Historical recordings were captured at **15 FPS** (2 FPS background). You have full permission to inspect and adjust capture/recording cadence (including **30 FPS capture**) if needed to align recording and live inference.
- **Prioritize higher quality with lower complexity.** Keep the Jetson runtime fast and simple (`<= 7 ms` mean / `10 ms` p95 per paired-camera update, zero Passage queue drops, `>= 10` loaded FPS per camera).
- **Reference control**: **P065** (`pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt`). The repo selects TriPassage v6; verify the installed Jetson payload when it returns. Keep live services and recording unchanged during research.
- **Historical P065 reference (267 truths; current comparison uses the explicit saved manifests in the audit, not the growing canonical manifest)**:
  - **P065 baseline**: **232 TP / 24 FP / 35 FN** (**90.63% precision, 86.89% recall**).
  - **First milestone**: **96% precision / 93% recall** (~249 TP, <= 10 FP on the 267-truth suite).
  - **Promotion bar**: **99% precision / 95% recall** on fresh, prediction-blind real footage (>= 200 independently reviewed crossings, >= 102 hard-negative minutes, 3 confirmed attended school days) plus Jetson real-time performance.
- **Scientific rules**:
  - Use only the installed cameras and hardware. Keep the installed Jetson production serving/recording unchanged during laptop research.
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
- **Only three hard guardrails**: (1) never fit weights or tune thresholds on real labels, (2) keep installed Jetson production serving/recording unchanged until a verified winner clears the gates, and (3) protect `pipeline/passage/review/` labels and observations. Everything else is fair game.

## 3. Findings that should change the next decision

- **Crowded input selection matters.** SceneCrossing has eight person slots. High-confidence seated students can displace an occluded doorway crosser. Retained proximity selection fixes that overflow case without changing selection at eight or fewer active tracks. Pooling recently-lost tokens ahead of active people regressed three reviewed crossings and was rejected; do not restore it without a different mechanism and regression evidence.
- **Use complementary camera-visible evidence.** TrackPair represents camera-local lifecycle endpoints and matches anonymous crossing candidates; SceneCrossing represents continuous scene activity; DoorwayFlow supplies motion corroboration. Their fusion produced the measured gains above. Two endpoints near a reviewed crossing are a useful diagnostic, not proof that arbitrary crowds are observable or unambiguous.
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
- **Key commands (Laptop)**:
  ```powershell
  # Status & real review workflow
  .\dev.ps1 validate passage status
  .\dev.ps1 jetson passage-review status
  .\dev.ps1 jetson passage-review catalog --date YYYY-MM-DD
  .\dev.ps1 jetson passage-review pull --session SESSION_ID
  .\dev.ps1 jetson passage-review inspect --session SESSION_ID --format image --sheet
  .\dev.ps1 jetson passage-review save --decisions FILE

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
- `pipeline/passage/track_pair.py` â€” Track-centric continuous-time `TrackPairCrossingModel` (`track-pair-v1`, 86k params) and `TrackPairRuntime` (bipartite one-to-one matching, dispatched via `SceneCrossingRuntime`).
- `pipeline/passage/doorway_flow.py` â€” Zero-cap (`MAX_SLOTS=24`) strictly causal 15 Hz `DoorwayFlowModel` and `O(1)` streaming `DoorwayFlowRuntime` (`doorway-flow-v1`).
- `pipeline/passage/dual_passage.py` â€” 2-stream / 3-stream causal fusion runtime (`dual-passage-v1`) combining `TrackPair` + `SceneCrossing(v60)` + optional `DoorwayFlow`.
- `pipeline/passage/training/train_track_pair.py` â€” Synthetic-only pair extraction, domain randomization, GPU training, and streaming dev calibration for `TrackPair`.
- `pipeline/passage/training/train_doorway_flow.py` â€” Synthetic-only trainer for `DoorwayFlowModel`.
- `pipeline/passage/training/calibrate_dual_passage.py` â€” Synthetic-dev-only threshold calibrator for 2-stream / 3-stream `DualPassageRuntime`.
- `pipeline/passage/settlement.py` -- Bounded event settlement and downstream endpoint-track support (identity attaches after settlement).
- `pipeline/passage/features.py`, `track_sequence.py` -- Person/camera feature extraction and track sequence utilities.
- `pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt` -- Production P065 checkpoint (do not modify).
- `pipeline/passage/tri_passage_v6.pt` â€” Selected TriPassage v6 checkpoint; installation unverified while Jetson is offline (`TrackPair v12` + `SceneCrossing v60` + `DoorwayFlow v2`, 100% synthetic-trained/calibrated; Jetson Orin Nano Super off-path benchmark: `5.37 ms` mean / `4.26 ms` p50 / `8.75 ms` p95 via JIT-frozen kernels, endpoint embedding cache, active-token slicing, and exact steady-state idle gating; `95.92% prec / 94.00% rec` on 82 fresh Nov 26â€“30 sessions vs P065 `73.33% / 88.00%`).
- `pipeline/passage/training/` -- 3D classroom simulator, procedural worlds, Blender renderer, motion assets, and training utilities.
- `pipeline/passage/tri_passage_v7.pt` -- Active production TriPassage v7 (`v11_tiered`) checkpoint: frozen `v6` short-gap weights/fusion + Two-Pass Tiered Settlement with Pass 2 short-gap deferral + synthetic-calibrated 5.2 s long-gap tier (`long_gap_threshold_ms=2400.0` entry/exit). Combined 642-session benchmark: `426 TP / 23 FP (dup=6, wd=0) / 36 FN` (`94.88% P / 92.21% R / 93.52% F1`) vs `v6` `423 / 22 / 39` (`95.06% P / 91.56% R / 93.27% F1`); `100%` recall invariance across paired 10/15/30 FPS; `0.875 ms/step` warmed CPU.
- `pipeline/passage/benchmark/` -- Real/synthetic benchmark runners, replay/audit tools, and experiment receipts.
- `pipeline/passage/review/` -- Real footage review CLI, canonical benchmark manifest, blind labels, and saved observations.
- `pipeline/passage/test/` -- Unit and parity tests (`pytest pipeline/passage`).
