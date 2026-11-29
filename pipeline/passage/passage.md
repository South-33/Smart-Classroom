# Passage

Passage detects doorway entries and exits in real time from the two installed doorway cameras (outside + inside). Its settled events feed downstream tracking and identity attribution (e.g., *"John entered at T, Linda left at T"*).

This document is the primed context window for Passage work. Keep it concise, current, and free of stale run logs.

## 1. Mission, Targets & Constraints

- **Live runtime goal**: Predict doorway `entry` and `exit` events accurately and efficiently on the **Jetson** at **~30 FPS live** (with real-world variable FPS, jitter, and occasional frame drops).
- **Capture rate note**: Historical recordings were captured at **15 FPS** (2 FPS background). You have full permission to inspect and adjust capture/recording cadence (including **30 FPS capture**) if needed to align recording and live inference.
- **Prioritize higher quality with lower complexity.** Keep the Jetson runtime fast and simple (`<= 7 ms` mean / `10 ms` p95 per paired-camera update, zero Passage queue drops, `>= 10` loaded FPS per camera).
- **Deployed control**: **P065** (`pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt`) remains deployed and untouched on Jetson until a verified replacement clears the gates.
- **Scoreboard (frozen real diagnostic suite: `pipeline/passage/review/labels/passage_current_real_benchmark.json`, 267 truths / 245 sessions)**:
  - **P065 baseline**: **232 TP / 24 FP / 35 FN** (**90.63% precision, 86.89% recall**).
  - **First milestone**: **96% precision / 93% recall** (~249 TP, <= 10 FP on the 267-truth suite).
  - **Promotion bar**: **99% precision / 95% recall** on fresh, prediction-blind real footage (>= 200 independently reviewed crossings, >= 102 hard-negative minutes, 3 confirmed attended school days) plus Jetson real-time performance.
- **Scientific rules**:
  - Use only the installed cameras and hardware. Keep Jetson production P065 serving/recording untouched during laptop research.
  - Fit weights, architectures, and thresholds **strictly on synthetic data** on the laptop. Use real footage and labels for evaluation, failure diagnosis, and label-quality verification ? never to fit weights or tune thresholds.
  - Report measured event-level accuracy separately from tooling, speed, or simulator progress.

## 2. Full Permission to Rethink Everything

You have **explicit, permanent permission** to rethink Passage from the bottom up:

- **Architecture & weights**: Redesign or replace any layer, parameter, temporal model, pooling mechanism, feature representation, loss function, decoder, or settlement logic (or edit/initialize weights directly). You are not bound to the current `v46`/`v60` TCN or its training loop.
- **Research**: Read and apply relevant papers and modern sequence/set/tracking/spatiotemporal architectures whenever they offer better generalization with lower complexity.
- **Data & capture**: Redesign the synthetic generator, import or author new 3D animations and scene layouts, adjust recording/capture FPS, and audit/improve real label quality.
- **Diagnose the real bottleneck first**: Before running another large training sweep, ask *why* the model is failing to generalize ? is it data diversity, simulator-to-real distribution shift, missing features, architectural inductive bias, or loss design?

### Operating Mindset: Be Proactive, Bold & Unafraid to Fail

- **Act like the lead researcher, not a cautious assistant.** Do not wait for the user to ask *"what's the biggest blocker?"* or tell you what to try next. Proactively audit the stack, identify the highest-leverage bottleneck, design a decisive test, run it, and act on the result.
- **Be free ? do not be scared of failing, trying bold ideas, or throwing away bad ones.** You have a local GPU; failing fast on a bold architectural or simulator bet is far better than playing it safe with tiny hyperparameter tweaks on a broken design.
- **Prioritize higher quality with lower complexity.** Delete dead code/experiments once a bet is settled, keep the codebase clean, and let real measured evidence (never sunk cost) drive every pivot.
- **Only three hard guardrails**: (1) never fit weights or tune thresholds on real labels, (2) keep Jetson production P065 serving/recording untouched until a verified winner clears the gates, and (3) protect `pipeline/passage/review/` labels and observations. Everything else is fair game.

## 3. Current Bottleneck Audit (Start Here)

Ranked from highest to lowest actual impact based on `p065-current-real-error-decomposition-20261108.json`, `p065-close-direction-error-audit-20261125.json`, and `v17`?`v42`:

1. **#1 ? Architecture & Output Inductive Bias (NOT model size)**: P065 (`418,696` params) encodes each person at frame `t` and immediately collapses **all** people on each camera through `AnonymousSetPool` (`sum/mean/max + 4 slots`) into one 64-dim vector **before** the 1D Conv TCN ever sees time. Because the temporal model never sees individual track trajectories, **71% of real FPs (17/24)** are duplicates (11) or wrong-direction (6) alongside a correct TP for the same person, **49% of real FNs (17/35)** are close same-direction groups (`<= 3s` apart), and bilateral retreats look identical to crossings. Furthermore, two-lane binary heatmaps force arbitrary lane routing without person ownership, and `exit_expert` zeroes out 62/93 features (`[6:68]`). **High-leverage bet**: move to a clean, low-complexity **track-centric / entity-temporal architecture** (per-track continuous-time encoding + cross-track/cross-camera attention or explicit track-pair/event scoring).
2. **#2 ? Synthetic Data Realism & Sim-to-Real Gap**: Procedural/Blender synthetic observations are too narrow and not yet distribution-matched to real detections (missing furniture/tables, sitting/loitering/turning/jumping/spinning animations, true ~5?10% non-X-ray visibility cutoffs, realistic detector jitter/fragmentation, and dynamic FPS jitter).
3. **#3 ? Live 30 FPS vs. Recorded 15 FPS & Continuous Time**: Live cameras run at `forced_fps: 30` while event recording saves at `event_fps: 15` (`degraded: 5`). Any new model must be natively continuous-time (`dt` / timestamps, never frame-index dilations); audit recording cadence can also be raised toward 30 FPS if helpful.
4. **#4 ? Objective & Dev Overfitting**: Do not repeatedly tune checkpoints/thresholds on 32?40 rendered dev scenes; validate on a large, diverse, strictly separated synthetic suite with an event/track-level objective instead of fighting `peak_loss` against focal loss.
5. **Not the bottleneck**: Camera visibility (`31/35` real FNs have visible two-camera fragments) and raw parameter count (`419k` is plenty; a clean track-centric model easily fits the `7 ms` Jetson budget).

## 4. Synthetic-to-Real Indistinguishability & Simulator Audit

The model does **not** consume raw RGB pixels ? it consumes camera-projected **2D bounding boxes, pose keypoints, motion/velocity, and visibility/occlusion**.

**North star**: Make synthetic observations **indistinguishable from real observations** on the signals the model consumes, so the model cannot tell real from synthetic ? then scale variation freely.

### Target Simulator Properties
- **3D map & camera variation**: Build from the 3D classroom and doorway hardware geometry; randomize camera position, yaw, pitch, FOV, and scale around the installed envelope.
- **Rich human & scene diversity**: Vary person height, body scale, walking speed, and animations (walking, stopping, loitering, sitting at tables/desks, standing, turning, jumping, spinning, retreating, close groups, counterflow, and pass-bys). Add realistic room furniture (tables, chairs, obstacles).
- **True camera-projected occlusion (no X-ray vision)**: Project 2D bounding boxes from each camera's actual viewpoint with real depth/obstacle/person occlusion. Only emit a detection when at least **~5?10%** of the person is visible in the camera frustum; model realistic detector noise, truncation, and track fragmentation.
- **Dynamic / variable FPS**: Vary frame cadence dynamically (8?30 FPS, jitter, bursts, and dropped frames) rather than assuming a locked frame rate.

### Current Simulator Audit (`pipeline/passage/training/`)
- **Already implemented**:
  - 3D classroom map and doorway geometry: `classroom_scene.py`, `geometry.py` (camera intrinsics/extrinsics, FOV/yaw/pitch variation, furniture/obstacle definitions, occlusion helpers).
  - Fast procedural multi-FPS world generator: `synthetic.py`, `worlds.py`, `crowded_worlds.py`, `physical_worlds.py` (height/speed/camera/FPS variation, sitting/furniture hooks, occlusion/visibility, cadence jitter).
  - Blender RGB + visible-instance-mask renderer: `rendered_observation_blender.py`, `rendered_observation.py`, `actor_masks.py`, using `assets/human-motion/` (`locomotion.glb`, `gestures.glb`).
- **Known gaps to close**:
  - The Blender path currently uses `Walk_Loop` only and lacks tables/furniture, sitting/jumping/spinning animations, and variable FPS jitter.
  - The procedural path needs a direct distribution audit against real camera observations (box aspect/scale distributions, partial-occlusion cutoff thresholds, detector jitter/dropouts, loitering/retreat kinematics, and 15?30 FPS timing) so synthetic inputs match real inputs tightly.

## 5. Real Data, Visual Inspection & Labeling

All real labels, heldout confirmation batches, and saved source-bound observations live under `pipeline/passage/review/` (protected ? never delete).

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
2. **Why the V17?V42 fine-tuning loop plateaued (now retired)**:
   - Three unseen 15 FPS final tests missed the `+3 TP, <= P065 FP` gate (`V17: 20/0/6 vs 21/0/5`, `V21: 23/1/5 vs 21/0/7`, `V38: 20/2/8 vs 20/0/8`).
   - Repeatedly selecting checkpoints and thresholds on small (32?40 scene) rendered dev sets caused adaptive dev overfitting (`84/1/28` dev ? `20/2/8` unseen).
   - Pure focal fine-tuning of `P065(v60)` reached `100/126` dev TP (`proc_dev 141/14` vs. P065 `132/27`) with near-zero non-negative FP, but simultaneous **bilateral retreats** (one person retreating into the hall while another retreats into the room) spiked entry probability to `0.68?0.74`; heavy `peak_loss` / OHEM suppressed those retreats only by collapsing positive and counterflow recall.
3. **Closed dead ends**: 8-FPS frame-step evolution strategies, hard-freezing P065 spatial/temporal layers, heavy `co_occurring_upsample >= 3`, and setting `overflow_entry_th == primary_entry_th` (causes Lane-1 duplicate FPs on single-person retreats).

## 7. Codebase Map

- `pipeline/passage/scene_crossing.py` ? Streaming causal model (`v46` P065 and `v60` physical-time), feature buffering, and `SceneCrossingRuntime`.
- `pipeline/passage/settlement.py` ? Bounded event settlement and downstream endpoint-track support (identity attaches after settlement).
- `pipeline/passage/features.py`, `track_sequence.py` ? Person/camera feature extraction and track sequence utilities.
- `pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt` ? Production P065 checkpoint (do not modify).
- `pipeline/passage/training/` ? 3D classroom simulator, procedural worlds, Blender renderer, motion assets, and training utilities.
- `pipeline/passage/benchmark/` ? Real/synthetic benchmark runners, replay/audit tools, and experiment receipts.
- `pipeline/passage/review/` ? Real footage review CLI, canonical benchmark manifest, blind labels, and saved observations.
- `pipeline/passage/test/` & `pipeline/passage/test_physical_time_model.py` ? Unit and parity tests (`pytest pipeline/passage`).
