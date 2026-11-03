# Passage

Passage detects anonymous entry/exit events from the existing two-camera perception stream. It is enabled in production; named attendance and live room presence have independent owners. The development rule is **train and calibrate on synthetic data; review and benchmark on real recordings**.

## Runtime decision rules

The model and shared `scene_crossing.py` runtime own these decisions. This section
explains their purpose; the loaded model/profile and runtime snapshot own values.
These are existing settlement choices to evaluate, not evidence of production accuracy.

| Rule | Purpose / evidence |
| --- | --- |
| Causal source-time sampling; stale camera observations excluded; bounded person/history capacity | Keep live and replay inputs comparable without using future pixels. Snapshot reports sample policy, camera age and population caps |
| Camera-local IDs route motion/lifecycle histories; names and appearance are excluded | Reuse perception without injecting identity or cross-camera ReID |
| Directional model scores pass the frozen decoder thresholds/delay and lane reuse policy | Turn temporal peaks into separate anonymous event proposals. Loaded profile owns the operating settings |
| Population/lifecycle support limits proposal counts | Avoid turning detector churn or repeated score peaks into extra people |
| Source departure and destination arrival support confirm direction; unsupported proposals defer then expire | Reject unsupported activity while bounding delay. `recent_support_decisions` reports status/reason and evidence times |
| Entry-source lateral-motion veto, bounded endpoint freshness and long-history stability | Reject corridor pass-bys and stale/reused source support. These hand rules can also cause misses and deserve separate evaluation |
| Balanced counterflow and one-for-one masked replacement handling | Preserve supported simultaneous flows when net counts alone hide them. `recent_support_edges` identifies support origin |
| Bounded FIFO worker; overflow drops oldest pending work and increments counters | Protect live camera freshness and make evidence loss explicit |

Recording acquisition's paired bottom-contact rule is independent of these model
rules. It selects high-rate footage; it does not declare entry, exit or attendance.
For a missing crossing, separate absent observations, a low model score, settlement
withholding and worker drops before changing the model. Support diagnostics are a
bounded live history; retained source observations and frozen-profile replay recover
an older decision when that history has rolled over.

## Model development

### Outcome and quality bar

**Production-ready goalpost:** at least **99% precision / 95% recall** across several candidate-blind reviewed real days covering crowded/close crossings and hard negatives, **decision delay p95 at most 1 second**, and the **7 ms mean / 10 ms p95** Jetson allocation with healthy shared throughput and no Passage drops. Pilot deployments remain provisional until this is demonstrated; an inspected development suite alone does not establish production reliability.

The product objective is useful arrival and departure history: infer whether a person entered or left the classroom and when. Prioritize the correct outcome of an interaction, including someone who starts outside and finishes staying inside. Accuracy on every brief intermediate doorway oscillation is secondary; do not turn that example into a fixed dwell-time rule or the main model qualification task. Genuine departures and later returns still matter. Several different people entering and leaving must remain separate, even when the scene's net population change is zero. Named attendance and room presence have separate owners.

The reviewed benchmark currently labels physical traversals. Preserve those source-bound labels and report their event metrics honestly; they do not establish per-person final-side accuracy during rapid oscillation. Test a changed learning/output target explicitly rather than silently relabeling old evidence. Passage supplies anonymous entry/exit evidence, not persistent student identities.

The current Jetson development allocation is **7 ms mean / 10 ms p95 per paired-camera Passage update**, including observation, feature building, inference, settlement and snapshot. Preserve the shared workload's **29.4 paired FPS, 33.5 ms cycle p95 and 1,700 MiB available-memory reserve**, and require zero Passage drops, no sustained queue growth and at most 50 ms worker lag p95 in busy validation. Measure memory growth without imposing a separate Passage memory cap; current evidence points to compute contention rather than memory pressure. This replaces the arbitrary 5 ms target and reserves capacity for enrollment and other clients. Periodically remeasure contention and event delay when capacity or accuracy changes justify it; these are development goals, not achieved accuracy claims or new routine deployment gates.

A short decision delay is acceptable when it buys useful evidence. Keep it bounded and report it from physical crossing to emitted event; do not wait for an empty scene, track retirement or the end of a recording. The existing delay and model size are implementation choices, not hard product constraints.

Break results down by direction, crowding, close crossings, fragmentation, overlap/hidden gaps and hard negatives. Report misses, false events, duplicates and wrong direction, not F1 alone. A gain that merely exchanges misses for false alarms needs an explicit reason. Scores on selected review windows describe that coverage; broader reliability needs several days and independently selected negative footage, including samples outside the normal metadata filter.

Separate missed crossings with visually confirmed **out-of-FOV evidence in a named camera** from visible-person perception/model/counting failures. Keep those crossings and misses in overall event metrics, and report the camera-coverage category separately. Missing boxes, missing owned fragments or a low model score do not prove that a person was outside the view. Record the role and source-frame evidence in review notes; leave coverage unknown when footage cannot establish it. Neither approximate synthetic optics nor candidate predictions can supply real visibility labels.

### Development loop

1. **Observe:** freeze the current model/runtime and reviewed benchmark. Expand candidate-blind real coverage. Pick a repeated failure worth fixing and look at its pixels, labels and recorded boxes/pose/timing.
2. **Diagnose:** trace what survived perception, person admission, feature encoding, temporal state, model scores and event settlement. State a testable cause and a competing explanation. Separate a weak model score from a good score vetoed by the decoder, missing observations or uncertain truth.
3. **Reconstruct:** build a deterministic procedural world that reproduces the observable mechanism and the unchanged model's failure. Check the model-visible traces against the real case. A synthetic failure caused by different geometry or noise does not explain the real failure.
4. **Vary:** expand physical and perception parameters around that base case, with matched crossings and non-crossings, both directions, crowded/back-to-back motion, track fragmentation and source timing/cadence. Keep the broader mixture and independent seeds so a family cannot teach a shortcut or erase previous behavior.
5. **Change:** make the smallest justified improvement to the world, supervision, representation, decoder or execution. Select epochs and operating settings on synthetic development runtime behavior, then freeze the candidate. Test model capacity when evidence points to underfitting; more parameters or more worlds are not progress by themselves.
6. **Verify transfer:** replay the original real failure and the wider reviewed suite, inspect regressions and compare exact-payload Jetson cost. Keep untouched days for stronger generalization checks once an inspected case has guided development.
7. **Decide:** retain a demonstrated improvement, or record the failed hypothesis and what would make it worth revisiting. Remove rejected active machinery. A useful diagnosis or an eliminated hypothesis is meaningful progress; a training run with no answered question is not.

No model family is required. Compare temporal neural networks, tree models or movement/association logic on the same allowed inputs, real outcomes and compute allocation. The current implementation consumes numeric feature tensors, not pixels, rendered box diagrams, code or text; visualizations are inspection tools. Replace an approach when evidence supports it, explaining the mechanism and tradeoff rather than accumulating modes or patching individual recordings.

Real labels and recorded feature tapes never enter an optimizer, fine-tuning batch, epoch selection or threshold calibration. Real evidence can inform physical reconstruction parameters and perception error envelopes. Generate new procedural observations for training; do not rename a replay of real boxes/poses as synthetic data. Real benchmarks judge progress; synthetic development loss and runtime settlement select epochs and operating settings without tuning on real labels. Extra synthetic benchmark reports are optional diagnostics, not evidence of production quality.

Start model work when a reviewed failure can be reproduced and the suite can expose regressions. There is no minimum session count to wait for. A small diverse suite supports diagnosis; hundreds of easy copies do not establish broad accuracy. Grow coverage by mechanisms and days, not just totals.

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench
.\dev.ps1 validate passage bench --session SESSION_ID
.\dev.ps1 validate passage bench --help
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

The audit checks provenance and source/replay binding without loading a model. `bench` uses the selected production model; specify `--scene-crossing-model` for a candidate. Each report identifies the manifest loaded at the start; reviews saved during a run belong to the next comparison. Compare candidates on one frozen session list. An empty manifest is not a perfect score. Score only explicitly reviewed spans. Additional predictions matching an already matched event are duplicates; predictions in unlabeled spans are not invented false positives. Event scoring measures crossings, not person-association accuracy.

The [October 8 reviewed-observation receipt](benchmark/receipts/current-reviewed-real-20261008.json) recorded 218 matched crossings, 34 misses and 22 false events across 252 eligible truth events: 90.8% precision and 86.5% recall. It covered 248 reviewed sessions, of which 222 qualified for aggregate scores. This is recorded-observation replay, not fresh-pixel accuracy or full-device capacity.

Fresh candidate-blind review on November 2 initially appeared to expose a native-rate hard negative where one outside pass-by produced an entry and exit false pair from short camera-local fragments. Later pixel review of `20261102_072105_2b6ea35e` showed the false entry/exit occurred while a person physically covered and reoriented Camera A: evidence peaks at 7.165 s and 8.432 s fall inside the visible F105-F120 camera move. The historical [fragment-support receipt](benchmark/receipts/fragment-support-20261103.json) therefore remains a record of that trial, not a production precision gain. The session is retained as a camera-manipulation robustness diagnostic but excluded from aggregate fixed-camera accuracy. The real-derived fragment thresholds were removed rather than kept as unearned calibration; no other reviewed session had changed under that guard.

A synthetic-only P036 adaptation is rejected. With P065 initialization, source-function preservation and the unchanged decoder it removed all 15 false events on the 96-world P036 pass-by/emergence family and improved the matched broad synthetic runtime set. However, on the deliberately observation-matched P034 short-gap controls it reduced no-crossing false events from 43 to 19 while true matched entries collapsed from 43 to 15. That is suppression across an input ambiguity, not evidence of better crossing inference, so the candidate was rejected before reviewed-real scoring. The [adaptation receipt](benchmark/receipts/p036-preserved-adaptation-20261103.json) retains the comparison. Keep P065; improve observation fidelity or representation before repeating this adaptation path.

Ten more candidate-blind native-rate November 2 reviews added eight crossings and fully reviewed negative coverage. One entry scored above threshold but expired because its destination count edge landed 300.753 ms before the learned evidence peak, just outside the 300 ms role window. Count edges and 20 Hz model evidence are sampled on independent clocks, so settlement keeps the 300 ms semantic role slack and permits one extra 50 ms model sample only when the destination count increase is fully backed by genuinely new local tracks. The first broad 50 ms trial recovered three reviewed crossings but also opened one candidate-driven pass-by/reacquisition event outside reviewed coverage; requiring birth-backed destination support removes that diagnostic regression while keeping all three recoveries. On the current 267-session reviewed suite the accepted rule has 229 matches, 33 misses and 23 false events across 262 truth events, or 90.87% reviewed-event precision and 87.40% recall. Unlabelled emissions fall from 68 in the exact baseline and broad trial to 67. The [role-edge quantization receipt](benchmark/receipts/role-edge-quantization-20261103.json) retains the broad trial; the [birth-backed timing receipt](benchmark/receipts/birth-backed-role-quantization-20261103.json) owns the accepted comparison. P065 remains the model; this is settlement timing, not a model promotion.

The [full-session pixel check](../../jetson/receipts/video-full-context-20261009.json)
replayed 1,943 pairs from three labeled sessions on the Jetson: five matched
crossings, three misses and five unreviewed predictions. Counts match historical
observation replay on those sessions, but event times and one missed-event ID
differ. One miss formed a proposal that expired; its destination support count
caps at eight and hides further arrivals. Removing this cap recovered three
crossings but added two false events across the matched reviewed suite; precision
fell to 90.2%. The [count trial](benchmark/receipts/support-counts-20261009.json)
is rejected. Inspect those false-event mechanisms before changing settlement.
Another labeled miss stayed below the model threshold, but follow-up pixel
inspection found a wrong same-person track link and inside visibility beyond
its saved crossing interval. Verify that event's timing before treating the low
score as a model failure. Overlapping truth intervals also need timing and person
review. These encoded 960x540/15 FPS recordings do not establish native-camera accuracy.

### Inputs and current direction

Inputs are numeric YOLO boxes/confidence, full-frame pose/confidence/missingness, TrackTrack camera-local lifecycle plus optional tracker-association diagnostics, motion history, camera role and recorded timestamps/gaps/cadence. Local IDs route bounded histories; their numeric values and reviewer's same-person associations are not identity features. The model receives neither pixels nor rendered box diagrams, code or text.

Keep decisions causal and state bounded. Reuse the installed perception stream without ReID, another live vision model or a second tracker. Learning anonymous relations between views is allowed; reviewed same-person links are truth evidence, never extra runtime input. No model family is required: judge temporal networks, trees or movement/association logic by useful real outcomes and the shared compute allocation.

**P065 remains live.** It preserves P048's entry function and uses P063's independently trained exit function. Both are causal six-block TCNs with one shared settlement. Exit excludes direct detector confidence, pose and association fields, but confidence change remains in motion features; it is not purely boxes-only. Upstream confidence filtering/person admission also remain. Entry uses the original features. Component epochs/settings were selected synthetically; choosing the directional composition used inspected real development results. P048 used 952 mixed procedural/control training worlds; P063 used 656 training and 240 independent development worlds, selected at epoch 12 of 48. P063's cache predates strict swept-disk validation: regenerate new training instead of treating that historical source as current.

P065's original comparison recovered 32 missed exits and lost five correct exits while preserving 107 matched entries; false events rose from 12 to 17, mostly duplicates. The wider frozen development comparison later matched 212 of 242 crossings with 21 false events. A goal-only adaptation matched 213 with 20, exchanging six gained and five lost exits; this does not justify promotion. These are historical inspected-suite results, not the current manifest's score or production qualification. The [comparison receipt](benchmark/receipts/passage-box-streams-20261005.json) owns frozen scopes, exact payloads and regressions. Prioritize observation fidelity with the retained architecture/recipe as the first transfer test; the experiments below have not established capacity as the main cause.

Inference is already live: each paired update advances bounded state without waiting for track retirement or replaying a whole clip. The TCN carries 126 prior updates, about 6.3 seconds at nominal 20 Hz; lower source cadence extends the elapsed span. Both directional branches advance in one compiled call with batch/streaming parity. Motion-qualified settlement still has hand rules; simpler learned emission remains an experiment.

Epoch selection normally uses synthetic development loss; complete synthetic runtime settlement has also been tested for selection. Calibrate operating settings through production `SceneCrossingSettlement`, including endpoint lifecycle, support, counting and flush. Decoder peaks alone overstate usable events. Feature caches bind simulator/generator/encoder sources and endpoint edges. Calibration prepares score-independent transitions once, then runs pairing, capacity, vetoes and deferred settlement through the shared owner for each setting. A retained local comparison reduced 17.88 to 6.53 seconds with identical settings and all 5,040 world-setting event results; this is a calibration workflow gain, not faster live inference.

Reviewed-real evaluation batches the known causal TCN after capturing the production feature clock, lifecycle and flush actions, then replays shared bookkeeping/settlement in source order. Other model families retain streaming evaluation. The 230-recording parity check preserved every session's metrics, emitted decisions, evidence clocks and support counters; confidence differed by at most 0.000001. Local batching never applies to the live worker or makes real data a training input. Execution uses NumPy float32 packing and a frozen TorchScript graph; preserve batch/incremental equivalence when changing it. The installed directional step graph also applies `torch.jit.optimize_for_inference` after freezing. An October 12 Jetson A/B kept the exact output hash while reducing isolated step CPU about 9-11%; a matched live restart reduced Passage inference mean about 5.4% with zero dropped batches. This is a runtime-only graph optimization, not a checkpoint/model change. TorchScript and this optimizer are deprecated upstream, so any future Torch/export/compile migration must re-run incremental parity and device timing rather than assuming this optimization carries forward. An October 14 runtime specialization also bypasses person encoding and anonymous set pooling only when the complete person token mask is empty; those features are algebraically exact zeros in that case, while camera metadata, every 20 Hz temporal update, heads, decoder and settlement still run. Mixed empty/populated parity kept logits and the full recurrent ring exact; on the Jetson the empty step fell from about 2.10 to 1.24 ms while populated fallback added about 0.03 ms. A matched quiet live restart reduced Passage model time from about 2.79 to 1.74 ms/step with zero drops. This is compute removal, not observation skipping or a camera-throughput claim.

Exact-payload off-path Jetson P065 replay beside live services measured crowded whole-worker cost at 3.87 ms mean / 5.76 ms p95 and above-slot-capacity observations at 4.28 / 6.10 ms, excluding queues and the first 20 updates of each of six synthetic worlds. A later quiet 30-second live check kept about 30 paired FPS with zero drops/queues, but rolling worker p95 reached 10.8 ms. Scene-load medians were zero: neither check establishes busy-scene or enrollment headroom. Keep the 7/10 ms allocation and remeasure shared contention when the room is busy. Earlier [contention probes](benchmark/receipts/passage-goal-worlds-20261004.json) show spare camera-cycle time is not freely available compute; enrollment was not exercised. `pipeline/runtime/config.json` selects the model; `status` reports its actual path.

Saved label seconds are video time; emissions use capture time. Apply the evaluator's frame-to-capture interpolation before comparing delay. P065's matched-event p95 delay is bounded between 0.68 and 2.74 seconds by reviewed intervals; six events are certainly over one second. These bounds exclude live queues and do not meet the one-second production target by assertion.

The [motion work-reuse check](../../jetson/receipts/passage-motion-work-reuse-20261018.json) preserved all 1,324 emitted feature frames and retained motion histories across 1,378 recorded synthetic observation pairs. Reusing current-box clamps and removing redundant scalar helper calls reduced whole-replay Jetson CPU by 3.1% (0.15 ms per pair). This is an isolated CPU saving, not a live FPS or accuracy result.

### Reconstructing useful synthetic worlds

One independent physical world owns motion, collision and crossing truth; two camera observations feed production tracking/pose matching and the same runtime features. Boxes and pose must describe the same body/view. Real evidence informs generic physical/error mechanisms, never a replay of someone's recorded boxes or trajectory renamed as synthetic training.

The recovered [classroom reference](training/scenes/classroom/scene.json) retains the supplied 8 × 8 m room, 1.8 m hall, 1.44 m doorway, 18 cm fixed glass panel, [cleaned GLB](training/scenes/classroom/classroom.glb) and room/doorway photos. `reference_classroom()` loads shared solids and lens origins. Navigation subtracts floor-level wall/glass/furniture; camera rays use opaque volumes only. Glass blocks people and passes sight. Imported glTF is Y-up, mapped to Passage as `(x, -z, y)`; use referenced vertices for bounds because the supplied export repeated the whole vertex array per mesh. Preserve the source lens frame: both lens fronts are on the room side, with B looking through glass. Current reported yaw overrides old mesh names; FOV/pitch remain unmeasured assumptions. The source's full-height opposite hall wall conflicts with the balcony/parapet photo; its height is uncertain.

Optional `hallway_extent_x_m` and `hallway_depth_m` extend the floor/opposite wall together, preserving room/door/glass/mount and the L-shaped floor. Source assets keep their supplied dimensions. Independent goal-world probes found the short hall underrepresented destination-side exit observations; a longer hall with different circulation improved coverage without forcing camera visits. Those coupled assumptions are not measured site frequencies or model gains. No solid/floor contacts appeared in the sampled connected-body audits, which do not prove continuous mesh collision freedom. The [receipt](benchmark/receipts/passage-box-streams-20261005.json) retains matched controls, sources and limitations.

The owner reports sliding the door away from the camera-side handle only far enough to pass. `reference_classroom(door_opening_m=...)` leaves the gap at that jamb; its transparent, collidable panel uses the fixed glass plane/thickness as an explicit rough assumption. Vary partial/full openings and keep paths outside either camera's view. Independent goals/routing own traversal; do not require a camera-visit waypoint, paired visibility or discard physical targets. Dynamic door operation/frequency are not yet implemented or calibrated.

[JuPedSim 1.4.2](https://www.jupedsim.org/v1.4.2/_modules/jupedsim/models/collision_free_speed_v3.html) already owns offline routing and pedestrian spacing. Dense families use 6–16 people with independent starts/goals, destination waits and subsequent tasks; completed trips remain in the world. Current goal horizon is 2–30 seconds, with at most 30 people and 16 subsequent goals. Keep ordinary room/hall activity, seated controls, turnbacks, counterflow and repeated trips. Goals allocate intentions, not guaranteed crossings. Report completed and unfinished tasks. `dev.ps1 setup` installs the development-host `simulation` extra.

Validate swept body disks against each other and the actual floor/furniture before projection/truth. Goal switches exposed solver overlaps; timestep, clearance and alternate-solver probes did not reliably eliminate them. Reject/resample an invalid world within its task family, at most eight attempts; do not repair paths or force labels. Separately validate articulation and task completion. Larger routing margins and arrival tolerance did not reliably fix crowded near-jamb stalls. Disk clearance, square-jamb approximations and sampled limb audits have limitations; they do not establish full-body continuous collision correctness.

Establish sequence fidelity before broad variation: ten selected real diagnosis windows versus ten independently simulated goal worlds, inspected through time. Compare equal-duration ongoing activity, retain pre-window state, and separate startup/source cadence from observer behavior. Inspect per-camera crop/scale/motion, estimated joints/confidence, track continuity and handoff together. Exclude filenames, absolute clocks and raw ID values from separability inputs. A ten-world comparison is diagnostic, not distribution-wide realism or production qualification; use averages/spread later to check coverage.

The retained evidence identifies these priorities:

- **Near-door observation:** both analytic and goal curricula underrepresent large clipped bodies. Quadrupling native worlds retained the narrow-box/low-confidence envelope. In the actual 952-world cache, only two worlds had five or more inside samples combining a large near box, high detector confidence and uncertain hips; eleven of twelve inspected truth-owned exits had that combination. Different selection/partial ownership make this a coverage warning, not a calibrated domain-distance measure.
- **Temporal estimation:** synthetic traces contain exact confidence plateaus and hidden-joint coordinates pinned to edges at 0.001. Changing detector confidence changes tracker admission and population/churn. Confidence, crop, pose errors and tracking must be checked jointly. Slower capture gaps are not fixed by nominal video FPS.
- **Crowded streams:** all P048 training worlds had at most three crossings; real recordings had up to fourteen, but only four within one 6.3-second context. Different durations/selection motivate longer ongoing worlds without proving the neural window is too short. Match visible population/continuity, not just actor count. Background identity need not persist, and a source track may linger while its person is already outside.
- **False events and competition:** background occlusion/reacquisition can provide anonymous count support during a genuine exit; a near-lens hand can become a person box. Extra peaks and queued proposals can consume a later person's arrival. Trace neural score, motion and selected support together with matched true crossings; reviewed IDs can switch people. Lifecycle “observable” flags describe an endpoint-window contract, not whether a live model can observe a crossing, and must not discard truth.

The active observer still uses sampled body points, heuristic box-overlap occlusion and procedural detector/pose uncertainty. The connected-depth preview is a separate diagnostic; its boxes are not active training observations or measured YOLO behavior. Coarse furniture prisms ignore open desk legs. Tracker-retirement/reacquisition controls deliberately use the isolated detector profile so their authored blackouts test fragmentation; retain broad uncertainty in ordinary independent worlds. Keep useful controls until the rendered observation route proves a replacement.

Use one fixed base seed/specification to reproduce a generic failure, then vary it with matched crossings/non-crossings and independent train/development seeds. More extreme physical/camera/error ranges can change projected distributions nonlinearly; symmetric knobs do not preserve a feature average. Bind simulator/generator/encoder/assets and invalidate caches on changes unless complete observation/feature/supervision parity establishes reuse. Group all camera variants of one physical world in one split.

### Observation fidelity plan

The strongest observation-fidelity path is now implemented as **independent physical route → camera RGB → configured production detector/pose/tracker → numeric Passage tape**. RGB is an offline intermediate; Passage still receives numeric observations and incurs no added live vision work. This reuses the actual estimator instead of expanding hand-written rules for its boxes, confidence, hidden joints and dropout. The current single-route pilot proves transport, not rendered-person transfer or a replacement for the active training observer. Unrealistic materials, bodies or lighting can still make the frozen detector fail differently from real footage.

Two audits explain why more randomness alone is insufficient. In the owner's green-person preview, depth rendering blocks 3,426 of 5,060 body pixels; 32 visible lower-body pixels keep the visible rectangle tall. The active training observer does not use that depth renderer. In the same independent world, procedural waving changes one ground-truth forearm segment from 0.141 to 0.295 m. Replace position-only articulation with a fixed-length rig before broad motion variation. The [existing receipt](benchmark/receipts/passage-box-streams-20261005.json) retains these audits and the partial-door control; neither is a trained-model result.

| Domain | Faithful contract and gaps to address |
| --- | --- |
| Room and door | One metre-scale asset owns navigation solids and rendered surfaces. Wall/header/frame/furniture block sight; fixed and sliding glass block walking while transmitting light. Model a sliding panel and passable gap consistently, including handle-side opening, waiting and partial/full openings. Shared door motion remains unimplemented. Distinguish measured placement from uncertain hall depth, parapet height, furniture and lens calibration. |
| Tasks and traffic | Independent starts, destinations, waits and subsequent goals drive long ongoing sessions with several entries/exits, turnbacks, convoys, counterflow and unrelated activity. Keep stalled/unfinished tasks and genuine one-view crossings. Class occupancy and other people do not determine the subject's label. Current goal horizon is capped at 30 s; multi-goal support exists but does not establish realistic long-session coverage. |
| Bodies and actions | Vary height, proportions, width, clothes and carried objects coherently. Root displacement/speed drives stride; fixed bone lengths, joint limits, planted stance feet, foot lift and smooth heading changes constrain articulation. Separate travel direction from body/head direction for backward/sideways motion, looking around, spins and tilt. Sitting/standing, reaching for the handle, leaning, crouching, running and jumping are separate bounded actions; current stress formulas are not faithful animation. |
| Collision and visibility | Validate swept floor/body clearance and near-contact articulated limbs, furniture, floor and doorway. Rasterize actual surfaces with depth and frustum clipping; bodies occlude bodies by depth, not rectangle overlap. A box can span disconnected visible pieces. Skin/clothes/props contribute to silhouette. Navigation disks and sampled mesh checks alone do not prove continuous body validity. |
| Optics and appearance | Use a physically valid paired mount, per-lens intrinsics, height/yaw/pitch/roll, image edges and consistent lens distortion. Vary daylight/room lighting, shadows, backlighting, clothes and backgrounds. Include exposure-related blur, noise and source compression when evidence warrants them. Camera A's MJPEG and B's YUYV differ; recorder encoding is a separate effect. Use known 7/8 ms target shutters as a starting reference, not 1/FPS exposure or a fitted light distribution. |
| Capture and delivery | Evaluate the moving world at each camera's capture time. Model independent monotone frame clocks, phase offset, FPS variation, jitter/drift, omitted frames, repeated stale frames and bounded delivery delay. Preserve capture time, processing order and freshness separately. Recording replay reads each camera's source time from `timing.jsonl`; generic video without recording timing falls back to frame cadence. Neither reproduces live capture queues or worker drops. |
| Perception and tracking | Freeze the existing detector/pose weights, 384×640 preparation, decode/threshold policy, pose schedule/matching and TrackTrack configuration. Keep measured candidates, uncertainty, false positives, duplicate boxes and pose failures. Let occlusion/gaps cause actual tracker loss/reacquisition/ID switches; do not impose the true actor ID, repair output with masks or drop a model box just because truth is hidden. Simulator visibility and estimator confidence are different quantities. |
| Truth and variation | Physical traversal and interaction outcomes own labels, including repeated trips and no-crossing activity. Visibility diagnostics remain separate from total crossing truth. Keep every camera/lighting variant of one physical world in one train/development split; twenty views are twenty observations, not twenty independent worlds. Bind assets, versions, clocks and generator sources. |

Reuse [JuPedSim's existing speed/steering model](https://www.jupedsim.org/v1.4.2/_modules/jupedsim/models/collision_free_speed_v3.html) for navigation and crowd spacing. Prototype rendering uses [Blender EEVEE](https://developer.blender.org/docs/features/eevee/), which prioritizes animation render time. `dev.ps1 validate passage render` now owns the offline route from rendered RGB through the configured production detector, shared TrackTrack/pose owner and installed Passage runtime. The [human-motion catalog](training/assets/human-motion/catalog.json) retains 27 selected clips from Quaternius's free [Universal Animation Library](https://quaternius.itch.io/universal-animation-library) and [Library 2](https://quaternius.itch.io/universal-animation-library-2), including walking/jogging/sprinting, jump phases, sitting transitions, interaction and gestures. Both selected exports share the same 65-joint rig; authored channels and referenced buffer bytes are unchanged. The included pack licenses explicitly specify CC0. They are wired only into this offline observation pilot, not the active synthetic training observer. Their mannequin appearance and absent dedicated backward/turn clips remain gaps; clip names alone do not prove usable motion or detector realism.

Owned-trajectory render specs can also carry a physical actor height. Blender measures the imported renderable body at the clip start, uniformly scales it around the route root to the requested metre height, and records source, requested and rendered height in the manifest. The decision tail now extends the camera clock without extending the physical actor lifetime: once the owned actor path ends, the actor is absent from RGB instead of being frozen at its final pose while Passage settles delayed evidence. A full-resolution height-aware P037 verification retained 41 actor-present frames followed by 12 actor-absent tail frames, no runtime observations in that absent tail, root error below `3.7e-7 m`, and one correct P065 exit. This transfers two physical-world contracts into RGB without changing default non-trajectory renders; body proportions, clothing and shape still need independent variation rather than treating height scaling as a complete body model.

The first [rendered-observation pilot receipt](benchmark/receipts/rendered-observation-pilot-20261103.json) proves one controlled entry and one controlled exit at 1920x1080/15 FPS. The same frozen P065 emits the expected direction on both after actual detector, TrackTrack and top-down pose processing. The 3.2 s clips took about 70.2 s and 74.0 s to render, or roughly 0.043-0.046 useful seconds per wall-clock second on this laptop. A same-route 640x360 exit produces nearly the same final event and score, but its outside track forms 267 ms earlier than at 1920x1080. Keep 1920x1080 as the observation-fidelity default; 640x360 is an explicit coarse-sweep mode whose edge-sensitive findings must be reconfirmed at full resolution. The supplied doorway photo also contradicts the GLB's full-height opposite hall wall, so rendering now uses an explicit 1.05 m parapet assumption and a separate bright exterior backdrop without changing room lighting. That geometry correction keeps the normal entry stable, but exterior appearance is not harmless: on the same full-resolution exit it moves outside track formation from a 400 ms to a 200 ms handoff gap and observations from 39 to 46 while the expected exit remains correct. Treat backdrop appearance as an explicit uncertainty, not calibrated photometry. Reports bind the actual selected runtime artifacts and source state and expose source/destination detection and track handoff timing directly. Short clips with less than the fixed decision delay plus one model sample after physical crossing remain geometry/perception diagnostics, but the harness does not call event absence a model miss. This proves plumbing only: room appearance, furniture, camera calibration, body/clothing variety, busy traffic and longer sequence fidelity remain open.

The first targeted reconstruction also explains why this route is not ready for training. The reviewed `20261102_154149_abbea579` exit miss ends with a 39-pixel-wide, 0.27-frame-height inside-camera sliver at about 0.20 detector confidence and only two usable pose points. Moving the rendered walk laterally toward the same image edge still leaves a 344-367-pixel-wide, 0.64-0.66-frame-height mannequin at the last late detection, then crosses a detector cliff where that edge observation disappears instead of shrinking into the real envelope. Route position and the exterior correction therefore do not reproduce the miss. An earlier pitch/FOV diagnostic is invalid as calibration evidence: it mixed 960x540 review-video pixels with the 1920x1080 Passage source coordinate space and relied on an unverified visual landmark. Its raw -5 degree render only shows sensitivity; it lowers detector confidence but makes the retained edge box wider. Keep FOV and pitch uncalibrated until verified scene landmarks are matched in one coordinate system. Exact source-frame review shows the real person shrinks smoothly while walking out through the left image boundary; no door/glass panel cuts them off. Improve route geometry, body/appearance and camera/optics fidelity before training on this path; do not compensate with hand-authored confidence or dropout.

The procedural observer now has a separate, synthetic-only regression for the same higher-level motion mechanism. `P037` varies an inside-camera approach/left return followed by one physical exit; `P038` uses the same approach/return ranges but remains inside as a no-crossing control. Neither family copies recorded boxes, confidence, pose, timing or identity, and neither forces visibility or detector dropout. Frozen P065 reproduced the exit weakness on two independent 32-world P037 samples (10/32 and 8/32 detected), while the paired 32-world P038 control produced zero false events. A balanced P065-initialized adaptation with 64 train and 32 independent dev worlds per family, LR 2e-4, source-preservation weight 0.25, 12 epochs and the unchanged decoder was rejected before reviewed-real scoring: on the frozen paired gate it remained exactly 10 TP / 22 FN on P037 and 0 FP on P038. Lower synthetic dev loss without runtime recovery is not a Passage improvement. Keep these families as regression evidence and do not repeat the same fine-tuning recipe without a representation or observation change. The [P037/P038 receipt](benchmark/receipts/p037-p038-preserved-adaptation-20261103.json) retains the source-bound comparison.

A fixed-height MPFB diagnostic initially appeared to reproduce one P037 miss after full-resolution RGB and production perception, but that interpretation is retracted. The diagnostic mesh was about 1.651 m tall while the owned P037 actor height was 1.542 m, so the render did not carry the full physical world. After actor-height transfer was added and the same world was rerendered at the owned 1.541979 m height (actual rendered height 1.541979 m), the root path stayed within `3.6e-7 m` of the owned trajectory but P065 emitted a confirmed exit at peak 0.467 instead of remaining a miss. Earlier owned-trajectory renders also held the actor visibly at its final state during the decision tail; the shared owner now removes the actor after its physical lifetime. The fixed-height three-world and independent 2+2 cohorts therefore remain renderer sensitivity evidence only; they do not qualify physical-family transfer. A rerender of the same predetermined independent 2+2 cohort with owned height and lifetime transferred produced 2/2 P037 exits and 0/2 P038 false events, but the neural exit peaks overlapped: P037 was 0.647/0.578 while P038 was 0.596/0.616. Physical support/settlement, not a clean score separation, is the decisive discriminator for these matched controls. The procedural P037/P038 evidence is still valid: on a fresh 64+64 runtime gate P065 detected only 20/64 P037 exits while producing 0 false events on 64 P038 controls. Body height and actor lifetime are first-order observation variables for this edge case. The [rendered P037 receipt](benchmark/receipts/rendered-p037-mpfb-reproduction-20261103.json) retains the invalidated fixed-height result and the corrected cohorts. Do not repeat exit-expert adaptation from the rendered 2+2 cohort; first diagnose support timing on procedural P037 misses and render a predetermined subset of those misses under the corrected physical contract.

Use root-motion distance to match clip phase/playback to simulated travel, applying world translation once. Blend starts/stops, turns and actions on a fixed-length rig and validate contact after body variation. [MakeHuman/MPFB core human assets](https://static.makehumancommunity.org/mpfb/faq/build_other_chargen.html) and [its standard rig/IK](https://static.makehumancommunity.org/mpfb/docs/characters/rig.html) are candidates for more credible bodies/clothes; retarget only when the pilot needs a different rig. Own the thin route-to-clip/contact controller, clocks and tape adapter. [BlenderProc](https://dlr-rm.github.io/BlenderProc/docs/tutorials/renderer.html) supplies camera/segmentation references and a more expensive ray-traced alternative. Masks/depth and projected skeletons diagnose physical visibility; actual YOLO outputs supply training inputs. [YOLO pose outputs](https://docs.ultralytics.com/tasks/pose/) contain estimates/confidence, not binary geometric visibility.

Keep the eventual generator interface to one seeded specification through the existing Passage front door: duration/population, entry/exit task counts and repeat waits, background/seated activity, action mix, and physical/camera/capture variation with views per world. Action controls select actors/episodes, then play constrained clips; they are not per-frame landmark noise. These controls are a design contract, not a new implemented CLI. Requested crossing counts allocate goals; report completed physical crossings and unfinished tasks rather than forcing paths or editing labels to meet a quota. Camera variants reuse a world's motion, while body/collision/door changes require resimulation or renewed physical validation. Useful independence comes from new worlds, not additional views of an unchanged walk.

1. **Prove the observation route at busy-world scale:** single-actor entry/exit plumbing is proven. Next use one independently simulated busy 30-60 s world, two cameras and a few valid camera variants. Check full/partial body occlusion, wall versus glass, near-lens/image-edge crops, ordinary fixed-length gait and source clocks. Separate cold start from steady rendering/perception and measure peak memory. Use 640x360 to search broad route/camera space cheaply, but rerender selected edge cases at 1920x1080 before drawing observer-fidelity conclusions; improve the roughly 0.043-0.046x full-resolution render rate without changing observations.
2. **Close sequence gaps:** compare ten independent worlds with the ten selected real diagnosis windows through time, including repeated crossings, sitting/background activity, close convoys, gaps and one-view misses. Inspect joint crop/motion/confidence/pose/lifecycle patterns, not marginal averages alone. Correct generic causes on unchanged seeds before adding extreme variations. The real examples remain diagnosis-only; resemblance alone is not the model qualification.
3. **Test transfer:** regenerate independent synthetic training/development observations from the improved owner. Hold the Passage architecture and training recipe fixed first; select epochs and calibrate on synthetic only. Freeze the current real manifest and replay baseline/candidate on the same recordings, reporting gained/lost events, false events, direction and delay. Revisit model shape if this experiment points there.
4. **Scale and simplify:** cache physical root/rig/door states once and derived numeric tapes separately, reuse a warmed renderer/perception process, batch stateless inference within the host memory budget and replay tracking in source order. Expand camera/body/task variation after fidelity is demonstrated. Then replace the old observer at its existing owner and remove rejected/unused routes; retain source-bound controls in Git/receipts rather than building parallel production modes. Benchmark the Jetson when the live Passage payload changes enough to justify it.

### Experiment memory

Keep costly, actionable lessons here; protocols, exact trial inventories and scores belong in receipts. Historical development results are not current benchmark claims.

| Mechanism | Retained lesson and revisit condition |
| --- | --- |
| Per-track state, live/lost partitions, all-pairs and role-conditioned pooling | Improved some synthetic behavior but did not establish a real replacement. Revisit after reproducing lost history or a relation the existing representation cannot preserve. |
| Counterfactual camera mixing | Useful unrelated-activity negatives; suppression fine-tuning lost crossing recall. Preserve corresponding true crossings and test the transfer tradeoff. |
| Reusable event lanes | Improved close/multiple crossings; duplicates remain. Preserve close-event capacity when changing emission. [Sep 29 comparison](benchmark/receipts/passage-continuous-scene-crossing-review-20260929.json). |
| Set loss and ordinal multiplicity | Set loss lost lane persistence/recall; ordinal targets starved the second lane. Revisit with a denser objective preserving simultaneous events. [Set loss](benchmark/receipts/passage-setloss-rejection-20260929.json), [ordinal](benchmark/receipts/passage-ordinal-multiplicity-rejection-20260929.json). |
| Goal-driven and lived-in observations | P048 improved transfer at unchanged architecture. More worlds or closer box marginals later lost recall; coupled pose/calibration changes did not isolate one cause. Match crop, joint estimates and temporal handoff with positives/hard negatives before scaling. [Oct 4 evidence](benchmark/receipts/passage-lived-in-worlds-20261004.json). |
| Movement expert, GRU and simpler sequence output | Movement fusion/distillation, a matched smaller GRU and causal blank/entry/exit sequence trials regressed on real recordings. Reject those implementations, not their entire model families. Revisit a reproduced architecture/supervision failure with matched independent activity. [Oct 4](benchmark/receipts/passage-lived-in-worlds-20261004.json), [Oct 5–6 trials](benchmark/receipts/passage-box-streams-20261005.json). |
| Input exclusions | Removing remaining confidence change lost recall; zeroed confidence/association weights regrew when unfrozen. Preserve intended masks during optimization and verify invariance after training. Boxes-only is a hypothesis, not a proven simplification. |
| Fresh curricula and more training | Near-door, side-object, convoy and goal-only trials mostly traded missed crossings for fewer false events; more steps overfit fixed samples. The small goal-only gain did not justify promotion. Diagnose/reproduce observer errors before repeating volume or capacity bets. |
| Full-settlement selection and calibration | Production settlement avoids overcounting neural peaks, but better synthetic settlement did not guarantee real recall. Uncapped population support added false events. Revisit counting only with matched perception churn, close positives and corresponding supervision. |
| Counting vetoes and “observable” supervision | Chronological support, repeated-ID credit and newer-source vetoes lost genuine synthetic events; causal-support supervision on side objects lost useful real outcomes. An old proposal can spend arrival support before a correct peak. Improve proposals/support competition together while retaining physical-truth targets. |
| Confidence, crop and procedural projection | Global confidence changes altered churn; joint-only confidence changes, denser rays and envelope clipping did not resolve transfer. Correct physically shared bodies/camera estimation before cosmetic distribution matching. The rendered-camera pilot owns the next test. |
| Short-gap controls and low-rate recordings | Abstract paired controls can have identical tapes with different truth; that is not equivalence under newer physical visibility. Slowdown cannot recover absent frames. Avoid general impossibility claims; retain ambiguous/rate-limited cases as diagnostics. |

The synthetic specifications in `pipeline/passage/training/reconstructions/` are development inputs, not current real-session truth. Git owns retired comparison code.

Off-path Jetson benchmarks generate synthetic tapes on the development host and replay them on ARM; JuPedSim/rendering dependencies do not belong in the live engine. Worker cost includes features, inference, settlement and snapshot; report queueing, tape IO and startup separately. The resource policy permits one heavy training/benchmark job, bounds threads/workers, and accepts `SMARTCAMPUS_PASSAGE_DATASET_WORKERS=1` for a quieter run. Projection batching changes require full observation/feature/supervision parity, including clipped bodies, furniture and mixed cadence.

## Recording review

### Camera geometry and selection

Both cameras are mounted at head height beside the doorway. Review navigation selects recorded boxes with `bbox.y2 >= 0.95 × source_frame_height`, paired within two source seconds. This is a candidate filter, not a physical rule: the doorway can permit genuine crossings outside one view, and detector failures can also prevent contact. The selected suite therefore conditions coverage on paired contact; expand candidate-blind footage outside the filter to assess those misses. An outside passby plus seated people inside does not qualify if the inside boxes never reach the bottom.

Paired contact is necessary for this selection rule, not sufficient evidence of crossing. A nearby seated person's box can also reach the bottom while an unrelated person passes outside; keep that as a useful negative control.

Entry may be visible in both cameras simultaneously. Exit more often has a brief hidden interval. Neither simultaneous visibility nor disappearance is required to label a crossing. Back-to-back people and repeated crossings are separate events.

The metadata filter keeps context around qualifying episodes and checks neighboring contact metadata at file edges. Contact elsewhere in a file cannot qualify an unrelated window. Its resolved windows go directly to the encoder; preparation must not reintroduce unpaired file-edge windows. Refresh older neighboring indexes from available metadata before treating them as unknown. Filtering does not create negative truth or prove exhaustive recall. A physical recorder file is a storage boundary, not a semantic crossing boundary. Fetch neighboring footage or defer when an event is clipped.

### Review loop

For a review/labeling request, follow this loop. Inventory and completion come from the CLI, not this document.

1. Check `.\dev.ps1 jetson passage-review status` once. Use the requested day, otherwise the oldest pending day. `inspect` lists ready cached footage; use it first.
2. Keep `.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch` running in a background terminal. It refills the buffer as saves retire packages, so reviewing does not wait for each download. It exits when the day is complete and the local buffer is empty; a full buffer waits for reviews.
3. Use the returned video, image pages, or both. Video shows motion; images help compare exact frames and close details. Resolve unclear crossings, then save ready sessions together using the example below.
4. Finish one day at a time, commit/push completed labels to `main`, and report coverage. Continue only within the requested scope; stop the background pull when finished.

One package owns each review's source frames, media and saved labels. Pull and inspect return the same instructions for video and images; they are views of one task. The video packet includes the image command, and image pages include the video path. Pull joins retained windows in one encode. `inspect --session ID --format image` returns chronological paired frames, 12 per page; add `--sheet` to write those same frames as one chronological contact sheet for fast scanning. Open frames in order and follow the returned next-page command. Switching views does not create another label set or require another download.

Ready review items expose per-camera source FPS, the minimum source FPS and whether that rate clears the 10 FPS aggregate floor. Prefer aggregate-rate sessions when expanding production accuracy evidence; lower-rate sessions remain diagnostic and should not crowd out native-rate review.

Review uses the recording timing reader and the manifest's index filename, with
`timing.jsonl` as the older-session default. Video and image review share crossing
rules. The separate native-video viewer diagnostic uses those rules too; its
video-only tool requirement does not restrict normal review.

Review timing comes from the recording's saved timestamps and frame bounds.
The device's current timezone or NTP state cannot validate old footage and does
not block its review. Source binding and timing checks still apply when saving.
An owner move can update review paths only after the session ID, camera filenames,
sizes and SHA-256 hashes match. Saved findings and review provenance stay intact.

Use `refine --session ID --start S --end E --inspection-fps 8` to replay an unclear section. S/E are player seconds in the chosen media; `--media` selects another clip/refinement. Video and image inspection accept density `1|4|8`, excerpts and normalized `--crop X Y WIDTH HEIGHT` zoom. Four source frames/sec is the default for a 1 FPS video consumer, not a measured accuracy optimum; slowdown cannot recover missing source frames. Run `passage-review --help` for command options.

### Labels and saving

**Left is outside; right is inside.** Label one entry/exit per physical traversal, including close people and repeated crossings. Metadata selects footage, not crossing truth or same-person matches. Inspect pixels; use CLI packets rather than package/clock sidecars, candidate predictions or custom parsing/extraction scripts. Report missing capabilities instead of modifying the harness during labeling.

The burned-in **F N** means original source frame N: label it with integer `start_frame`/`end_frame`. Session ID identifies the original paired recording. The counter survives trimming, slowdown, zoom and image extraction; player time and image indexes are not source frames. Equal bounds mark one frame; a wider interval expresses uncertainty. Save validates media/source binding and normalizes through recorded timing, with no clock lookup or arithmetic by the agent. Sampling can skip numbers; omitted gaps stay unlabeled. Fetch neighboring footage with `pull --session ID`, or defer a clipped crossing.

Optional `tracks` contains `{ref,start_frame,end_frame}` segments visibly belonging to the crossing's person, including matched ID switches. These ownership bounds can extend before/after the crossing. A tracker can switch people without disappearing: split ownership by frame, or repeat a reference for separate portions of one person. Bare IDs are rejected because they claim a whole lifetime. Leave uncertain identity portions unassigned; a clear crossing still earns a label. Notes/details hold useful observations; `count` handles inseparable groups.

Save inline from the current PowerShell process:

```powershell
$json = @'
{"sessions":[{"session_id":"SESSION_ID","media":"CLIP.mp4","decisions":[
  {"truth":"entry","start_frame":120,"end_frame":150,"tracks":[
    {"ref":"T1","start_frame":100,"end_frame":128},
    {"ref":"T4","start_frame":130,"end_frame":155},
    {"ref":"T7","start_frame":156,"end_frame":190}
  ]},
  {"truth":"entry","start_frame":160,"end_frame":180,"tracks":[
    {"ref":"T2","start_frame":152,"end_frame":165},
    {"ref":"T4","start_frame":166,"end_frame":195}
  ]}
]}]}
'@
.\dev.ps1 jetson passage-review save --decisions-json $json
```

This example has two people entering: the first switches T4 to T7; T4 later belongs to the second person. Substitute visually verified references/bounds. Add more sessions to the same batch. Decisions inherit session `media`; override it for another clip/refinement. Cached multi-clip packages need `reviewed_media` listing every watched original clip.

For wholly watched negative media, use `{"truth":"no_crossing","whole_clip":true}`; otherwise label only watched absence intervals. Defer unclear evidence with `{"action":"defer","reason":"insufficient_evidence","whole_clip":true}`, or explicit bounds for a smaller span. Whole-clip absence requires watching the whole retained video or every image page. Never label an omitted gap.

Across a native `powershell -File` boundary, raw JSON quotes can be stripped; use `--decisions FILE` or `--decisions -` with stdin instead. Save checks frame/media/track bounds locally before contacting Jetson; use it directly rather than maintaining a separate Python checker. It retains labels and anonymous observations, updates the ledger/canonical benchmark, then deletes disposable review pixels. Failed saves preserve footage. Do not update ledgers manually. Existing timestamp/normalized labels remain readable; incorrect identity links need visual correction.

### Evidence ownership

The Jetson recorder owns original footage retention. Review saves do not delete that archive. Retention reads canonical saved review state and protects its source footage, including deferred cases; empty drafts have only their active lease. See [recording](../pipeline.md#recording-and-telemetry) for acquisition and disk priorities. Local review videos are disposable; saved labels and source-bound non-pixel observations are durable locally and on the Jetson. The single committed `passage_current_real_benchmark.json` manifest selects active evaluation evidence. Do not keep parallel label inventories or duplicate benchmark videos.

Frozen observations also retain native detector rows and camera availability when
recorded, so tracker/perception failures can be replayed when pixels are unavailable. They
preserve every tracker input to Passage; recognition must not remove
those inputs. Identity candidates and enrollment vectors remain excluded.

Aggregate claims require candidate predictions hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Lower-rate or uncertain-provenance cases remain useful diagnostics without aggregate metrics. Audit checks binding, not the visual correctness of a label. A reviewer's same-person grouping is truth evidence, never an extra runtime identity input.

Keep current weights and useful synthetic mechanisms. Remove rejected outputs after recording their lesson; Git history owns retired results. Temporary probes belong under the changed owner's `output/tmp` directory and should be cleaned when finished.

Generated Passage data stays with its owner. Training caches and synthetic source tapes live under `training/output`; benchmark reports, device results and retained legacy experiment evidence live under `benchmark/output`; canonical reviewed observations live under `review/data` and disposable review media under `review/output`. Historical receipts may name the old root-output paths because those strings are provenance, not active storage contracts.

## Pilot operation

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Normal deployment syncs and verifies the payload, prepares required engines, starts services and checks live health. It does not require a review campaign, research qualification cycle or separate promotion step. Passage runs through one bounded worker outside the camera path. Local `status` is not live attestation; health and alignment check the Jetson. Operations belong in [the Jetson runbook](../../jetson/jetson.md), shared inference and attendance in [engineering notes](../pipeline.md).

## Fixed real-video windows

`dev.ps1 jetson benchmark video` calls existing replay on the frozen recording
selection. It keeps inclusive indexes, per-camera timestamps and hashes.
Reports contain model observations, not crossing or identity truth. Use
Recording review above to add defensible labels. Existing source-bound labels
score complete crossing intervals after mapping saved-video time to capture
time. Unreviewed spans and clipped crossings stay unscored. Passage uses the
selected production runtime; synchronous window replay does not reproduce live
queue drops. Per-track identity decisions are saved for later confirmed-name
review, but are not correct-name evidence by themselves.

Passive face collection also runs through its shared live collector, with warmup
excluded and an isolated gallery per window. The [video benchmark](../../jetson/jetson.md#video-benchmark)
owns output and timing limits. These crops do not supply identity truth or enter
Passage training.

The fixed manifest is `jetson/benchmark/data/real-recordings-20261008.json`: five
windows, 710 pairs and about 56 seconds of 960x540 video recorded at 2 or 15 FPS.
It is not original 30 FPS evidence. Crossing truth covers three source sessions;
other windows and named identities remain unscored. Expand defensible truth and
field coverage when evaluating those cases; real footage remains evaluation-only.
