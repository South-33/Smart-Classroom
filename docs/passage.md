# Passage

Passage detects anonymous entry/exit events from the existing two-camera perception stream. It runs in the pilot engine; it is separate from named attendance and live room presence. The development rule is **train and calibrate on synthetic data; review and benchmark on real recordings**.

## Model development

### Outcome and quality bar

**Production-ready goalpost:** at least **99% precision / 95% recall** across several candidate-blind reviewed real days covering crowded/close crossings and hard negatives, **decision delay p95 at most 1 second**, and the **7 ms mean / 10 ms p95** Jetson allocation with healthy shared throughput and no Passage drops. Pilot deployments remain provisional until this is demonstrated; an inspected development suite alone does not establish production reliability.

The product objective is useful arrival and departure history: infer whether a person entered or left the classroom and when. Prioritize the correct outcome of an interaction, including someone who starts outside and finishes staying inside. Accuracy on every brief intermediate doorway oscillation is secondary; do not turn that example into a fixed dwell-time rule or the main model qualification task. Genuine departures and later returns still matter. Several different people entering and leaving must remain separate, even when the scene's net population change is zero. Named attendance and room presence have separate owners.

The reviewed benchmark currently labels physical traversals. Preserve those source-bound labels and report their event metrics honestly; they do not establish per-person final-side accuracy during rapid oscillation. Test a changed learning/output target explicitly rather than silently relabeling old evidence. Passage supplies anonymous entry/exit evidence, not persistent student identities.

The current Jetson development allocation is **7 ms mean / 10 ms p95 per paired-camera Passage update**, including observation, feature building, inference, settlement and snapshot. Preserve the shared workload's **29.4 paired FPS, 33.5 ms cycle p95 and 1,700 MiB available-memory reserve**, and require zero Passage drops, no sustained queue growth and at most 50 ms worker lag p95 in busy validation. Measure memory growth without imposing a separate Passage memory cap; current evidence points to compute contention rather than memory pressure. This replaces the arbitrary 5 ms target and reserves capacity for enrollment and other clients. Periodically remeasure contention and event delay when capacity or accuracy changes justify it; these are development goals, not achieved accuracy claims or new routine deployment gates.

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

No model family is required. Compare temporal neural networks, tree models or movement/association logic on the same allowed inputs, real outcomes and compute allocation. The current implementation consumes numeric feature tensors, not pixels, rendered box diagrams, code or text; visualizations are inspection tools. Replace an approach when evidence supports it, explaining the mechanism and tradeoff rather than accumulating modes or patching individual recordings.

Real labels and recorded feature tapes never enter an optimizer, fine-tuning batch, epoch selection or threshold calibration. Real evidence can inform physical reconstruction parameters and perception error envelopes. Generate new procedural observations for training; do not rename a replay of real boxes/poses as synthetic data. Real benchmarks judge progress; synthetic development loss and runtime settlement select epochs and operating settings without tuning on real labels. Extra synthetic benchmark reports are optional diagnostics, not evidence of production quality.

Start model work when a reviewed failure can be reproduced and the suite can expose regressions. There is no minimum session count to wait for. A small diverse suite supports diagnosis; hundreds of easy copies do not establish broad accuracy. Grow coverage by mechanisms and days, not just totals.

```powershell
.\dev.ps1 validate passage status
.\dev.ps1 validate passage bench --audit
.\dev.ps1 validate passage bench --help
.\dev.ps1 validate passage train --help
.\dev.ps1 jetson passage-benchmark --help
```

The audit checks provenance and source/replay binding without loading a model. Each report identifies the manifest loaded at the start; reviews saved during a run belong to the next comparison. Compare candidates on one frozen session list. An empty manifest is not a perfect score. Score only explicitly reviewed spans. Additional predictions matching an already matched event are duplicates; predictions in unlabeled spans are not invented false positives. Event scoring measures crossings, not person-association accuracy.

### Inputs and current direction

Inputs are causal YOLO boxes/confidence, full-frame pose/confidence/missingness, SFSORT camera-local lifecycle and association diagnostics, motion history, camera role and recorded timestamps/gaps/cadence. Local IDs route bounded recurrent state; their numeric values and reviewer's same-person associations are not identity features.

Keep decisions causal and state bounded. Do not patch a crossing failure by adding a ReID/identity service, a second tracker, another vision model or a raw-pixel branch. Learning anonymous relations between the two views is allowed. Same-person links in review truth identify the fragments belonging to a crossing; the runtime must infer those relations from its allowed observations.

The configured P065 checkpoint preserves P048's entry function and uses the independently trained P063 box-focused exit function. Both consume the same paired feature stream through bounded causal six-block TCN state; a single existing decoder/settlement emits events. Exit excludes direct detector confidence, pose and association fields, but confidence change remains in its motion features; the earlier "boxes-only" description and direct-field invariance check overlooked that channel. Upstream SFSORT confidence filtering and person admission also remain. Entry still uses the original features. Composition adds a small temporal branch, not a vision model or identity service. Component epochs and thresholds were selected only on synthetic data; the decision to compose directions used inspected real development results.

On the inspected real development suite, P065 recovered 32 missed exits and lost five previously correct exits, preserving all 107 matched entries. Misses fell from 55 to 28; false events rose from 12 to 17, mostly additional duplicates. This is a provisional pilot gain below the production precision/recall bar. A fresh full replay through the owned runtime reproduced the prototype's events exactly. [Comparison, exact payload and limitations](../pipeline/validation/receipts/passage-box-streams-20261005.json).

P063 trained from scratch on 656 fresh synthetic worlds with 240 independent development worlds; it was selected at epoch 12 of 48. Used for both directions, it lost entries and added too many false events. A matched smaller GRU trained on the identical caches regressed.

Fresh near-door task/optics/body coverage on another 656 training and 240 development worlds did not beat P065. Adapting its exit component removed some duplicate/wrong-direction events while losing correct exits; both plain false exits remained. Strictly excluding the remaining confidence-change input also regressed. Adding 160 independent side-object training worlds and 64 development worlds recovered some exits for that simplified candidate, but it still missed substantially more crossings than P065 and exchanged some duplicates for wrong directions. Keep P065 for its better arrival/departure outcomes. More steps overfit these fixed samples; simulation fidelity and event discrimination still need work. The retained entry function also produces ten reviewed false events, so freezing it permanently cannot meet the production precision goal. Protect its useful behavior while diagnosing those errors. [Trial protocols and comparisons](../pipeline/validation/receipts/passage-box-streams-20261005.json).

Another 272 independent training worlds and 96 development worlds combined broad goal activity with matched convoy/reacquisition observations. Exit readout adaptation, temporal adaptation and epoch selection by complete synthetic settlement all lost correct real exits. On their frozen expanded comparison, P065 matched 212 of 242 reviewed crossings with 21 false events; the trials matched 206, 199 and 200 with 16, 20 and 19 false events. Full-settlement epoch selection removed 17 synthetic false events without losing synthetic matches but still lost real recall. This curriculum did not resolve transfer; the trials do not establish that model capacity is the cause. Revisit the physical and observation sequences before scaling the same examples or unfreezing more weights. The linked receipt preserves the frozen scope, independent seeds and selection comparison.

Inference is already live: every paired update advances scene state without waiting for a track to die or rerunning a whole clip. The TCN carries 126 prior updates, about 6.3 seconds at nominal 20 Hz; slower source cadence lengthens the elapsed span. Local track IDs route histories within each camera, while the joint scene model learns temporal relationships across views. Both direction functions, their bounded history rings and event readouts now advance in one compiled call with batch/streaming parity. Event settlement still has motion-qualified hand rules. A simpler learned output with simpler emission remains an experiment, not an achieved property.

Epoch selection uses synthetic development loss. Operating settings replay synthetic scores through the shared production `SceneCrossingSettlement`, including cached endpoint lifecycle, support, counting and flush. Decoder peaks alone overstate usable events. The feature cache stores those endpoint edges and binds the generator, simulator and encoder sources.

Calibration now prepares score-independent count transitions once through the production owner and reuses them across the operating-setting grid. Pairing, capacity, motion vetoes, deferred settlement and counterflow still run through that owner for every trial. A local 24-world/8,500-tick, 210-setting comparison fell from 17.88 to 6.53 seconds with identical settings, metrics and all 5,040 world-setting event results. This accelerates calibration, not training as a whole or Jetson inference; it changes no weights or live payload. The linked receipt records the exact scope and regression checks.

Execution packs float32 inputs in NumPy and runs the unchanged causal tensor operations in a frozen TorchScript graph. Check batch/incremental equivalence when changing this path. Oct 4 contention probes measured the current worker at 6.5 ms mean / 8.7 ms p95; duplicating its full CPU work reached 11.6 / 14.4 ms while camera-critical cycle p95 stayed at 19.3 ms, with zero drops or queue growth. Incremental RSS was about 14 MiB for one runtime and 23 MiB for two. Keep the default allocation near the current cost to reserve capacity for enrollment's CPU preparation and shared pose/embedding work. A meaningful accuracy gain may justify more compute after a combined enrollment/recognition benchmark; enrollment was not exercised by these probes. Forcing all recognition jobs every cycle was already slower than camera cadence and worsened with extra Passage work, so spare camera-cycle time is not freely available compute. Retained daytime crossing windows had about 60 combined FPS, 28.9 ms at the p95 of rolling cycle-p95 readings and at least 2.57 GiB available memory at the fifth percentile. These mostly predate P047; the capacity probes use injected observations rather than a real-camera soak. Keep Passage on CPU for now and periodically check the complete workload. [Oct 4 evidence and regressions](../pipeline/validation/receipts/passage-goal-worlds-20261004.json) owns the exact scope and timings.

The compiled P065 worker measured 3.93 ms mean / 5.71 ms p95 on crowded synthetic observations and 4.22 / 5.99 ms above the normal token capacity, off-path beside live services. An earlier quiet soak measured rolling worker p95 near 8.4 ms. A new 30-second live check kept about 30 paired FPS, zero drops/queues and stable services, but its rolling worker p95 reached 10.8 ms, exceeding the development allocation. Scene-load medians were zero; healthy quiet throughput does not establish busy-scene or enrollment headroom. These are summaries of rolling percentiles, not pooled frame percentiles. Keep the allocation and recheck shared contention when the room is busy. `config.json` selects the installed model; `status` reports that actual path.

For recorded-person replay, saved label seconds are video time while emissions use capture time. Apply the evaluator's frame-to-capture interpolation before comparing delay. P065's matched-event p95 delay is bounded between 0.68 and 2.74 seconds by the reviewed intervals; six events are certainly over one second. These bounds exclude live queueing and cannot establish the one-second production target. Event counting accuracy alone does not establish arrival/departure timestamp quality.

### Reconstructing useful synthetic worlds

The useful shape is **one physical world → two camera observations → production tracking/pose matching → the same runtime features**. Crossing truth comes from physical traversal. Boxes and poses must agree about the body, visibility and camera; independent random feature arrays can create physically impossible lessons.

Use a reconstruction specification with a fixed base seed, physical parameters and bounded variation axes. The existing family generator already supports actors/trajectories, geometry, visibility, detector artifacts, pose and cadence, with independent split seeds and requested world counts. Improve that owner rather than adding another simulator or a per-recording training path.

"1:1" means reproducing the observed mechanism closely enough to explain the failure, not matching every noisy pixel or copying a person's recorded trajectory. Compare per-camera box scale/clipping/motion, pose confidence and missingness, population changes, fragment lifetimes and timing at the feature boundary. Then vary the cause while preserving the intended crossing/non-crossing truth. Keep matched negative controls: unrelated activity on the other camera must not automatically become a crossing.

Establish the reference in **observable sequences** before expanding variation. Start with ten independently selected real windows and ten independently simulated goal worlds. Inspect boxes, all pose estimates, confidence and camera-local track continuity through time, world by world. Record concrete differences and test one generic mechanism on the same seeds and geometry. Compare ongoing activity with ongoing activity, separating camera/world startup and source cadence from observer fidelity. Use averages and spread later to check coverage; matching them does not identify the actual camera FOV, lens position or body geometry.

Keep native-cadence raw observations and reuse them for inspection rather than rerunning perception. Display all tracks and uncertain joints; use local IDs to see continuity, never as identity features or separability inputs. Compare equal-duration windows, exclude filenames and absolute clocks, and retain pre-window history. Task/population differences between independent worlds are context, not proof of incorrect physics. A convincing ten-world comparison does not establish realism across the distribution or crossing accuracy; expand coverage and keep the full real event benchmark.

The independent-world audit found stronger gaps in near-door detector confidence, crop and evidence freshness than in inside population or tracking continuity. Globally raising confidence closed its marginal gap but increased population and reduced track churn. A size-dependent near-body intervention preserved inside churn more closely while leaving crop, pose and outside continuity unresolved; it is an observer hypothesis, not a verified model improvement. Check confidence and fragmentation jointly, and distinguish nominal video FPS from actual capture gaps. Numerical precision and fixed hidden-joint confidence can also reveal the observer trivially; treat those fingerprints separately from physical fidelity.

Individual traces expose long exact-confidence plateaus and hidden-joint estimates pinned to frame edges at 0.001 in synthetic observations. Real clipped-body estimates have varying low confidence and coordinates, including uncertain hips inside the image; those are estimator outputs, not real joint truth. The initial empty-scene difference was partly an unfair comparison with synthetic world startup: inspecting the same unchanged worlds after population appearance removes that separator with exact raw-prefix parity. A temporally coherent detector-quality probe removes plateaus while preserving detector boxes/dropout draws, but changes SFSORT admission sharply in some worlds. Keep it diagnostic until joint near-door crop, estimate dynamics, handoff and real transfer are checked. Prioritize those mechanisms over persistent background identity; cosmetic indistinguishability alone is insufficient.

Keep reference worlds and ordinary neighborhoods in the mixture, then add balanced variation and harder tails in camera geometry, body shape, speed, crowd interactions and observation errors, with independent train/development seeds and matched non-crossings. Symmetric parameter ranges do not guarantee a centered feature distribution: projection, clipping, visibility and tracking are nonlinear. Recheck the generated sequence distribution and joint coverage after variation rather than preserving a parameter average by assumption. Real evidence guides reconstruction; weights, epochs and operating settings still use synthetic data only.

Dense worlds give 6-16 people independently sampled starts and goals in a bounded room/hallway with a doorway. [JuPedSim 1.4.2](https://www.jupedsim.org/stable/) owns routing and pedestrian avoidance offline; goals do not prescribe paths or guarantee crossings. Completed trips stay in the world. The same simulated movement drives distance-based gait, articulated bodies, camera projection and physical truth. Seated people and same-side activity are controls; crowd side is independent of crossing direction. `dev.ps1 setup` installs the `simulation` extra on the development host.

Goal actors can continue through several tasks, with bounded waits at destinations, instead of parking after their first trip. Mix ongoing room and hallway activity with ordinary crossings and same-side turnbacks. Repeated upper-body leaning is an explicit posture stress: hips, feet and floor truth stay fixed while the same articulated surface changes the projected boxes and optional keypoints. Apply it to positives and negatives; it is not a measured real-world frequency or the priority task.

Before projection or truth generation, validate swept body disks against one another and the simulator's actual floor/furniture boundary. Goal changes exposed occasional overlap in JuPedSim's returned paths; timestep, clearance and alternate-solver probes did not eliminate it reliably. Reject invalid worlds and sample a new independent world in the same task family, with at most eight attempts, rather than repairing paths or forcing crossings. Separately audit articulation. The conservative square-jamb approximation can flag safe corner paths; disk and sampled limb checks do not prove full mesh collision freedom.

Check task completion as well as path validity. Three of twelve valid near-jamb convoy worlds stalled without crossing; all six subjects completed the same tasks alone under the existing waypoint tolerance. Increasing arrival tolerance recovered one crowded world, left another stalled and produced invalid paths in two others. This identifies an interaction/task issue, not an independently unreachable goal or a validated solver fix. Test independent entry/exit destinations and optional object visits before making near-wall stops mandatory or scaling this family.

Authored tracker-retirement/reacquisition controls use the existing isolated detector profile for both sides of each matched pair. Their blackouts own the tested fragmentation mechanism; generic low-confidence stress can erase every detection before SFSORT and bypass it. Keep broad detector uncertainty in independently sampled ordinary and goal worlds.

The pose envelope follows YOLO visibility semantics: visible joints may be confident while clipped, wall-hidden and body-occluded joints retain uncertain estimates. Waiting people, stationary headings and detector quality vary. Coarse desk footprints serve both pedestrian avoidance and camera occlusion; opaque prisms do not model open desk legs or establish optical calibration. P065 combines P048's 952-world entry curriculum with P063's 656-world exit curriculum, including 384 dense goal simulations. These are mixed procedural/control curricula, not wholly goal-driven simulations. P063's cache predates the strict swept-disk validation; preserve its historical source binding and regenerate for new training. Camera FOV/pitch, body shapes and error frequencies remain assumptions. Judge changes at the feature boundary and on real events before expanding volume. Generator and floor-simulator source changes invalidate feature caches; regenerate or establish exact parity before explicit frozen-cache reuse.

The inspected crowded room contains seated people behind tables, near-door walkers whose bodies quickly fill and clip the view, and frequent background box/ID churn. Prioritize the near-door person's motion; long-lived background identity is not required. A source track may linger while the person is already visible outside. Test approach/appearance/recession evidence and close crossings together rather than requiring a clean disappearance or an empty scene.

Truth-owned crossing sequences confirm that both native goal worlds and analytic worlds underrepresent large, clipped near-door bodies. The actual training caches show that quadrupling native worlds preserves the same narrow-box and low-confidence envelope. Inside-exit motion history is often usable in both domains; destination histories and camera handoff timing differ. Reviewed ownership may be partial, so fragment counts are lower bounds rather than exhaustive identity lifetimes.

Check joint feature coverage as well as separate averages. In the actual 952-world training cache, only two worlds have at least five inside-camera samples combining a large near-door box, high detector confidence and uncertain hips. Eleven of twelve truth-owned exits across two inspected hard recordings have that combination. Samples need not be consecutive, and synthetic admitted people include controls while reviewed ownership selects crossers; this is a coverage warning, not a calibrated domain-distance or pose-accuracy claim. Training reports now include admitted live/lost counts, near-feature means and this joint coverage at the model clock, including controls. Use those summaries to catch missing training conditions, not as a substitute for the matched crossing-sequence comparison. The receipt owns the exact condition and source bindings.

All 952 P048 training worlds contain at most three physical crossings; its 368 goal simulations contain at most two. Reviewed recordings contain up to fourteen, but only four fall within one 6.3-second context window. Recording/world durations and selection differ, so this supports testing crowded streams rather than assuming a longer neural context. Reviewed hard negatives also have more visible inside people and fewer lost tokens than sampled goal controls. Match the model-visible population and observation continuity, not just physical actor count.

Closer box marginals in P055 changed body cropping and lost real crossings: large synthetic views had many confident hips, while reviewed near-door crossers usually had uncertain hips. Confidence-weighted coordinates in P057 and uncertain-joint-only training in P058 also regressed. The latter reproduced one controlled synthetic miss but did not solve real transfer. These comparisons do not measure pose accuracy without real joint truth. Match body crop, joint visibility, motion history and handoff timing together, and check the unchanged baseline's failure before training. Camera values remain physical coverage hypotheses; keep matched independent activity and the successful broader curriculum. The receipt owns the scope and rejected explanations.

Denser body rays, a connected head/neck surface, exposed-head occlusion and convex silhouette/image clipping did not explain the main near-camera width gap in paired worlds. Narrower inside FOV alone did little. Closer aperture goals and bounded body attention improved some inside crops while leaving outside coverage sparse. Independent goals beside the jamb permit larger outside bodies without hand-drawn paths; the ten-world comparison still shows incomplete joint crop/handoff coverage. Fresh seeds exposed arm/wall intersections and furniture-obstructed goals absent in those references: reject and resample whole worlds through the bounded sampler before training. Swept disks and sampled articulation checks do not establish full mesh collision freedom. Static projection, world-wide near counts and cosmetic similarity do not establish temporal realism or real transfer.

Frozen real traces show count support pairing background occlusion/reacquisition across cameras during genuine exits, producing wrong entry. A near-lens hand also becomes a person box and participates in a false entry; the earlier false exit used different background edges. Trace the source motion, neural peak and selected support edges together. Reproduce these mechanisms with matched true crossings rather than fitting a rule to a reviewed endpoint velocity. Camera-local IDs can switch people, so broad same-ID ownership bounds are not reliable identity diagnostics; preserve source-bound physical event truth.

On the same side-object tapes, the existing anonymous causal-support training policy recovered some exits while losing entries and adding false events. Keep physical-truth supervision for that curriculum. Older lifecycle "observable" keys measure an endpoint-window contract, not whether the live scene model can see a crossing; do not use them to discard targets. Anonymous camera support can also come from background people. Diagnose actor-specific evidence using offline synthetic provenance before changing supervision again, while retaining all physical truth in evaluation.

Independent convoys reproduce duplicate events from extra neural peaks and background count support, but the matched reacquisition probe did not reproduce the reviewed wrong-direction error. An old queued peak can consume a later person's arrival before their correct peak. Chronological support, repeated destination-ID credit and a newer-source veto each lost genuine synthetic passages, so none is retained. In the inspected ID-credit failure, IDs stayed stable: blocking reuse prevented the correct peak from recovering after the old proposal spent its arrival. Improve the learned proposals and their support competition together; a counting veto alone is not established by fewer duplicates in ordinary worlds. The linked receipt preserves controls, provenance and rejected policies.

The capped token count still feeds event settlement; uncapped camera-local population is exposed for diagnosis. Using every observed population change directly added false events without recovering crossings in the Oct 3 experiment, so that change was rejected. The inspected near-door walkers already reach the model almost all the time; increasing token capacity needs new starvation evidence. A counting replacement needs matched perception-churn controls and corresponding training for any changed neural feature contract.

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
| Goal-driven crowds and lived-in observations | P048 improved real transfer at the same architecture, mostly for entries. More goal worlds in P052 and closer box marginals in P055 lost overall recall. Removing every pose input in P053 recovered some exits but increased duplicates and lost net crossings. These coupled data/calibration trials do not isolate one simulator parameter. [Oct 4 comparison](../pipeline/validation/receipts/passage-lived-in-worlds-20261004.json). | Match truth-owned body crop, joint visibility and temporal observations with positives and hard negatives. Reproduce an unchanged-baseline failure before scaling. Test specific pose-error mechanisms while preserving recovered entries. |
| Learned movement and counting | A synthetic movement expert recovered exits P048 missed, but feature fusion, departure-support replacement and training-only movement distillation did not improve the wider real suite. These trials differ in data, supervision and counting; they do not isolate pooling as the cause. [Oct 4 comparison](../pipeline/validation/receipts/passage-lived-in-worlds-20261004.json). | Reproduce a failure of movement history or crowd relationships. Preserve the successful entry behavior while improving exits; test complementary support with shared event capacity and matched independent activity. |
| Calibration through full settlement | Reuses production counting rather than scoring decoder peaks. Uncapped population settlement added false events without recovering crossings. P056's precision-constrained synthetic calibration lost real recall and did not establish the real precision goal. | A reproduced support failure justifies changing counting; calibrate any replacement on full synthetic runtime behavior. Synthetic precision alone does not establish transfer. |
| Short-gap entry versus independent lookalikes | Abstract paired controls with image-bounded joint confidence disabled yield identical tapes with different truth. This is not equivalence under the newer physical visibility envelope. | A changed allowed feature breaks that specific control; avoid general impossibility claims from it. |
| Low-rate recordings | Slowdown exposes existing frames and cannot recover missing motion. | Higher-rate source evidence resolves the ambiguity; rate-limited cases remain diagnostic. |

The short-gap controls in `pipeline/validation/reconstructions/` remain useful synthetic specifications. Their physical mechanisms survive the review reset; they make no current claim about a real session's truth.

The off-path Jetson benchmark generates synthetic observations on the development host, then replays that source-bound dataset on ARM. JuPedSim and visualization dependencies are not required by the live engine or Jetson benchmark. Worker timing includes feature building, inference, settlement and snapshot; queueing, tape IO and startup are reported separately.

The training resource policy bounds dataset workers and compute threads and permits one heavy training/benchmark job at a time. Use `SMARTCAMPUS_PASSAGE_DATASET_WORKERS=1` for a quieter run. Visible-body projection batches rays in NumPy while preserving scalar arithmetic and the physical visibility contract; changes to this path need complete observation/feature/supervision parity, including close clipped bodies, furniture and mixed source cadence. Machine-specific throughput and individual run scores belong in generated receipts, not this owner.

## Recording review

### Camera geometry and selection

Both cameras are mounted at head height beside the doorway. For the ordinary upright crossings covered by this pilot, the person's box reaches the bottom of both views within about one or two seconds. Navigation uses recorded boxes with `bbox.y2 >= 0.95 × source_frame_height`, paired within two source seconds. An outside passby plus seated people inside does not qualify if the inside boxes never reach the bottom.

Paired contact is necessary for this selection rule, not sufficient evidence of crossing. A nearby seated person's box can also reach the bottom while an unrelated person passes outside; keep that as a useful negative control.

Entry may be visible in both cameras simultaneously. Exit more often has a brief hidden interval. Neither simultaneous visibility nor disappearance is required to label a crossing. Back-to-back people and repeated crossings are separate events.

The metadata filter keeps context around qualifying episodes and checks neighboring contact metadata at file edges. Contact elsewhere in a file cannot qualify an unrelated window. Its resolved windows go directly to the encoder; preparation must not reintroduce unpaired file-edge windows. Refresh older neighboring indexes from available metadata before treating them as unknown. Filtering does not create negative truth or prove exhaustive recall. A physical recorder file is a storage boundary, not a semantic crossing boundary. Fetch neighboring footage or defer when an event is clipped.

### Review loop

For a review/labeling request, follow this loop. Inventory and completion come from the CLI, not this document.

1. Check `.\dev.ps1 jetson passage-review status` once. Use the requested day, otherwise the oldest pending day. `inspect` lists ready cached footage; use it first.
2. Keep `.\dev.ps1 jetson passage-review pull --date YYYY-MM-DD --count 6 --watch` running in a background terminal. It refills the buffer as saves retire packages, so reviewing does not wait for each download. It exits when the day is complete and the local buffer is empty; a full buffer waits for reviews.
3. Open the returned MP4 directly, even if the viewing tool presents sampled frames. Watch, resolve unclear crossings, then save ready sessions together using the example below.
4. Finish one day at a time, commit/push completed labels to `main`, and report coverage. Continue only within the requested scope; stop the background pull when finished.

Pull produces one video per recording, joining retained windows in a single encode. Video is the usual starting point; agents may mix it with `inspect --session ID --format image` for comparison, close inspection or image-only tools. Images are separate chronological paired frames, 12 per page; open them in order and follow the returned next-page command.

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

The Jetson recorder owns original footage retention. Review saves do not delete that archive. Local review videos are disposable; saved labels and source-bound non-pixel observations are durable locally and on the Jetson. The single committed `passage_current_real_benchmark.json` manifest selects active evaluation evidence. Do not keep parallel label inventories or duplicate benchmark videos.

Frozen observations also retain native detector rows and camera availability when
recorded, so tracker/perception failures can be replayed after pixels expire. They
preserve every tracker input to Passage; face duplicate suppression must not remove
those inputs. Identity candidates and enrollment vectors remain excluded.

Aggregate claims require candidate predictions hidden before truth, candidate-blind selection provenance and at least 10 FPS source footage. Lower-rate or uncertain-provenance cases remain useful diagnostics without aggregate metrics. Audit checks binding, not the visual correctness of a label. A reviewer's same-person grouping is truth evidence, never an extra runtime identity input.

Keep current weights and useful synthetic mechanisms. Remove rejected outputs after recording their lesson; Git history owns retired results. Temporary probes belong under `output/passage/scratch/` and should be cleaned when finished.

## Pilot operation

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
.\dev.ps1 jetson alignment
```

Normal deployment syncs and verifies the payload, prepares required engines, starts services and checks live health. It does not require a review campaign, research qualification cycle or separate promotion step. Passage runs through one bounded worker outside the camera path. Local `status` is not live attestation; health and alignment check the Jetson. Operations belong in [the Jetson runbook](../jetson/jetson.md), shared inference and attendance in [engineering notes](engineering.md).
