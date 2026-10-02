# Passage

Passage answers one question from the two doorway cameras: **did a person cross, and in which direction?**

The production person stack already runs YOLO, full-frame pose, SFSORT and synchronized camera timing. Passage should consume that causal numeric stream. It must not become another vision stack, identity system or tracker.

## Product target

The desired end state is deliberately simple:

1. one causal neural network;
2. input is the sequence already produced by YOLO + pose + SFSORT + timing + camera role;
3. output is entry/exit crossing evidence over time;
4. small enough to run comfortably on the Jetson alongside the existing pipeline;
5. synthetic data trains the model;
6. real recordings evaluate it and reveal missing synthetic cases;
7. the real benchmark keeps growing as more retained footage is reviewed.

The model may use camera-local track IDs as temporary evidence handles. It must not match identity across cameras. Do not add ReID, a second tracker, new sensors, or a raw-pixel side model to repair Passage.

A benchmark passing does not make Passage "finished". The benchmark is a growing measurement set.

## One workflow

Use one front door:

```powershell
.\dev.ps1 validate passage --help
```

The normal commands are intentionally limited to:

```text
status   show model/deployment/benchmark state
bench    audit or score the reviewed-real benchmark
train    train the synthetic-only Passage model
```

Real-recording review uses `dev.ps1 jetson passage-review`. Older `review`, `video`, and `label` subcommands remain callable only as low-level recovery/debugging tools.

Deployment stays with the existing hardware front door:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson alignment
.\dev.ps1 jetson passage-benchmark --help
```

Generated contact sheets, replay traces, reports and model experiments belong under `output/`. Canonical labels and the active real benchmark manifest belong under `pipeline/validation/ground_truth/`.

### Where review data lives

Keep the storage roles distinct. Do not copy the Jetson archive into the laptop as a second archive, and do not treat temporary review media as truth.

| Location | Role | Lifetime |
| --- | --- | --- |
| Jetson `output/automatic_recordings/<session>/` | Original paired camera recordings, timing and recorder sidecars | Primary archive; retention policy owns deletion |
| `output/passage/video_reviews/<session>/` | Disposable review workspace: `review.mp4` plus raw paired MP4s when the fast local path is used | Bounded automatically and retired after `save`; exact source bytes are moved into `benchmark_sources/` only when the review becomes benchmark truth |
| `output/passage/reviews/`, `output/passage/jetson_reviews/` | Authoritative working review state and its local mirror | Durable |
| `output/passage/benchmark_sources/`, `output/passage/replays/` | Materialized source/replay bytes for the benchmark | Keep while referenced |
| `pipeline/validation/ground_truth/` | Canonical source-hash-bound labels and benchmark manifest | Committed authority |

Bounding boxes, pose, SFSORT and timing are useful navigation/replay evidence, but they are **not a replacement for visual truth**. The durable result of review is the reviewed interval/direction/UNKNOWN decision plus provenance and exact source binding. Temporary MP4s exist only to make that decision efficiently.

The intended top-level `output/passage/` layout is therefore just `benchmark_sources/`, `replays/`, `reviews/`, `jetson_reviews/`, and `video_reviews/`. One-off evals, probes and rechecks belong under `output/passage/scratch/<name>/` while active and should be deleted after their conclusion is captured in this document or Git history. Do not leave new top-level `output/passage/<experiment-name>` directories as permanent project structure.

Benchmark source materialization is intentionally lean: retain the exact paired camera MP4s and small manifest metadata; recorder sample/timing sidecars are disposable unless a tracked reconstruction explicitly references one. Replay traces are derived caches and may be regenerated from the hash-bound source pair.

## Real-recording review

Review is **agent-first**. A person should only need to give an agent a date or date range. The agent discovers what is still available on the Jetson, what has already been reviewed, and what to do next.

### Normal agent loop

Use one front door:

```powershell
.\dev.ps1 jetson passage-review --help
```

The normal loop is deliberately small:

```powershell
# 1. Keep a small local queue filling in a background terminal.
.\dev.ps1 jetson passage-review pull --date 2026-10-01 --count 6

# 2. Review any output/passage/video_reviews/<session>/review.mp4 that is ready,
#    then save that session directly.
.\dev.ps1 jetson passage-review save --session <session-id> --decisions-json '{"decisions":[...]}'
```

`pull` prepares sessions one after another, so when it runs in a background terminal the first `review.mp4` can be reviewed while later sessions are still downloading/preparing. When the local queue gets low, start another `pull`. Stop when a pull reports `done: true` and there are no local review packages left. There is no separate inventory, focus, freeze or cleanup step in the normal agent loop.

`pull` is candidate-blind by default. It repeatedly compares retained Jetson recordings with canonical review state and the current benchmark, skips sessions already completed/frozen, leases unfinished sessions so parallel reviewers do not duplicate them, and prepares local `review.mp4` packages. Modern recorder metadata is used as a cheap physical filter: the normal crossing queue requires person activity on **both inside and outside cameras**, and when geometry summary v4 is available it also requires person bbox/pose evidence to reach the doorway/bottom band on **both** cameras. One-sided or one-bottom-contact sessions remain visible in inventory for deliberate hard-negative/diagnostic work, but are not auto-labeled and do not consume the normal crossing-review queue. This filter only decides what is worth opening; pixels still decide crossing/no-crossing and direction.

Timing fails closed. Recorder metadata and `timing.jsonl` are written from the same paired-frame loop as the MP4s. Review preparation refuses a session when the two camera videos disagree on FPS/frame count, or when a present timing index has a different row count from the paired video frame count. New recording anchors also persist whether systemd-timesyncd had synchronized the Jetson when the session started. `passage-review pull` refuses to start while the live Jetson is not NTP-synchronized or is not configured for `Asia/Phnom_Penh`. Relative media truth uses monotonic/source time, so later NTP corrections cannot move a bbox to a different saved frame; absolute world-clock trust is tracked separately.

Older retained sessions are backfilled from their original `samples.jsonl`/`samples.jsonl.gz` when those sidecars still exist. If old geometry or clock-sync provenance is genuinely unavailable, it stays unknown rather than being reconstructed from filenames or guessed. Unknown metadata may reduce filtering efficiency, but it must never manufacture truth.

On the current laptop/Jetson pair, a representative ~13 MiB source session dropped from about **13.6 s** with the old Jetson-render path to about **9 s end-to-end** with raw pull plus local preparation. A much larger session was faster through the compact Jetson path (**~10.3 s** versus **~18 s** raw/local), which is why transport is selected automatically rather than forcing either strategy globally.

`review.mp4` is side-by-side **outside-left / inside-right**. The measured default is 480 px per camera because it substantially reduced media cost without hurting the tested doorway decisions. Open the MP4 directly with video understanding; image extraction is a fallback for a specific still, not the normal review path. The agent may use any normal repo/media tools it wants if it needs a closer look; Passage does not prescribe a second review flow.

Save decisions are intentionally small. Inline JSON is the normal path, so an agent does not need to create a temporary file for every session. `--decisions <file>` and `--decisions -` (stdin) remain available. Labels default to `action: label`; unresolved evidence uses `action: defer` instead of invented truth:

```json
{
  "decisions": [
    {"truth": "exit", "start_seconds": 12.4, "end_seconds": 13.0, "notes": "inside departure and outside arrival"},
    {"action": "defer", "start_seconds": 41.0, "end_seconds": 44.0, "reason": "ambiguous"}
  ]
}
```

`save` means the agent finished reviewing that session. It writes authoritative review state, mirrors it locally, and when the decisions contain reviewed labels it automatically freezes source-bound truth and wires the session into the canonical benchmark. Candidate-blind source-rate-qualified reviews enter aggregate metrics; lower-rate or otherwise diagnostic material stays visible with `aggregate_metrics: false`. UNKNOWN/deferred-only reviews finish without inventing benchmark truth. After durable wiring succeeds, `save` releases the lease and retires the disposable laptop media. There is no separate normal-user promotion or cleanup step.

`docs/passage.md` is the review contract, not the session ledger. Do not edit it after every reviewed clip. The authoritative per-session state is updated by `save`, and `pull`/`day` derive remaining work from that state plus the benchmark manifest automatically.

### Copy/paste agent prompt

Use this as the normal prompt and replace the date/range:

```text
Review Passage recordings for [DATE OR DATE RANGE]. Keep `passage-review pull --date <date> --count 6` running in a background terminal so several local review videos stay buffered. Review any ready `output/passage/video_reviews/<session>/review.mp4` directly as video while later sessions continue downloading, then save each finished session with `passage-review save --session <id> --decisions-json <json>`. Start another pull when the local queue gets low. Stop when pull says `done: true` and the local queue is empty. The normal pull queue already filters modern recordings unless both cameras have person activity and, when available, bottom-band bbox/pose evidence; do not turn those metadata gates into labels. In review.mp4, outside is LEFT and inside is RIGHT. Use video understanding first; extract still images only when a specific still is genuinely useful. Work candidate-blind: metadata selects what to inspect, pixels decide truth, and ambiguous evidence is deferred instead of guessed. Real footage is evaluation only, never training.
```

For a date range, finish the oldest retained/requested day first unless there is a practical reason to split distinct days across subagents. Multiple agents may also work one day safely because `pull` uses session leases.

### Review truth and storage

The image-only and video-capable paths share the same authoritative `review.json`; model capability must not create separate truth stores. The older image/native-frame commands remain available as recovery tools when video is insufficient, but they are not a second workflow.

Keep these boundaries:

- original paired recordings remain on the Jetson archive;
- `output/passage/video_reviews/<session>/` is disposable laptop review cache, automatically bounded and retired after `save`;
- `output/passage/reviews/` and `output/passage/jetson_reviews/` are durable review state/evidence;
- `output/passage/benchmark_sources/` and `output/passage/replays/` are canonical benchmark materializations;
- `pipeline/validation/ground_truth/` is committed benchmark truth/manifest authority.

Bounding boxes, pose, SFSORT and timing are navigation/replay evidence, not labels. A crossing needs visible transfer evidence across the doorway views. Sparse or ambiguous evidence must not become `no_crossing`. Real footage is evaluation/diagnostic/benchmark evidence only and must never train, fine-tune, calibrate or select the Passage model.

The low-level `next`, `review`, `video`, image-sheet, map-time, cleanup and promotion commands remain available for debugging/recovery and tests. Normal agents should not need to learn them; `pull` and `save` are the review interface.

## Canonical real benchmark

There is exactly one active real benchmark manifest:

`pipeline/validation/ground_truth/passage_current_real_benchmark.json`

Audit it without loading a model:

```powershell
.\dev.ps1 validate passage bench --audit
```

The audit validates the manifest, ground-truth schema, source video hashes, review provenance and replay-source hash binding. It also reports what the benchmark actually contains. Aggregate sessions must additionally have candidate output confirmed hidden before truth, candidate-blind selection provenance (explicitly recorded or preserved by a legacy `blind_review` record), and at least 10 FPS source evidence. Candidate-seen, nonblind-selected, legacy-unknown, and lower-rate material may remain in the manifest for diagnosis but must be `aggregate_metrics: false`.

For a label-centered pixel challenge of the frozen benchmark itself, use:

```powershell
.\dev.ps1 validate video audit-benchmark-labels --output-dir output/passage/benchmark_label_audit
```

This command renders synchronized inside/outside pixels around every frozen crossing and hard-negative interval without opening Passage candidate output. It is a **re-audit surface**, not new candidate-blind discovery: the windows are selected from already-frozen truth so an agent can challenge existing labels quickly. Missing source material remains in the inventory as `source_unavailable` instead of silently disappearing.

Current inventory after the October 2 review reconciliation:

| Item | Count |
| --- | ---: |
| sessions | 64 |
| aggregate sessions | 53 |
| labelled crossing events, all | 41 |
| labelled crossing events in aggregate metrics | 27 |
| reviewed hard-negative intervals, all | 71 |
| reviewed hard-negative intervals in aggregate metrics | 55 |
| video-agent reviewed sessions | 58 |
| older reviews whose reviewer identity was not recorded | 6 |

All 64 benchmark sessions have frozen source hashes and all 64 replay traces bind back to those hashes. Source recordings are materialized for 63/64 sessions; the old July legacy source is no longer materialized locally, although its bound replay remains available. The earlier October 2 label-centered challenge covered the then-current 48-session set and accounted for all **95** frozen intervals in that set, with no obvious crossing/direction contradiction or hard-negative transfer found. Fourteen additional already-frozen candidate-blind visual reviews were then reconciled into the manifest: 11 production-rate aggregate sessions and three 2 FPS diagnostic sessions. Their exact source pairs were hash-checked during wiring, and their replay traces were regenerated from those same source bytes before the current P043 score. Two later Sep-23 candidate-blind `no_crossing` reviews (`20260923_063414_a132e049`, `20260923_063434_b516c786`) added production-rate hard negatives without changing P043's aggregate event metrics. A separate Sep-22 candidate-blind hard-negative review (`20260922_105235_11a12692`) remains preserved as durable review evidence but is not benchmark-wired because its exact source videos have already expired from the Jetson archive. Do not upgrade it from retained review imagery alone.

The current aggregate set contains **41 explicitly provenance-tagged candidate-hidden sessions** and **12 older candidate-hidden `blind_review` sessions**. The latter retain older-format provenance but explicitly record candidate output as unopened and a blind review path/tag; they remain aggregate-eligible without inventing retroactive `selection_integrity`. The benchmark audit currently reports no quality-contract failures, provenance errors or source/replay hash errors.

Eleven sessions are intentionally non-aggregate. The legacy four-crossing session remains diagnostic because candidate blinding was not recorded; the Sep-26 post-hoc exit and crowded Sep-29 multi-crossing review saw candidate output/metadata; the Sep-22 live-audit window was selected from deployed Passage output; and the Sep-18 `20260918_141559_90d3b065` session was historically triaged using a Passage-event count. Six source-rate-limited reviews are also diagnostic: `20260926_120949_d2392550`, `20260929_134622_30e4d0cd`, `20261001_072441_0b491fda`, `20260930_080324_0213e2c9`, `20261001_085135_7080ae82`, and `20261001_093335_52cfc9d7`. All remain useful for diagnosis without affecting aggregate metrics.

The current development reference, `scene-crossing-p043-dense-crowd-mixed-cadence.pt`, reports **22 TP / 3 FP / 5 FN** on the 27 quality-eligible aggregate truth events, with **one duplicate and zero wrong-direction events**. That is **0.880 reviewed-coverage precision, 0.815 recall and 0.846 F1**. The five aggregate false negatives are `20260925_114149_dd541aaa` (second exit), `20260925_151035_8665c90a`, the newly reconciled `20260926_100625_5fa4d982` exit, `20260930_085835_5de6c168`, and `20261001_073012_609c24ff`. The three reviewed aggregate false positives are the two existing hard negatives `20260923_071725_e6362a98` and `20260923_083353_8a514ddc`, plus the duplicate emission after the correctly detected entry in newly reconciled `20260925_113654_2375865c` (the scorer counts that duplicate in reviewed precision). Newly reconciled `20260926_084428_d9584a9b` is a clean 2/2 entry sequence. The candidate-blind Sep-30 two-exit sequence (`20260930_095735_ab7965ce`) also remains clean at 2 TP / 0 FP / 0 FN despite another person already being outside. These failures are development evidence, not permission to tune thresholds from real data. Real recordings remain evaluation-only; no reviewed real labels entered training, epoch selection, decoder selection or thresholds.

The benchmark should still grow substantially. The important next dataset task is to review more dates/hours from the retained archive, especially clean low-crowd positives, entry/exit balance, crowded multi-person cases, simultaneous distinct people across cameras, near-door same-side behavior, tracker churn, partial-body/occlusion, and lighting/timing gaps.

## Benchmark validity contract

A real benchmark entry is valid only when:

- crossing/no-crossing truth came from visual review of the actual two-camera pixels;
- the ground truth binds to source video SHA-256 hashes;
- only explicitly reviewed spans are scored;
- entry/exit direction is explicitly labelled for crossings;
- replay bytes are bound back to the same source hashes;
- low-rate or otherwise non-production-equivalent evidence is marked diagnostic instead of silently aggregated;
- real labels are not used to fit model weights, calibration or thresholds.

Generated replay traces are caches, not truth. If a trace disappears, regenerate it from the source recording. If source bytes change, the benchmark must fail closed.

## Training boundary

Training, fine-tuning and parameter/threshold calibration are synthetic-only.

Real recordings have three jobs:

1. measure generalization;
2. expose a concrete failure;
3. tell us what physical situation the synthetic generator is missing.

After a real failure is understood, reproduce the situation synthetically and change the synthetic curriculum/model. Do not train directly on the real benchmark or optimize a threshold until those real sessions pass.

No separate research-state authorization file is required. The guardrail is simpler: **real data never enters the optimizer**.

### Developer laptop performance profile

The main Windows development laptop currently has a Ryzen 5 7640HS (6C/12T),
about 15.2 GiB usable RAM, and an RTX 4060 Laptop GPU with 8 GiB VRAM. Passage
development should use the host resource policy in
`smartcampus.passage.training.resource_policy` rather than launching unconstrained
Python pools.

Measured October 1, 2026 settings for this host:

- synthetic generation: **2 process workers**, one compute thread per worker,
  chunksize 1, below-normal process priority;
- neural training: CUDA, deterministic float32, **batch size 16**;
- CUDA batches: pinned host memory plus non-blocking host-to-device transfers;
- only one heavy Passage `train` or `bench` command at a time.

A representative 28-world synthetic build took 20.6 s with the old worker setup,
and the tuned two-worker/single-thread setup completed the same-size representative
build in 16.3 s. Three or four workers were slower and drove system memory into the
94-97% range. On the current 130-example GPU throughput probe, pinned/non-blocking
batch-16 training improved from about 49.9k to 67.2k valid temporal steps/s. Batch
32 was no faster and batch 64 was substantially slower. TF32 was roughly 11% faster
in the isolated GPU loop, but is not the default because the total workflow is
CPU-generation dominated and preserving comparable deterministic float32 training
is more valuable than that small end-to-end gain.

The front door auto-selects the host worker count. Override only when needed with
`SMARTCAMPUS_PASSAGE_DATASET_WORKERS`; set it to `1` for a quieter low-CPU run.
Concurrent heavy jobs are rejected unless
`SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT=1` is set deliberately.

## Model input contract

The future single model may consume causal information already emitted by the production person stack:

- YOLO person bbox geometry and confidence;
- full-frame pose keypoints/confidence/missingness normalized to the person box;
- SFSORT camera-local track state, lifecycle and association diagnostics;
- bbox motion/history already available to the tracker/feature stream;
- frame timestamps, age/gaps and sampling cadence;
- camera role: inside or outside.

Input should be represented as a bounded sequence/set sequence. The architecture can change as needed, but the Jetson runtime must remain bounded/latest-only and must not wait for future observations.

The training target should ultimately let the neural model own the crossing decision rather than accumulating a growing pile of event-specific hand rules around it.

## Current reference versus production

The best validated development reference today is:

`output/passage/scene-crossing-p043-dense-crowd-mixed-cadence.pt`

P043 keeps the same compact continuous joint-scene architecture and anonymous camera-local person/track inputs as V46. Its weights were first fine-tuned on a synthetic dense-crowd curriculum and then on synthetic 15/20/30 FPS domain variation. The runtime keeps motion-qualified anonymous support around the neural logits. A confirmed event whose neural evidence time falls outside its later observed source-departure/destination-arrival support pair is timestamped at that pair's midpoint; evidence already inside the physical handoff interval is left unchanged. On the expanded quality-clean benchmark that supported runtime currently scores **0.846 F1**; the previously recorded 0.864 result was from the smaller pre-reconciliation aggregate set.

This is an **interim reference**, not the desired final architecture, because crossing settlement still contains hand-coded logic outside the neural network.

October 1-2 architecture probes still do not justify replacing P043, but camera-local per-track temporalization is now the strongest neural direction rather than a rejected idea. The pilot uses local SFSORT IDs only to route recurrent state, never as numeric features or cross-camera identity. It exactly reproduces P043 at epoch 0 and improves an untouched 211-world synthetic holdout from **252 TP / 7 FP / 8 FN** to **255 / 6 / 5**. The previously recorded direct-neural real comparison (**20 TP / 8 FP / 3 FN** to **21 TP / 6 FP / 2 FN**) used the pre-October-2 aggregate boundary and is retained only as a historical experiment result, not as the current canonical benchmark score. It recovered the October 1 simultaneous-people entry, but still emitted too many reviewed false positives to replace the supported P043 runtime. Synthetic camera-wise counterfactual mixing provides a valid no-crossing failure family and reproduces crossing-like false scores without real labels, but counterfactual fine-tunes, live-only recurrence, live/lost partitioning, gated partitioning, anonymous all-pairs relational pooling, role-conditioned pooling, and synthetic-only decoder recalibration all traded away useful recall or failed their promotion gate. The higher-value next step is broader quality-eligible candidate-blind benchmark coverage before another architecture redesign; the next design should be driven by repeated real mechanisms rather than another suppressive residual around the same synthetic set.

P043 is now the shadow candidate in both root `config.json` and the live Jetson runtime. The live Jetson model SHA-256 (`92ebb90958fa36b263039b2a3f5fc910b27bbe8471f589dd04f0671064618ac9`) matches the validated development checkpoint exactly. A 98-world off-path Jetson runtime replay and the identical laptop seed produced the same five failure worlds and the same **122 TP / 1 FP / 4 FN**, one duplicate, zero wrong-direction result (**0.980 F1**). The Jetson core-service health check is passing with zero service restarts. This is still **shadow deployment**, not an authoritative Passage decision path. The older live checkout currently lacks `output/deploy/source_manifest.json`, so the normal deployment-alignment helper cannot yet attest the whole checkout even though the live Passage config/model bytes were verified directly.

Check this at any time:

```powershell
.\dev.ps1 validate passage status
```

## Current known limits

The Sep-18 short-gap entry has an observation-matched no-crossing counterexample under the present detector/pose/SFSORT/timing stream. That makes it an information-boundary example for the current observable set, not a useful real-data tuning target.

A separate Sep-29 long-gap exit is retained only as a 2 FPS diagnostic because the available saved context is not production-rate tracking evidence.

Neither case is a reason to stop expanding the benchmark.

## Housekeeping rules

Keep the active surface small:

- one Passage CLI;
- one active real benchmark manifest;
- one production config;
- one review/label format;
- one current model-training path.

Old experiment results belong in Git history or generated receipts, not in active state machines or duplicate benchmark manifests. Delete dead helpers when their useful behavior has moved into the active path.

Treat `output/passage/` as a working set, not a museum. Preserve source/replay roots referenced by the canonical benchmark, authoritative `reviews/` and `jetson_reviews/` state, and the current reference model/report. Synthetic dataset caches, temporary review transport batches, rejected checkpoints, probe scripts and old reports are disposable once their useful conclusion is captured in this document or Git history. Never apply that cleanup rule to the Jetson recording archive itself.

Before committing a Passage change, run the focused tests for the touched runtime/harness, `passage bench --audit`, and `git diff --check`. Before a deployment claim, also run the Jetson alignment/performance checks.
