# SmartCampus2

This repo is both the project README and the current pipeline ledger. It keeps the last trusted conclusions, the active baseline, and the next realistic benchmark candidates in one place so model decisions are grounded in evidence instead of memory.

It does **not** assume we already know the single best ML stack. The current goal is narrower: keep only the verified research, implement one fast prototype path, and make the major ML pieces swappable so the next step is benchmarking, not re-arguing theory.

## What We Know

These points held up across the better research outputs and official docs/repos.

### 1. The system is a pipeline, not one model

The doorway system should be treated as separate modules:

- person detection
- multi-object tracking
- face detection / embedding
- identity lookup
- doorway event logic
- occupancy counting

This is the right shape because identity, tracking stability, and entry/exit inference fail in different ways and need to be measured separately.

### 2. The doorway logic should not be "just draw one line"

A single line crossing rule is a weak baseline. A more reliable MVP is:

- `outside zone`
- `doorway zone`
- `inside zone`
- a per-track state machine

That handles hesitation, pause-at-door behavior, and turnarounds better than a raw one-line trigger.

### 3. Face recognition should be decided at track level, not frame level

The reliable pattern is:

- detect and track the person
- collect several usable face observations for that track
- apply face-quality gating
- aggregate identity evidence over time
- only then lock a known identity or mark the person unknown

This is higher confidence than trusting a single frame.

### 4. Face quality gating belongs in MVP

This is one of the strongest conclusions from the audit. At minimum, gate on:

- minimum face size
- face detection confidence
- blur / sharpness

If low-quality frames are allowed into enrollment or live matching, the recognition model matters less than the bad inputs.

### 4a. Enrollment quality is part of the model pipeline

Enrollment should not be treated as "upload some selfies." The current repo direction is:

- guided enrollment first
- quality-scored samples
- duplicate rejection
- coverage across frontal / left / right / tilt / distance prompts
- curated save output instead of blindly storing every accepted frame

This matters because weak or narrow enrollment often causes more practical identity drift than minor detector swaps.

### 5. Open-set thresholding is acceptable for MVP, but not "solved"

For a first prototype, this is fine:

- compare a face embedding to enrolled identities
- if best score >= threshold, accept
- else mark as unknown

But this must be calibrated on your own clips. It is a baseline, not a proven final answer.

### 6. InsightFace is the fastest strong prototype face stack, with a deployment caveat

Verified:

- the `InsightFace` codebase is MIT
- the provided pretrained face model packs are documented by InsightFace as non-commercial research only

Meaning:

- good for local prototype speed
- not automatically safe for future campus deployment

Official sources:

- [InsightFace Python package](https://github.com/deepinsight/insightface/tree/master/python-package)
- [InsightFace model licensing page](https://www.insightface.ai/services/models-commercial-licensing)

### 7. OpenCV YuNet + SFace is the cleaner-license baseline

Verified:

- OpenCV documents YuNet and SFace directly
- OpenCV publishes benchmark numbers and recommended thresholds for SFace
- the model folders publish permissive licenses

Meaning:

- this is the best clean-license baseline we currently have
- it still needs benchmarking on your doorway footage

Official sources:

- [OpenCV DNN face tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)
- [YuNet model folder](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [SFace model folder](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

### 8. Tracker choice is not settled by research alone

The tracker candidates that survived the audit are:

- `ByteTrack`
- `OC-SORT`
- `Deep-OC-SORT`

What is verified:

- `ByteTrack` is a strong modern baseline
- `OC-SORT` is a credible motion-first tracker
- `Deep-OC-SORT` is a reasonable upgrade path if close occlusions or tailgating break motion-only tracking

What is **not** verified:

- which one is best for your doorway videos

Official sources:

- [ByteTrack](https://github.com/FoundationVision/ByteTrack)
- [OC-SORT](https://github.com/noahcao/OC_SORT)
- [Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT)

### 9. Detector choice is also not settled by research alone

The detector candidates that remain reasonable are:

- `RTMDet`
- a YOLO-family detector for fast prototype iteration

What is verified:

- `RTMDet` in MMDetection is a serious real-time detector family
- MMDetection is Apache-2.0
- Ultralytics is easy to stand up quickly but comes with AGPL constraints

What is **not** verified:

- which detector is best for your exact doorway footage

Official sources:

- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [Ultralytics](https://github.com/ultralytics/ultralytics)

### 10. The current baseline is competent, but not definitive

The strongest current conclusion is not "we found the final stack." It is:

- `YOLO11n + ByteTrack + InsightFace` is a good prototype baseline
- it is strong enough to benchmark against
- it is not strong enough to declare "solved" without real doorway footage

Why this is the current baseline:

- `YOLO11n` is a practical modern detector family for fast iteration
- `ByteTrack` is a strong, simple MOT baseline
- `InsightFace` gives a fast face-recognition path with strong out-of-the-box tooling

Why this is not the final answer:

- detector and tracker gains are still possible
- face-recognition robustness likely has more headroom than the detector
- deployment licensing still matters

Official sources:

- [Ultralytics YOLO docs](https://docs.ultralytics.com/)
- [ByteTrack paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php)
- [InsightFace](https://github.com/deepinsight/insightface)

### 11. The biggest likely improvement headroom is in face recognition

The research direction that looks most promising is:

- keep the detector/tracker baseline stable first
- investigate stronger face embeddings before thrashing the rest of the stack

The reason is practical:

- doorway attendance fails more often on pose, blur, glasses, partial occlusion, and weak face crops than on generic person detection
- tracker upgrades help continuity, but usually do not rescue weak face evidence by themselves

Candidate face-recognition directions worth tracking:

- `InsightFace / ArcFace` as the current baseline
- `AdaFace` as a quality-aware embedding candidate
- `MagFace` as another quality-aware embedding candidate
- `OpenCV YuNet + SFace` as the lightweight clean-license fallback

Official sources:

- [AdaFace paper](https://arxiv.org/abs/2204.00964)
- [MagFace paper](https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html)
- [OpenCV YuNet + SFace tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)

### 12. Tracker upgrades are worth testing, but are likely a second-order gain

The practical tracker candidates still worth comparing are:

- `ByteTrack`
- `BoT-SORT`
- `OC-SORT`

What we should assume:

- `ByteTrack` stays the baseline until benchmark evidence says otherwise
- `BoT-SORT` is a reasonable higher-ID-consistency candidate
- `OC-SORT` is a speed-first candidate if simpler motion-driven tracking is enough

What we should **not** assume:

- that any tracker paper winner automatically wins on a doorway with your exact angles and behavior

Official sources:

- [BoT-SORT paper](https://arxiv.org/abs/2206.14651)
- [OC-SORT paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)

### 13. Licensing is part of model selection, not an afterthought

The repo should keep prototype speed and deployment safety separate.

Current practical caveats:

- Ultralytics YOLO is convenient, but AGPL-licensed by default
- `InsightFace` code is open source, but pretrained-pack usage still needs care for non-prototype deployment
- `OpenCV YuNet + SFace` remains the cleanest low-friction fallback

That means benchmark decisions should record both:

- performance
- licensing/deployment risk

Official sources:

- [Ultralytics licensing](https://www.ultralytics.com/license)
- [InsightFace model licensing page](https://www.insightface.ai/services/models-commercial-licensing)
- [OpenCV Zoo SFace model folder](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

### 14. FAISS is useful, but not required at MVP scale

Verified:

- FAISS is an excellent vector-search library
- for a small enrolled set, brute-force cosine matching is often already enough

This repo starts with brute-force matching for simplicity and keeps the identity store swappable.

Official source:

- [FAISS](https://github.com/facebookresearch/faiss)

## What We Do Not Know Yet

These questions are not solved by more broad research alone:

- whether `ByteTrack` or `OC-SORT` is better on your camera angle
- whether motion-only tracking is enough for your doorway
- whether `SFace` is good enough on your footage
- whether `AdaFace` or `MagFace` is worth the integration cost on your footage
- what unknown threshold is safe enough for your false-match tolerance
- whether close groups need a ReID-based tracker immediately

The only serious way to answer these is benchmarking on your own clips.

## Chosen Prototype Path

This repo implements a **fast local prototype**, not the final deployment-safe stack.

Current implementation choice:

- person tracking: `Ultralytics YOLO` with built-in tracking
- face recognition: `InsightFace`
- identity decision: brute-force cosine matching against enrolled embeddings
- doorway logic: `outside -> door -> inside` state machine
- unknown handling: session-local `Guest-N` labels

Why this path:

- lowest friction to get a working end-to-end test running on a laptop
- easy to swap later because the code isolates face logic, identity logic, and doorway logic

Why this is not the final answer:

- Ultralytics licensing is not the final deployment-safe path
- InsightFace pretrained packs are prototype-only unless replaced or licensed
- the tracker still needs benchmarking against alternatives
- face-recognition still has candidate headroom beyond the baseline

## Implementation Rules in This Repo

- prioritize working video/webcam tests over feature creep
- keep model-specific code behind interfaces
- keep enrollment and live inference separate
- avoid adding recurring-unknown clustering, FAISS, or fine-tuning before the baseline works

## Pipeline Ledger

This is the current trusted ranking of where future improvement effort should go.

### Current Stack

- detector: `YOLO11n`
- tracker: `ByteTrack`
- face detector / embedding: `InsightFace` (`SCRFD` + `ArcFace` family path)
- identity decision: aggregated per-track evidence with `accepted / hold / unknown`
- live input path: browser preview stream for camera runs, direct uploaded clip for offline runs
- enrollment: guided, pose-verified, curated samples with duplicate rejection and backend-specific embedding storage

Why this stays the baseline:

- already integrated
- already fast enough for prototype work
- benchmark harness is now built around comparing alternatives against it
- it is the right control stack for measuring whether better face recognition actually moves the result

### Next Stack To Test

This is the single most important next benchmark, especially on the current `RTX 4060 8GB` machine:

- detector: keep `YOLO11n`
- tracker: keep `ByteTrack`
- face detector: keep `SCRFD`
- face encoder: replace the current `ArcFace / InsightFace` path with `AdaFace ResNet100`
- decision logic: keep the current strict `accepted / hold / unknown` track-level aggregation

Why this is next:

- the biggest likely headroom is in face embedding robustness, not the person tracker
- `SCRFD` is already a strong face detector and should stay fixed for the first serious comparison
- `ByteTrack` is probably good enough for a doorway with low person count, so changing it now adds noise
- an `RTX 4060 8GB` is strong enough to test `AdaFace ResNet100` before prematurely falling back to smaller models

Fallback if that stack is too slow or too painful to integrate:

- same stack, but `AdaFace ResNet50`

### Ceiling Stack

This is the stack to test if the goal is "how good can this technology get on our doorway clips?" rather than "what should we deploy first?"

- detector: strongest stable YOLO-family detector that the machine can run offline without live-ingest compromises
- tracker: `BoT-SORT`
- face detector: `SCRFD`
- face encoder: `AdaFace ResNet100`
- A/B against: `MagFace ResNet100`
- input path: offline full-quality clips only, not browser live preview
- sampling: dense face sampling, quality-filtered crops, final decision only after full-track aggregation
- decision logic: strict `UNKNOWN` first, repeated agreement before accept

Why this is the ceiling stack:

- it pushes face quality and identity stability harder than the current prototype path
- it removes most of the "is the live ingest path hurting us?" ambiguity
- it tests the real technology limit before later tradeoffs for licensing, simplicity, or live FPS

This is not the default implementation target yet. It is the upper-bound benchmark.

### Practical Benchmark Order

Keep the matrix small and answer one question at a time.

1. `Current stack`
   `YOLO11n + ByteTrack + SCRFD + ArcFace / InsightFace`
2. `Next stack`
   `YOLO11n + ByteTrack + SCRFD + AdaFace ResNet100`
3. `Ceiling stack`
   `stronger YOLO + BoT-SORT + SCRFD + AdaFace ResNet100`
4. `Ceiling A/B`
   same as above, but `MagFace ResNet100`

Only after those should the repo spend time on:

1. `ByteTrack` vs `BoT-SORT` in crowded doorway clips
2. `YOLO11` vs `YOLOX` for licensing-safe deployment
3. `YuNet + SFace` as the lightweight clean-license fallback

### What To Measure

Model changes should be judged by:

- identification precision
- false known matches
- unknown rate
- usable face samples per crossing
- time to first confident match
- throughput / latency

Do **not** rank pipelines by one synthetic score alone.

## Suggested Benchmark Order

Run these cases first:

1. one person enters
2. one person exits
3. one person pauses in the doorway
4. one person turns around before fully entering
5. two people cross close together
6. one known person and one unknown person

The first measurements to care about are:

- entry/exit event precision
- occupancy drift
- false known matches
- number of usable face frames per crossing
- track fragmentation in the doorway zone

## Project Layout

- `src/smartcampus/cli.py`: CLI entrypoint
- `src/smartcampus/pipeline.py`: video loop and drawing
- `src/smartcampus/doorway.py`: doorway state machine
- `src/smartcampus/identity.py`: enrollment store and matching
- `src/smartcampus/backends/ultralytics_tracker.py`: fast prototype tracking backend
- `src/smartcampus/backends/insightface_embedder.py`: fast prototype face backend
- `config.example.json`: editable runtime settings

## Quick Start

1. Create a Python environment.
2. Install the prototype dependencies:

```bash
pip install -e .[prototype]
```

3. Enroll people from a folder laid out like:

```text
sample_enrollment/
  alice/
    1.jpg
    2.jpg
  bob/
    1.jpg
```

4. Build the enrollment file:

```bash
python -m smartcampus.cli enroll --input sample_enrollment --output data/enrolled_faces.json
```

Enrollment files now store the face-embedding backend they were created with. An `InsightFace` enrollment is not reused for `OpenCV SFace`, and vice versa.

5. Run on a video:

```bash
python -m smartcampus.cli run --source path/to/video.mp4 --config config.example.json --enrollment data/enrolled_faces.json --output-video output/annotated.mp4 --events output/events.jsonl
```

6. Run on a webcam:

```bash
python -m smartcampus.cli run --source 0 --config config.example.json --enrollment data/enrolled_faces.json
```

## Web Test UI

The repo also includes a frontend test console under `web/`. It is intentionally focused on UX for evaluation:

- load a doorway video
- switch to live webcam mode
- switch between backend-validated model presets
- tune doorway zones and thresholds
- send a run to the local Python backend
- review occupancy, sample freshness, and known vs unknown behavior
- compare recent runs in the same browser session

Start the backend API first:

```bash
pip install -e .[prototype]
python -m uvicorn smartcampus.server:app --reload --port 8000
```

Start it with:

```bash
cd web
pnpm install
pnpm dev
```

Build it with:

```bash
cd web
pnpm build
```

Current scope:

- the web UI can upload a video and launch a backend run
- the web UI can start a live camera run by webcam index
- the web UI can explain track metrics inline instead of exposing raw sentinels
- the web UI can keep a backend-compatible enrollment JSON active between runs
- the web UI can compare preset runs one at a time with recent-run cards
- the backend CLI still exists for direct debugging and scripting

The `OpenCV YuNet + SFace` preset is availability-checked at runtime. It stays disabled until these local model files exist under `data/models/`:

- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

## Next Benchmark Variants

Once the current baseline is stable, the next comparisons should be:

1. compare the current `InsightFace / ArcFace` baseline against `AdaFace ResNet100` with `YOLO11n + ByteTrack + SCRFD` held fixed
2. run the offline ceiling test with `stronger YOLO + BoT-SORT + SCRFD + AdaFace ResNet100`
3. A/B the same ceiling stack against `MagFace ResNet100`
4. compare `ByteTrack` vs `BoT-SORT` only if multi-person doorway clips show real track-switch problems
5. compare `YOLO11` vs `YOLOX` when product licensing becomes a real decision
6. compare `OpenCV YuNet + SFace` only as the lightweight clean-license fallback

That is the shortest path to answering three different questions cleanly:

- what the repo does today
- what the next likely accuracy win is
- what the real ceiling looks like on this hardware
