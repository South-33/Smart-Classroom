# SmartCampus2 — Doorway Identity Pipeline

A real-time camera-based doorway tracking system for campus environments. Detects people, tracks identities across frames, rejects presentation attacks, and emits structured entry/exit events.

---

## Current Stack

| Layer | Component | Notes |
|---|---|---|
| **Person detector** | YOLO26s (Ultralytics) | Primary; YOLO11n kept as legacy control |
| **Tracker** | ByteTrack | Built into Ultralytics; strong MOT baseline |
| **Face detector** | SCRFD (InsightFace) | Part of AdaFace backend; aligned 112×112 crop |
| **Face recognizer** | AdaFace IR101 (ResNet100) | Quality-adaptive ArcFace; auto-downloads `adaface_ir101_ms1mv2.pt` |
| **Anti-spoofing (PAD)** | MiniFASNetV2-SE (facenox) | ONNX; `data/models/antispoof.onnx`; auto-downloaded; CPU ~3ms/face |
| **Embedding variance** | Built-in passive gate | Catches static-photo attacks without a model call |
| **Identity store** | Brute-force cosine matching | Per-backend embedding isolation |
| **Doorway logic** | 3-zone state machine | outside → door → inside; per-track history |
| **Primary harness** | PySide6 desktop app | `python -m smartcampus.desktop` |

---

## Pipeline Flow

```
Frame
 └─ YOLO26s → person bboxes
      └─ ByteTrack → tracked persons
           └─ (per track, every face_check_interval frames)
                │
                ├─ Quality gates (face size, blur, brightness)
                │
                ├─ SCRFD → face bbox + keypoints            ~6ms  CPU
                │
                ├─ MN3 anti-spoof check                    ~12ms  CPU
                │    └─ SPOOF → reject; AdaFace skipped entirely
                │
                ├─ AdaFace IR101 → 512-d embedding         ~25ms  GPU
                │    (only runs if MN3 passed)
                │
                ├─ Embedding variance gate                   ~0ms  CPU
                │    └─ SPOOF → reject
                │
                └─ Cosine match against enrolled identities  ~0ms  CPU
                     └─ accept / hold / unknown decision
                          └─ Doorway state machine → enter/exit event
```

Identity is decided at **track level**, not frame level: the pipeline accumulates quality-gated face observations across frames before locking a label. A track cannot be locked `accepted` if any observation fails the liveness gate.

The MN3 anti-spoof check runs **before** AdaFace so that confirmed spoof frames never pay the GPU embedding cost (~25ms saved per spoof frame per track).

---

## Anti-Spoofing (PAD)

Current correction (2026-03-26): the active FaceNox path uses the float `best_model.onnx` release, class order `index 0 = real/live, index 1 = spoof`, upstream aspect-preserving resize (`INTER_LANCZOS4` upsample / `INTER_AREA` downsample + reflect-pad), and a recommended live crop of `bbox_expand=1.5`.

Two complementary passive gates run on every face observation, **before** the identity match. MN3 runs first — **before** AdaFace — so spoof frames skip the GPU embedding cost entirely.

### 1. Anti-Spoof Model (FaceNox MiniFASNetV2-SE)
- **Model**: MiniFASNetV2-SE float ONNX (facenox/face-antispoof-onnx)
- **Format**: ONNX at `data/models/antispoof.onnx` (1.82MB; auto-downloaded if missing)
- **Input**: 128×128 RGB, square-expand crop with reflect-pad, landmark-guided PAD box, aspect-preserving resize, `/255` only
- **Output**: `[real_logit, spoof_logit]` — class 0 = real/live, class 1 = spoof
- **Live index**: `0`
- **Threshold**: `live_prob >= 0.55` passes (configurable)
- **Smoothing**: median-vote over 5 frames to suppress single-frame noise
- **Covers**: print attacks, screen replay attacks, partial video loops

### 2. Embedding Variance Gate (zero compute)
- Tracks mean pairwise cosine dissimilarity over 10 rolling AdaFace embeddings
- Real faces: variance ≈ 0.02–0.05 (natural micro-movement)
- Static photo: variance ≈ 0.0001–0.0003 (near-identical each frame)
- Threshold: `< 0.003` → flagged as spoof after 5+ frames
- **Covers**: held printouts and frozen-screen attacks that fool the CNN

Combined — a spoof must fool **both gates** to pass. In practice, the variance gate catches held photos early and the CNN catches video replays.

#### Fallback auto-download

Current correction: the auto-download target is the 1.82MB float FaceNox release (`best_model.onnx`), not the broken quantized fallback.
If `data/models/antispoof.onnx` is missing, the pipeline downloads the float FaceNox release (`best_model.onnx`, 1.82MB) as a fallback.

#### Swapping models
The gate is model-agnostic. Any ONNX with input `(1,3,H,W) float32 RGB` and output `(1,2) scores` works. Configure via `liveness.*` in your config JSON:

```json
{
  "liveness": {
    "antispoof_model_path": "data/models/your_model.onnx",
    "antispoof_input_size": 128,
    "antispoof_threshold": 0.50,
    "antispoof_debug": false
  }
}
```

Model family is auto-detected from the filename:
- Files containing `mn3`, `mobilenetv3`, `kprokofi` → `MN3Adapter`
- `antispoof.onnx` (default) or filenames with `facenox`, `minifas`, `quantized` → `FaceNoxAdapter`
- Anything else → `GenericAdapter` (uses `antispoof_live_index` from config)

Enable crop/output debug logging: `"antispoof_debug": true` or env `ANTISPOOF_DEBUG=1`.
Crops are saved to `output/antispoof_debug/`.

---

## Face Recognition — Model Registry

### Active
| Model | Notes | Docs |
|---|---|---|
| **AdaFace IR101** (ms1mv2) | Quality-adaptive; best on blurry/partial crops; 249MB | [Paper](https://arxiv.org/abs/2204.00964) · [Repo](https://github.com/mk-minchul/AdaFace) |

### Worth evaluating next
| Model | Reason to consider | Docs |
|---|---|---|
| **MagFace ResNet100** | Another strong quality-aware embedding; CVPR 2021 | [Paper](https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html) |
| **CVLFace (AdaFace v2)** | Newer CVL lab embeddings; same author as AdaFace | [Repo](https://github.com/mk-minchul/CVLface) |
| **OpenCV YuNet + SFace** | Lighter; cleanest license (Apache-2.0 confirmed); good fallback | [Tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) · [Model](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |

### Not recommended
| Model | Why not |
|---|---|
| InsightFace pretrained packs | Pretrained models are research-only license (not MIT); code is fine, packs need commercial license for deployment |

---

## Anti-Spoofing — Model Registry

### Active
| Model | Notes | Docs |
|---|---|---|
| **MiniFASNetV2-SE** (facenox) | 1.82MB float ONNX; auto-downloaded; ~3ms CPU; live_index=0; uses landmark-guided PAD boxes plus upstream resize policy | [Repo](https://github.com/facenox/face-antispoof-onnx) · [Release](https://github.com/facenox/face-antispoof-onnx/releases/tag/v1.0.0) |

### Evaluated / Available
| Model | Notes | Docs |
|---|---|---|
| **MN3** (kprokofi MobileNetV3) | CelebA-Spoof trained; live_index=0 (class 0 = real); ⚠️ current ONNX export uses torchvision architecture (untrusted) — re-export using kprokofi repo | [Repo](https://github.com/kprokofi/light-weight-face-anti-spoofing) |

### Will revisit when weights are available
| Model | Why it looks good | Status |
|---|---|---|
| **CASO-PAD** | CVPR 2025; better on 3D mask attacks; RGB-only single-frame | Repo exists but no weights yet |

---

## Tracker Registry

### Active
| Tracker | Notes | Docs |
|---|---|---|
| **ByteTrack** | Strong modern MOT baseline; ships with Ultralytics | [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php) |

### Worth testing in multi-person clips
| Tracker | Reason to consider | Docs |
|---|---|---|
| **BoT-SORT** | Better ID consistency across occlusions; also ships with Ultralytics | [Paper](https://arxiv.org/abs/2206.14651) |
| **OC-SORT** | Good when motion is clean and appearance is unreliable | [Paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html) |

---

## Person Detector Registry

### Active
| Detector | Notes | Docs |
|---|---|---|
| **YOLO26s** | Current main detector; strong accuracy/speed tradeoff | [Ultralytics docs](https://docs.ultralytics.com/) |

### Legacy control
| Detector | Notes |
|---|---|
| **YOLO11n** | Kept for historical benchmark comparisons; not the primary path |

### Licensing note
Ultralytics YOLO is AGPL-3.0. Fine for research and self-hosted campus use. Requires commercial license for SaaS or embedded commercial product distribution.

---

## Presets

### Active presets
| ID | Stack | Purpose |
|---|---|---|
| `yolo26s-bytetrack-adaface` | YOLO26s + ByteTrack + SCRFD + AdaFace | **Default** |
| `yolo26s-bytetrack-adaface-plus` | Same stack, loose face gates | Gate starvation diagnosis |
| `yolo26s-bytetrack-insightface` | YOLO26s + ByteTrack + SCRFD + ArcFace | Legacy recognition control |

### Legacy presets (loadable by ID, not shown in UI)
`yolo-bytetrack-adaface`, `yolo-bytetrack-adaface-plus`, `yolo-bytetrack-insightface`, `yolo11s-bytetrack-adaface`

---

## Project Layout

```
src/smartcampus/
  desktop.py          — PySide6 desktop harness (primary)
  runtime.py          — shared app layer (desktop + server)
  pipeline.py         — frame loop, drawing, snapshot builder
  liveness.py         — PAD gate: AntiSpoofModel (ONNX) + EmbeddingVarianceGate
  doorway.py          — 3-zone doorway state machine
  identity.py         — enrollment store + cosine matching
  jobs.py             — enrollment sessions, benchmark jobs, UI data
  config.py           — AppConfig, FaceConfig, LivenessConfig, etc.
  types.py            — TrackSnapshot, IdentityState, DoorEvent, etc.
  presets.py          — preset catalog
  pose.py             — pose estimation for guided enrollment
  cli.py              — CLI entrypoint
  server.py           — FastAPI surface (frozen; debug only)
  backends/
    adaface_embedder.py     — SCRFD + AdaFace IR101; two-step API: detect_best() → embed_detection()
    insightface_embedder.py — InsightFace ArcFace (legacy)
    opencv_sface_embedder.py — YuNet + SFace (available but not active preset)
    ultralytics_tracker.py  — YOLO + ByteTrack/BoT-SORT
    factory.py              — backend factory

data/models/
  adaface_ir101_ms1mv2.pt   — AdaFace weights (auto-downloaded on first run)
  antispoof.onnx             — MN3 anti-spoof (place here; falls back to auto-download)

tools/
  export_antispoof_mn3.py   — export kprokofi PyTorch weights → ONNX; includes validation step
  test_antispoof.py         — debug harness: run exact crop/preprocess/infer on a saved frame

web/                         — browser debug console (frozen; not the active harness)
```

---

## Quick Start

**Install:**
```bash
pip install -e ".[prototype,desktop]"
```

**Launch the desktop app:**
```bash
python -m smartcampus.desktop
```

On first run, AdaFace weights download automatically (~249MB). The anti-spoof model (`antispoof.onnx`) should already be at `data/models/` — if not, it downloads MiniFASNetV2-SE as a fallback automatically.

**Guided enrollment** (in app): open the Enrollment panel, select the identity, click Start, and follow the pose prompts (frontal, left, right, up, distance). Pose-verified embeddings are stored per-backend.

**CLI enrollment from a folder:**
```bash
python -m smartcampus.cli enroll --input sample_enrollment/ --output data/enrolled_faces.json
```

Folder format:
```
sample_enrollment/
  alice/
    1.jpg
    2.jpg
  bob/
    1.jpg
```

**CLI run on a video:**
```bash
python -m smartcampus.cli run \
  --source path/to/video.mp4 \
  --config config.example.json \
  --enrollment data/enrolled_faces.json \
  --output-video output/annotated.mp4 \
  --events output/events.jsonl
```

**CLI run on a webcam:**
```bash
python -m smartcampus.cli run --source 0 --config config.example.json --enrollment data/enrolled_faces.json
```

---

## Config Reference

Key settings in `config.example.json` (or override per-run JSON):

```json
{
  "face": {
    "match_threshold": 0.62,
    "match_margin": 0.08,
    "min_face_size": 70,
    "face_check_interval": 1
  },
  "liveness": {
    "enabled": true,
    "antispoof_threshold": 0.50,
    "antispoof_bbox_expand": 1.5,
    "antispoof_smoothing_window": 5,
    "antispoof_debug": false,
    "variance_enabled": true,
    "variance_window": 10,
    "variance_spoof_threshold": 0.003
  }
}
```

To disable liveness checking entirely: `"liveness": { "enabled": false }`.

---

## What to Measure

Model changes should be evaluated against:

- **ID precision** — correct accepted labels / total accepted
- **False known matches** — wrong identity accepted
- **Unknown rate** — real enrolled person not matched
- **Usable face samples / crossing** — how often the face gate is starved
- **Time to first confident match** — latency from entry to lock
- **Liveness false positives** — live faces incorrectly rejected
- **Throughput / latency** — frames per second on target hardware

Do not rank pipelines by a single synthetic score.

---

## Web Console (Frozen)

`web/` contains a browser debug console. It is **not** the active benchmark surface — the desktop app is. The web UI is kept for convenience workflows (preset switching, offline clip review) but receives no new features.

Start backend: `python -m uvicorn smartcampus.server:app --reload --port 8000`  
Start frontend: `cd web && pnpm install && pnpm dev`
