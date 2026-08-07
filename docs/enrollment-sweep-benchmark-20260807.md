# Enrollment sweep benchmark — 2026-08-07

This note records the phone-video experiment used to refine the orderless seven-pose enrollment sweep. The source MOV files and generated benchmark artifacts are intentionally ignored; this tracked note preserves the decision and its limits.

## Inputs

Two portrait phone sweeps were recorded by the same subject across the full left/right/up/down range:

- `data/evaluation/enrollment/phanith_full_pose_sweep_20260807.mov` — 511 decoded frames, about 17.0 s at 30 FPS.
- `data/evaluation/enrollment/phanith_full_pose_sweep_farther_20260807.mov` — 414 decoded frames, about 13.9 s at 29.9 FPS average, with the face farther away and fully in frame.

Both files are ignored by Git under `data/evaluation/`.

The extraction harness used the same MediaPipe Face Landmarker task model and browser pose/quality math as hosted enrollment: transformation-matrix yaw/pitch/roll, face scale/center, 180×180 luminance/contrast/Laplacian blur, and the same seven pose buckets. Selected frames were then embedded with the production SCRFD/AdaFace stack and evaluated on the existing doorway/liveness probe corpus.

## Coverage

The near take produced 373 browser-quality-pass frames and the farther take produced 280. Both contained usable candidates for every pose bucket. The farther take is important because its valid `down` frames never exceeded a canonical-pose score of 38 even though they were valid down poses.

That rules out a fixed canonical-pose threshold such as 60 or 70 for capture eligibility: it would create a new stuck-dot failure mode for valid users/camera geometry.

## Selection result

Within the near take, selecting the most canonical pose frame in each bucket after hard image-quality gating outperformed the old quality-weighted frame selection for the current four-template pose-cluster matcher.

| Seven-frame selection | Ranking score | Doorway recall @ .62 | Crossing recall @ .62 | Supplemental recall @ .62 |
| --- | ---: | ---: | ---: | ---: |
| Canonical-pose-first (`near_pose_full`) | **128.585** | **84.69%** | **78.26%** | **68.95%** |
| Previous full-sweep quality-weighted selection | 127.715 | 84.18% | 73.91% | 68.52% |
| Previous auto-finish selection | 127.715 | 84.18% | 73.91% | 67.90% |
| Farther-take canonical-pose-first | 127.437 | 83.67% | 73.91% | 67.51% |

The experiment supports **pose representativeness as the primary ranking signal once a frame has already passed hard quality gates**. Blur, lighting, scale, and centering remain capture eligibility gates/tie-breakers; they should not outweigh a substantially more representative head angle.

## UX decision

The hosted sweep should therefore:

1. Process actual presented camera frames when `requestVideoFrameCallback` is available, with display-rAF only as a fallback.
2. Let any quality-pass frame inside a valid pose bucket fill its dot immediately. Do not require the user to hold still or satisfy a high canonical-pose score.
3. Keep sampling while the user naturally moves and silently replace each bucket with a more canonical quality-pass frame.
4. After all seven dots have filled, keep a short background selection grace window (500 ms) before serialization so the seventh bucket is not permanently stuck with its first boundary-crossing frame.

This keeps the interaction continuous while recovering much of the representativeness benefit previously associated with the stop-and-hold flow.

## Limits

This is a single-subject capture-policy experiment, not a matcher retraining study. The new video-derived enrollments did **not** beat the previously measured original `Phanith` four-active-template identity overall (doorway recall 86.73%, supplemental recall 72.83%). Therefore this benchmark does **not** justify changing the current four-template matcher strategy or threshold.

Exhaustive subset searches in the harness can produce higher scores on this same evaluation corpus; those are exploratory/overfit results and are not production promotion evidence.
