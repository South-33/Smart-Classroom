# Development workflow

Use the root `dev.ps1` for normal laptop work. It establishes the canonical `pipeline/src` Python path so supported commands do not depend on a stale editable-install source directory.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

The production package physically lives at `pipeline/src/smartcampus/`. `pyproject.toml` packages from that directory.

## Normal validation

```powershell
.\dev.ps1 doctor
.\dev.ps1 test
pnpm --dir web exec tsc --noEmit
pnpm --dir web build
python -m compileall -q pipeline entry desktop jetson\tools
```

Use narrower tests while iterating, but run the relevant full validation before a production commit.

## Pipeline work

The live engine and recorded-video replay share the same implementation. Do not create an ad-hoc detector/face stack for a preview or benchmark.

Validate the portable contract through the root harness:

```powershell
.\dev.ps1 pipeline check
```

Canonical end-to-end replay:

```powershell
.\dev.ps1 pipeline replay <camera-a-video> <camera-b-video> `
  --config config.json `
  --registry <registry.json> `
  --output output/replay.json
```

Workload profiling wraps that same replay implementation:

```powershell
.\dev.ps1 pipeline profile `
  --manifest pipeline/evaluation/profile.example.json `
  --output output/pipeline-profile.json
```

Other active pipeline evaluations live together under `pipeline/evaluation/`. Detector/model/task overrides are for explicit comparisons only; normal runs use `config.json`.

## Entry / doorway work

Record synchronized dual-camera footage with:

```powershell
.\dev.ps1 entry record --output output/entry_recordings
```

The recorder writes capture timing metadata; use that mapping rather than assuming equal media timestamps across the two physical cameras.

Evaluate saved passage data with the appropriate entry tool:

```powershell
.\dev.ps1 entry evaluate ...
.\dev.ps1 entry raw ...
```

Doorway geometry calibration lives at `entry/calibrate.py`; passage-motion model training lives at `entry/train_motion.py`. Manual labelling is `entry/labeler.html`, and `entry/inspect.py` generates synchronized replay inspection pages.

The live passage/motion implementation is still executed inside the production `smartcampus` runtime. Entry tools import it; they do not maintain a fork.

## Enrollment work

Browser enrollment is implemented under `web/`; Jetson processing uses the already-loaded production SCRFD/AdaFace stack.

Important invariants:

- source JPEGs and their hashes are the durable source of truth;
- the Jetson verifies source media before publishing a completed replacement;
- embedding backend/preprocessing namespaces are not interchangeable;
- enrollment GPU work is bounded and lower priority than live inference;
- failure before commit leaves the previous local identity registry usable.

The research enrollment route is intentionally separate from production identity mutation. It may produce benchmark reports, but must not replace/merge the production registry. Candidate enrollment strategies should be evaluated against independently captured doorway footage before promotion.

Enrollment-template experiments live at `pipeline/evaluation/enrollment_templates.py`.

## Desktop work

Launch the normal desktop compatibility app with:

```powershell
.\dev.ps1 desktop
```

Jetson service installation directly uses:

```text
desktop/operator.py
desktop/kiosk.py
```

These clients consume shared-memory/status IPC. Do not add inference dependencies to them.

## Camera work

Camera/exposure behavior is hardware-specific; see [`cameras.md`](cameras.md). Laptop-independent camera calibration/diagnostic commands that operate on the Jetson live under `jetson/tools/`.

## Web work

```powershell
pnpm --dir web exec tsc --noEmit
pnpm --dir web build
```

If Convex production functions/schema changed, deploy Convex using the project's configured command. Vercel itself normally deploys from GitHub after the tested commit is pushed to `main`.

Do **not** use manual `vercel deploy` as the normal path.

## Jetson workflow

Connection details live in ignored `.codex/jetson.env`.

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson check
.\dev.ps1 jetson health
```

For a normal edge deployment:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson check
.\dev.ps1 jetson health
```

The sync excludes device-local credentials/runtime data and preserves device-local model artifacts unless explicitly requested. The Jetson service wrappers export `pipeline/src` and launch the current domain entrypoints, so repository moves cannot silently leave the service using an old `/src` path.

See [`../jetson/README.md`](../jetson/README.md) for services, health/telemetry, acceleration, VNC, and hardware qualification.

## Git / repository hygiene

Before committing:

```powershell
git status --short
git diff --check
```

The tracked tree should remain domain-first. Automated repository-hygiene tests reject tracked files under legacy root `src/`, `tools/`, `models/`, or `configs/`, and reject nested `AGENTS.md` files.

Generated output, local recordings, runtime registries, model caches, private environment files, and large local face checkpoints should stay ignored. Keep historical tools inside the owning domain's `archive/` directory instead of leaving retired files beside current entrypoints.
