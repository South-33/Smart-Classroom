# Legacy Passage research archive

Do not start active Passage model work in this directory.

The active contract is `docs/passage.md` and active code lives in
`pipeline/src/smartcampus/passage/training/`. New synthetic families, model work,
failure reconstruction, confidence evaluation, and ordinary real-recording replay belong
there.

This directory contains historical experiments, old candidate studies, legacy pilot
qualification/evidence machinery, and two large synthetic implementations that still back
the narrow compatibility APIs in `training/worlds.py` and `training/timing.py`.

Rules:

- Preserve historical artifacts/receipts when they are needed for reproducibility.
- Do not treat historical `frozen` plans, candidates, thresholds, or stopping rules as
  constraints on active model development.
- Do not add a new date/version-named active experiment here.
- If active work needs to change a world/timing primitive currently backed here, migrate
  that primitive into `smartcampus.passage.training` and update the compatibility seam.
- `pilot-passage` is legacy Sep-18 prospective qualification compatibility only.
