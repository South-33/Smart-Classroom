# Passage detection

This file records only the passage decisions that are easy to violate and costly to
rediscover. Read the active code for schemas, feature names, CLI arguments, and
implementation details. Historical V30/V32 material is reproducibility evidence, not
architecture guidance.

## Goal and hard boundary

Passage learns one camera-local question:

```text
crossing | not_crossing
```

Reuse the existing two-camera perception path: YOLO person detection -> SFSORT ->
shared full-frame pose. Passage may consume bbox motion, detector confidence, actual
pose keypoints/confidences/masks, camera role, and elapsed time already produced by
that path.

Do not give PassageNet names, face/body embeddings, tracker or continuity IDs as
semantic inputs, pixels/crops, cross-camera identity, occupancy state, another
detector/tracker/pose model, extra cameras, or another hardware signal. Synthetic
actor identity is label/diagnostic truth only.

The first model stays deliberately small: one bounded variable-length numeric
sequence into the fixed small GRU in `passage/track_sequence.py`. A weak result is a
reason to inspect evidence and data first, not to start architecture search.

## Ownership and lifetime

One owner produces each kind of truth:

- SFSORT owns ordinary camera-local association and dropout recovery.
- Recognition owns enrolled identity. Passage must also work when identity is absent.
- Passage owns only its short numeric sequence and pending crossing evidence.
- The engine-owned `status.presence` is the current live room snapshot while Passage
  is disabled. Attendance is history, not a second live occupancy cache.
- Recording owns exact-frame evidence. Do not reconstruct recording facts from the
  slower status snapshot.

Do not build a second tracker inside Passage. A future very short same-camera
fragment repair is allowed only if the shared continuity/identity owner can prove the
alias from evidence it already owns. General unknown-to-unknown stitching and all
cross-camera identity stitching are out of scope. The first training baseline does
not require fragment stitching.

All temporary state must be bounded by time/size. Current development bounds are
about 10 Hz sampling and 5 seconds of recent history. There is no semantic minimum
duration; two real observations are merely the smallest sequence that contains
motion. A person visible for minutes must cost the same passage memory as one visible
for a few seconds.

## Pose and timing

There is no doorway-distance gate for pose. Pose is a shared full-frame model when a
camera has tracked people. Never reintroduce a bottom-edge/doorway pose gate as a
Passage optimization.

Missing frames are missing evidence, not fake rows. Preserve real timestamps so the
next observation carries the real elapsed time. The synthetic successor introduces
bounded camera-update gaps **before pose and SFSORT**. That one stressor therefore
tests tracker continuity and gives Passage realistic irregular `delta_seconds`
without inventing teleports or another timing subsystem.

SFSORT aging is frame based, so effective camera/inference cadence still matters to
its wall-clock recovery behavior. Measure that on installed-camera data rather than
assuming nominal FPS.

## Runtime policy

Start lifecycle-first rather than continuously evaluating every frame:

- one early/start decision after a short observation horizon (currently about 1 s);
- one end decision when the tracker episode genuinely expires, using the final
  bounded history and the last real observation.

A short episode ending before the start horizon is still eligible if it has enough
real observations. Add rolling inference only after installed-camera evidence shows
real crossings that routinely happen inside long-lived tracks and cannot be observed
at either lifecycle boundary.

The model does not learn entry vs exit. Direction comes from camera role plus whether
the evidence is from the start or end boundary. The two cameras may produce evidence
for the same physical crossing; settle that evidence with a bounded one-to-one
matcher, not a global cooldown. Two people crossing together must remain two events.

Small delay is acceptable. Prefer a correct event after bounded settlement over an
instant guess plus a growing state machine of corrections.

Camera/pipeline restart, source-clock discontinuity, or unavailable camera resets
temporary passage state. Sensor disappearance is not a person exit, and people
already visible after restart are not automatic entries.

## Data and training contract

Training must cross the same important boundaries as production:

```text
physical synthetic world
  -> detector-like observations/noise
  -> production SFSORT
  -> articulated/noisy pose
  -> runtime-shaped bounded sequence
  -> fixed small PassageNet
```

Keep the simulator ugly enough to expose production failure modes: misses and weak
detections, irregular cadence, clipping, pose loss/noisy joints, late acquisition,
early disappearance, slow/fast crossings, retreat/pass-by/linger/out-and-back hard
negatives, crowds, tracker fragmentation, duplicate tracks, ID switches, and mixed
tracks. Do not clean tracker corruption out of the training/evaluation stream.

Do not use actor truth to repair tracker IDs before training. That would give the
model a continuity oracle production does not have. Likewise, do not add arbitrary
box teleports; skipped real observations already produce physically consistent
larger spatial steps with the correct elapsed time.

Derive at most one start and one end sample per local tracker episode rather than
every rolling prefix. Split worlds/sessions before deriving samples so related
windows cannot leak between train and evaluation.

The development loop is intentionally narrow:

```text
generate -> train fixed model -> inspect exact failures
         -> improve data/simulation/representation -> retrain
         -> replay installed-camera recordings
```

Classify real failures before changing the model: detector/visibility, tracker,
episode construction, model classification, or event settlement. Information that
never reached Passage remains an upstream/unobservable failure; do not make the GRU
guess through camera outages or observationally inseparable people.

## Qualification and historical boundary

The current front door is:

```powershell
.\dev.ps1 validate passage-successor ...
```

Synthetic success is development evidence only. Production promotion needs reviewed
installed-camera truth and then whole-Jetson latency, throughput, memory, power, and
thermal qualification. Keep physical-event precision/recall separate from upstream
observability. The historical >=98% precision bar remains a useful minimum, not proof
that a synthetic run is production-ready.

Production Passage remains disabled until the successor qualifies. While disabled,
`status.passage` advertises disabled state only; it is not an occupancy source.

`pipeline/src/smartcampus/passage/production_profile.py` and hash-bound historical
passage files/receipts must remain byte-for-byte reproducible. `dev.ps1 validate
passage` and `pilot-passage` are historical tools, not alternate current designs.
Do not create a separate passage handoff/resume document; update this contract when a
non-obvious design decision actually changes.
