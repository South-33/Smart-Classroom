# Doorway Entry Evidence Contract

This document defines what the doorway system is allowed to learn and what is
required before it emits an entry. It is the design input to synthetic data,
training, replay evaluation, and the 3D verifier.

## Scope

The detector and ByteTrack are upstream. This layer receives timestamped person
bounding boxes from two cameras mounted back-to-back on the fixed glass panel:

- `outside_cam`: Arducam B0497 looking into the hall.
- `inside_cam`: ELP 16MP looking into the classroom.

The layer classifies observable track motion. It does not infer that a person
entered merely because a track disappeared. Final entry is a paired temporal
decision across the two cameras.

## Physical truth

The promoted geometry source is `configs/doorway_scene_mesh.obj` with
`configs/doorway_scene_manifest.json`. These are simplified semantic exports
of the local LiDAR scan; raw scan/prototype files remain ignored.

- The clear doorway is 1.44 m wide.
- The fixed 18 cm glass panel is transparent, but people cannot walk through it.
- The camera assembly is mounted on that fixed panel at the terminal side.
- The sliding glass door is visually transparent. Its current opening limits
  navigation, not camera visibility.
- Normal operation uses the terminal-side half opening. Full opening and two
  people abreast are robustness cases, not the dominant training distribution.
- Simulated ground truth comes from the person's body trajectory through the
  physical opening. It must never be derived from bbox disappearance.

## Per-camera motion labels

Each track window produces one of these camera-role labels plus calibrated
confidence. `unknown` is an intentional result, not a failure.

### Outside camera

| Label | Observable meaning |
| --- | --- |
| `outside_approach` | The track coherently approaches the doorway handoff region. This may open a pending entry, but cannot count one. |
| `outside_pass_by` | The person travels across the hall without a doorway-directed terminal approach. |
| `outside_retreat` | The person approaches or waits, then moves back into the hall. |
| `outside_wait` | The person is stationary or queued near the doorway without a completed approach. |
| `outside_unknown` | The track is too short, occluded, fragmented, leaves an unrelated frame edge, or disappears before its motion is distinguishable. |

### Inside camera

| Label | Observable meaning |
| --- | --- |
| `inside_arrival_away` | A new track appears in the doorway handoff region and moves away into the classroom with persistent visibility. This can confirm one compatible outside approach. |
| `inside_away_existing` | A track already present beyond the handoff moves farther into the room. Direction matches an entrant, but origin does not, so it cannot confirm entry. |
| `inside_toward_door` | A classroom track moves toward the doorway; this is not entry confirmation. |
| `inside_pass_by` | A classroom track moves laterally past the doorway region. |
| `inside_wait` | A person remains near the inside doorway without clear away/toward motion. |
| `inside_unknown` | The track starts away from the handoff, is too short, fragments, is occluded, or disappears before direction is distinguishable. |

## Physical behavior matrix

| Physical behavior | Outside evidence | Inside evidence | Final result |
| --- | --- | --- | --- |
| Direct entry from hall | `outside_approach` | `inside_arrival_away` | Confirm one entry after temporal pairing. |
| Curved/left/right approach then entry | `outside_approach` | `inside_arrival_away` | Confirm one entry. |
| Pause or wait, then entry | `outside_wait` followed by `outside_approach` | `inside_arrival_away` | Confirm one entry. |
| Partial approach, then retreat | `outside_retreat` | no arrival | Reject/expire pending evidence. |
| Body partly enters, then returns to hall | `outside_retreat` or `outside_unknown` | `inside_toward_door`, brief ambiguous track, or none | Do not count. |
| Walk by close or far in either direction | `outside_pass_by` | none | Do not count. |
| Stand, sit, talk, or use the terminal | `outside_wait` | none | Do not count. |
| YOLO loses a visible person | `outside_unknown` | none | Do not count. Track loss is never positive evidence. |
| Camera/frame stream fails | no valid motion evidence | no valid motion evidence | Do not count; surface health failure separately. |
| Person already inside moves away | none | track does not originate at handoff | Do not count. |
| Person inside approaches door then returns inside | none | `inside_toward_door`, then away without a new handoff origin | Do not count. |
| Queue leader enters | leader `outside_approach` | leader `inside_arrival_away` | Confirm leader and release the next queue candidate. |
| Queue follower waits behind leader | `outside_wait` or temporarily occluded | none until leader clears | Do not count yet. |
| Queue follower enters after leader | new/coherent `outside_approach` | new `inside_arrival_away` | Confirm the next entry in order. |
| Two people enter abreast through full opening | two outside approaches when observable | two inside arrivals when observable | Count two only when both sides support cardinality; identity assignment may remain unknown. |
| One of two abreast people is not observable | one or ambiguous outside track | one or ambiguous inside track | Confirm only paired observable cardinality; abstain on the unseen person. |

## Pairing contract

1. An `outside_approach` opens one pending episode. It does not change occupancy.
2. An `inside_arrival_away` must originate near the doorway handoff and then
   persist while moving into the room. Generic inside presence is insufficient.
3. Pairing uses timestamps and room/camera roles, not frame numbers. It must work
   at effective AI rates from 5 to 30 FPS.
4. A reliable identity may pair the same person. Without identity, one-person
   doorway flow uses ordered one-to-one matching within a short handoff window.
5. Anonymous matching consumes exactly one pending outside episode. It cannot
   reuse one inside track to confirm multiple entries.
6. Multiple close candidates are matched by compatible ordered cardinality. If
   the order or count is ambiguous, the system abstains rather than guessing an
   identity or inventing an entry.
7. `outside_retreat` can reject a compatible pending/provisional episode.
8. Pending episodes expire without changing occupancy.

## Synthetic-data rules

The generator must sample physical trajectories first and project them through
the measured camera models. Camera labels are then derived from observable
motion, while final truth remains the physical trajectory.

Required variation:

- Direct, curved, shallow, and side approaches from the visible hall region.
- Close/far walk-bys in both directions.
- Approach-retreat, partial-entry-retreat, pauses, loitering, and queue waiting.
- Human height, shoulder width, pace, acceleration, pause duration, and path
  curvature within realistic pedestrian ranges.
- Effective AI rates of 5, 7.5, 10, 12.5, 15, 20, 25, and 30 FPS with physical
  duration held constant.
- Camera pose tolerances around each authored camera, without swapping roles or
  moving cameras off the fixed glass panel.
- Detection dropout at the beginning, middle, threshold, and tail of every
  behavior; bbox disappearance always maps to `unknown` unless the remaining
  observed motion independently supports another non-entry label.
- Track fragmentation and reacquisition without treating a new ID as a new
  physical person.
- One-person half-opening traffic as the dominant distribution.
- Queue leader/follower occlusion and delayed follower reveal.
- Rare full-opening two-abreast traffic, including one-visible-only cases.

Samples that never contain enough projected evidence for their intended motion
label are rejected from supervised training and retained in an abstention
evaluation set. The model is trained only on what the selected camera can see.

## Acceptance gates

Synthetic success alone is not production readiness. Before pilot authority:

- Zero false confirmed entries in the scoped synthetic adversarial suite.
- Zero entries caused solely by track disappearance or fragmentation.
- At least 97% recall for entries where both camera-role motions are observable;
  physical crossings outside camera evidence remain unresolved, not guessed.
- Zero reuse of one inside arrival across multiple outside candidates.
- Correct queue cardinality and release ordering.
- Correct original, mirrored, and time-resampled results at 5-30 FPS.
- Explicit abstention when one side lacks sufficient visibility.
- Pass at least 500 synchronized real entry/no-entry episodes with zero false
  confirmations and zero missed observable entries, including the known walk-up
  and walk-back negative, before occupancy or attendance is changed.
- Complete a 24-hour paired-camera soak without duplicate cardinality or a
  stream/track health failure producing an entry.

Until the real paired replay gate passes, the reconciled result remains shadow
telemetry rather than attendance authority.
