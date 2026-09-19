"""Active synthetic-world API for Passage model development.

Model-development code should import world geometry/generators from this module,
not from the historical ``passage_research`` namespace.  The implementation is
temporarily backed by the legacy physical/crowded harnesses so old receipts and
experiments remain reproducible while the active training surface stays small.

When one of these primitives needs substantive work, migrate that primitive into
``smartcampus.passage.training`` instead of adding another experiment module.
"""

from pipeline.validation.experiments.passage_research.crowded_harness import (
    CrowdedWorld,
    crowded_detection_frame_count,
    generate_archive_failure_family_worlds,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    generate_mirrored_crowded_worlds,
    generate_reverse_edge_linger_worlds,
    generate_slow_passage_worlds,
    truth_for_crowded_world,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    Actor,
    Camera,
    ObservationStressProfile,
    ProjectedBody,
    Role,
    Scene,
    TruthEvent,
    World,
    _StressState,
    _tracker_args,
    actor_state,
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    generate_inside_edge_entry_worlds,
    generate_near_jamb_worlds,
    generate_worlds,
    ideal_detection,
    installed_research_cameras,
    modest_observation_stress,
    sensitivity_research_cameras,
    stressed_detection,
    truth_for_world,
)

__all__ = [
    "Actor",
    "Camera",
    "CrowdedWorld",
    "ObservationStressProfile",
    "ProjectedBody",
    "Role",
    "Scene",
    "TruthEvent",
    "World",
    "_StressState",
    "_tracker_args",
    "actor_state",
    "calibrated_observation_stress_v1",
    "calibrated_observation_stress_v2",
    "crowded_detection_frame_count",
    "generate_archive_failure_family_worlds",
    "generate_crowded_detection_stream",
    "generate_crowded_worlds",
    "generate_inside_edge_entry_worlds",
    "generate_mirrored_crowded_worlds",
    "generate_near_jamb_worlds",
    "generate_reverse_edge_linger_worlds",
    "generate_slow_passage_worlds",
    "generate_worlds",
    "ideal_detection",
    "installed_research_cameras",
    "modest_observation_stress",
    "sensitivity_research_cameras",
    "stressed_detection",
    "truth_for_crowded_world",
    "truth_for_world",
]
