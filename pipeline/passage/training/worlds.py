"""Active synthetic-world API for Passage model development."""

from dataclasses import dataclass
from bisect import bisect_right
import math

from pipeline.passage.training.crowded_worlds import (
    CrowdedWorld,
    crowded_detection_frame_count,
    generate_archive_failure_family_worlds,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    generate_dense_crowd_worlds,
    generate_continuous_stream_worlds,
    generate_handoff_robustness_worlds,
    generate_local_multiplicity_worlds,
    generate_mirrored_crowded_worlds,
    generate_multi_crossing_worlds,
    generate_reverse_edge_linger_worlds,
    generate_slow_passage_worlds,
)
from pipeline.passage.training.physical_worlds import (
    Actor as _LegacyActor,
    Camera,
    ObservationStressProfile,
    ProjectedBody,
    Role,
    Scene,
    TruthEvent,
    World,
    _StressState,
    _tracker_args,
    actor_state as _legacy_actor_state,
    generate_inside_edge_entry_worlds,
    generate_near_jamb_worlds,
    generate_worlds,
    ideal_detection,
    installed_research_cameras,
    modest_observation_stress,
    sensitivity_research_cameras,
    stressed_detection,
    synthetic_observation_stress,
)


@dataclass(frozen=True, slots=True)
class Actor:
    """Active actor contract with optional reconstruction trajectory controls.

    Historical generators still return their frozen actor rows. Active code only
    depends on this shared attribute surface, so reconstruction-specific controls
    can grow here without changing archived experiment behavior.
    """

    actor_id: str
    scenario: str
    x: float
    height: float
    start_ms: float = 300.0
    end_ms: float = 4200.0
    near_offset_x_m: float = 0.55
    near_y_m: float = 0.36
    sweep_width_m: float = 0.28
    sweep_depth_m: float = 0.06
    exit_crossing_offset_x_m: float = 0.0
    retreat_x_m: float = 1.65
    retreat_y_m: float = 1.20
    entry_excursion_x_m: float = 0.0
    entry_excursion_y_m: float = 0.0
    # Reconstruction-only source-side depth for edge-entry paths. The default
    # preserves the historical trajectory exactly; failure families may opt in
    # to a closer outside-side start without changing shared camera geometry.
    entry_source_y_m: float = -1.45
    # Relative time keeps source-clock phase shifts independent of motion.
    floor_trajectory: tuple[tuple[float, float, float], ...] = ()
    floor_distance_m: tuple[float, ...] = ()
    floor_headings: tuple[tuple[float, float], ...] = ()
    seated: bool = False


_INSIDE_EDGE_EXIT_SCENARIOS = {
    "inside_edge_exit_left",
    "inside_edge_exit_right",
}
_INSIDE_EDGE_ENTRY_SCENARIOS = {
    "inside_edge_entry_left",
    "inside_edge_entry_right",
}
_NO_CROSS_RECONSTRUCTION_SCENARIOS = {
    "inside_camera_sweep_retreat_left",
    "inside_camera_approach_return_left",
    "hidden_entry_prefix_retreat",
    "inside_entry_suffix",
    "hidden_exit_prefix_retreat",
    "outside_exit_suffix",
    "outside_wide_passby",
}
_APPROACH_THEN_EXIT_SCENARIOS = {
    "inside_camera_approach_then_exit_left",
}
_FRAGMENTED_HANDOFF_SCENARIOS = {
    "fragmented_jamb_exit",
}
_CROSSING_SCENARIOS = {
    "entry",
    "exit",
    "near_jamb_entry",
    "near_jamb_exit",
    "inside_edge_entry_left",
    "inside_edge_entry_right",
    "inside_edge_exit_left",
    "inside_edge_exit_right",
    "inside_camera_approach_then_exit_left",
    "fragmented_jamb_exit",
    "exit_return_entry",
}


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def actor_state(
    actor: Actor | _LegacyActor,
    timestamp_ms: float,
) -> tuple[tuple[float, float, float], tuple[float, float]] | None:
    """Return active world motion while preserving historical scenarios exactly.

    The edge-exit path reconstructs a near-camera inside sweep before the actor
    physically crosses behind Camera A. This lets the final visible endpoint be
    edge -> middle -> edge with growing scale even though the actual doorway
    crossing happens shortly afterward while Camera A can no longer see them.
    Existing scenarios continue to delegate byte-for-byte to the historical
    primitive.
    """

    scenario = str(actor.scenario)
    if scenario == "goal_walk":
        if not actor.start_ms <= timestamp_ms <= actor.end_ms:
            return None
        path = actor.floor_trajectory
        if len(path) < 2:
            raise ValueError("goal_walk requires a simulated floor trajectory")
        progress = (timestamp_ms - actor.start_ms) / max(1.0, actor.end_ms - actor.start_ms)
        index = min(len(path) - 2, max(0, bisect_right(path, (progress, math.inf, math.inf)) - 1))
        a, b = path[index], path[index + 1]
        fraction = (progress - a[0]) / max(1e-12, b[0] - a[0])
        heading = (b[1] - a[1], b[2] - a[2])
        # Preserve the most recent facing direction while waiting in a queue.
        if actor.floor_headings:
            heading = actor.floor_headings[index]
        else:
            previous_index = index
            while math.hypot(*heading) < 1e-9 and previous_index > 0:
                previous_index -= 1
                heading = (path[previous_index + 1][1] - path[previous_index][1],
                           path[previous_index + 1][2] - path[previous_index][2])
        return ((a[1] + fraction * (b[1] - a[1]), a[2] + fraction * (b[2] - a[2]), 0.0), heading)
    if scenario not in (
        _INSIDE_EDGE_ENTRY_SCENARIOS
        | _INSIDE_EDGE_EXIT_SCENARIOS
        | _NO_CROSS_RECONSTRUCTION_SCENARIOS
        | _APPROACH_THEN_EXIT_SCENARIOS
        | _FRAGMENTED_HANDOFF_SCENARIOS
    ):
        return _legacy_actor_state(actor, timestamp_ms)
    if timestamp_ms < actor.start_ms or timestamp_ms > actor.end_ms:
        return None
    progress = (float(timestamp_ms) - actor.start_ms) / max(
        1.0, float(actor.end_ms - actor.start_ms)
    )
    if scenario == "fragmented_jamb_exit":
        # Purpose-built reconstruction of Session4's first exit. Keep the
        # actor very close to the inside camera before the doorway so a
        # post-retirement fragment can respawn as a large/clipped box, then
        # continue outward immediately after the crossing. The historical
        # near-jamb primitive lingers near the partition on both sides; over a
        # long retirement-stress trajectory that can delay Camera B beyond the
        # bounded settlement horizon and tests a different failure mechanism.
        shelf_y = max(0.30, float(getattr(actor, "near_y_m", 0.36)))
        pre_cross_y = max(0.24, shelf_y - 0.08)
        if progress <= 0.42:
            # Camera A's synthetic lens front is at y ~= 0.22 m. Approach a
            # near-camera shelf without passing behind the lens before the
            # forced retirement gap ends.
            local = _smoothstep(progress / 0.42)
            y = 1.35 + (shelf_y - 1.35) * local
        elif progress <= 0.47:
            local = _smoothstep((progress - 0.42) / 0.05)
            y = shelf_y + (pre_cross_y - shelf_y) * local
        elif progress <= 0.5:
            # Cross only in the final short leg. This leaves roughly the same
            # bottom-clipped source fragment seen immediately before the real
            # Session4 exit, instead of making the synthetic actor invisible
            # behind Camera A for the last half-second.
            local = _smoothstep((progress - 0.47) / 0.03)
            y = pre_cross_y * (1.0 - local)
        else:
            outward = min(1.0, max(0.0, 2.0 * progress - 1.0))
            # The handoff reconstruction should enter Camera B promptly after
            # crossing.  A smoothstep here keeps the actor near the partition
            # for several seconds on the long retirement-stress trajectory,
            # which creates an evidence desert unlike Session4.  A square-root
            # ramp clears the near-partition blind region early while remaining
            # monotonic and ending at the same physical point.
            y = -1.45 * math.sqrt(outward)
        x = float(actor.x) - 0.012 * math.sin(progress * math.pi)
        return ((x, y, 0.0), (0.0, -1.0))
    if scenario == "hidden_exit_prefix_retreat":
        # Counterfactual hard negative for anonymous long-gap transfer. Match
        # the ordinary exit path exactly through the visible source prefix.
        # After a quarter of the trajectory, which is later than the P019/P028
        # forced source blackout, mirror the remaining exit path back into the
        # room. Mirroring preserves arc length, so actor_at_speed gives the
        # same duration and visible time parameterization as an equal-speed exit.
        exit_y = 1.60 - 3.05 * _smoothstep(progress)
        exit_x = float(actor.x) - 0.05 * math.sin(progress * math.pi)
        turn_progress = 0.25
        turn_y = 1.60 - 3.05 * _smoothstep(turn_progress)
        if progress <= turn_progress:
            return ((exit_x, exit_y, 0.0), (0.0, -1.0))
        return ((exit_x, 2.0 * turn_y - exit_y, 0.0), (0.0, 1.0))
    if scenario in {"hidden_entry_prefix_retreat", "inside_entry_suffix"}:
        # Short-gap entry counterfactuals. Both use the exact near-jamb entry
        # trajectory while it is visible, then reflect only the hidden portion
        # across a fixed y plane. Reflection preserves path length, so an equal
        # speed gives the same duration and visible time parameterization as a
        # true near_jamb_entry without either counterfactual crossing y=0.
        if progress <= 0.5:
            normalized = 1.0 - 2.0 * progress
            entry_y = -1.45 * normalized * normalized
        else:
            normalized = 2.0 * progress - 1.0
            entry_y = 1.60 * normalized * normalized
        entry_x = float(actor.x) + 0.012 * math.sin(progress * math.pi)
        # Align the two hidden turn points to actor_at_speed's 1/256 arc-length
        # integration grid. This makes the reflected path numerically identical
        # in total length to the true entry, not merely analytically equivalent.
        turn_progress = 0.4375 if scenario == "hidden_entry_prefix_retreat" else 0.5625
        if turn_progress <= 0.5:
            normalized = 1.0 - 2.0 * turn_progress
            turn_y = -1.45 * normalized * normalized
        else:
            normalized = 2.0 * turn_progress - 1.0
            turn_y = 1.60 * normalized * normalized
        if scenario == "hidden_entry_prefix_retreat":
            if progress <= turn_progress:
                return ((entry_x, entry_y, 0.0), (0.0, 1.0))
            return ((entry_x, 2.0 * turn_y - entry_y, 0.0), (0.0, -1.0))
        if progress < turn_progress:
            return ((entry_x, 2.0 * turn_y - entry_y, 0.0), (0.0, -1.0))
        return ((entry_x, entry_y, 0.0), (0.0, 1.0))
    if scenario == "outside_exit_suffix":
        # Independent outside-only actor that reproduces the visible suffix of
        # an ordinary exit without ever occupying the inside half-plane. This
        # is a counterfactual destination for testing whether anonymous local
        # observations can distinguish a real transfer from unrelated activity.
        exit_progress = 0.80 + 0.20 * progress
        y = 1.60 - 3.05 * _smoothstep(exit_progress)
        x = float(actor.x) - 0.05 * math.sin(exit_progress * math.pi)
        return ((x, y, 0.0), (0.0, -1.0))
    if scenario in _INSIDE_EDGE_ENTRY_SCENARIOS:
        # The reviewed near-camera entry reaches Camera A immediately after the
        # doorway crossing, while the actor is still very large in-frame, then
        # fans laterally and recedes into the room.  The historical primitive
        # started the lateral fan before the partition, which moved the actor
        # away from Camera A too early and produced the opposite scale trend.
        side = -1.0 if scenario.endswith("_left") else 1.0
        source_y = float(getattr(actor, "entry_source_y_m", -1.45))
        source_depth_is_overridden = source_y > -1.45 + 1e-9
        near_y_floor = 0.12 if source_depth_is_overridden else 0.26
        near_y = max(near_y_floor, float(getattr(actor, "near_y_m", 0.36)))
        fan_width = max(0.20, float(getattr(actor, "sweep_width_m", 0.28)))
        raw_retreat_x = float(getattr(actor, "retreat_x_m", 1.65))
        raw_retreat_y = float(getattr(actor, "retreat_y_m", 1.20))
        base_x = float(actor.x)
        excursion_x = max(0.0, float(getattr(actor, "entry_excursion_x_m", 0.0)))
        excursion_y = float(getattr(actor, "entry_excursion_y_m", 0.0))
        if excursion_x > 0.0 and excursion_y > near_y:
            # Some near-camera entries do not fan monotonically toward their
            # eventual room-side edge. They first move across Camera A's field
            # toward image center, continue deeper for a short shoulder, then
            # return sharply toward the eventual side. Keep this optional so
            # the established entry primitive is byte-for-byte unchanged when
            # reconstruction families do not request the excursion.
            retreat_x = max(0.40, raw_retreat_x)
            retreat_y = max(0.35, raw_retreat_y)
            shoulder_y = max(excursion_y + max(0.05, float(actor.sweep_depth_m)), retreat_y)
            points = (
                (base_x, source_y),
                (base_x, 0.0),
                (base_x + side * 0.05, near_y),
                (base_x - side * excursion_x, excursion_y),
                (base_x - side * excursion_x * 0.55, shoulder_y),
                (base_x + side * retreat_x, retreat_y),
                (
                    base_x + side * (retreat_x + 0.35),
                    retreat_y + 0.45,
                ),
            )
            knots = (0.0, 0.42, 0.52, 0.64, 0.72, 0.86, 1.0)
        else:
            retreat_x = max(0.80, raw_retreat_x)
            retreat_y = max(0.85, raw_retreat_y)
            points = (
                (base_x, source_y),
                (base_x, 0.0),
                (base_x + side * 0.05, near_y),
                (base_x + side * fan_width, near_y + 0.24),
                (base_x + side * retreat_x, retreat_y),
            )
            knots = (0.0, 0.42, 0.56, 0.70, 1.0)
        segment = next(
            (index for index in range(len(knots) - 1) if progress <= knots[index + 1]),
            len(knots) - 2,
        )
        span = max(1e-9, knots[segment + 1] - knots[segment])
        local = _smoothstep((progress - knots[segment]) / span)
        start = points[segment]
        end = points[segment + 1]
        x = start[0] + (end[0] - start[0]) * local
        y = start[1] + (end[1] - start[1]) * local
        return ((x, y, 0.0), (end[0] - start[0], end[1] - start[1]))
    if scenario == "inside_camera_sweep_retreat_left":
        near_y = max(0.12, float(getattr(actor, "near_y_m", 0.36)))
        sweep_width = max(0.05, float(getattr(actor, "sweep_width_m", 0.28)))
        retreat_x = max(0.25, float(getattr(actor, "retreat_x_m", 1.65)))
        retreat_y = max(0.35, float(getattr(actor, "retreat_y_m", 1.20)))
        base_x = float(actor.x)
        points = (
            (base_x + sweep_width * 0.80, max(0.12, near_y - 0.16)),
            (base_x + sweep_width, near_y + 0.10),
            (base_x + 0.05, near_y),
            (base_x - 0.05, near_y + 0.02),
            (base_x - retreat_x, retreat_y),
        )
        knots = (0.0, 0.18, 0.42, 0.62, 1.0)
        segment = next(
            (index for index in range(len(knots) - 1) if progress <= knots[index + 1]),
            len(knots) - 2,
        )
        span = max(1e-9, knots[segment + 1] - knots[segment])
        local = _smoothstep((progress - knots[segment]) / span)
        start = points[segment]
        end = points[segment + 1]
        x = start[0] + (end[0] - start[0]) * local
        y = start[1] + (end[1] - start[1]) * local
        return ((x, y, 0.0), (end[0] - start[0], end[1] - start[1]))
    if scenario == "inside_camera_approach_return_left":
        # Inside-only hard negative: start deeper and left of Camera A's view,
        # sweep toward image center, then approach the camera while returning
        # left. Apparent scale grows strongly, but y remains positive for the
        # whole path so there is no partition crossing.
        near_y = max(0.12, float(getattr(actor, "near_y_m", 0.38)))
        deep_y = max(near_y + 0.18, float(getattr(actor, "retreat_y_m", 0.72)))
        center_depth = max(0.0, float(getattr(actor, "sweep_depth_m", 0.10)))
        sweep_width = max(0.20, float(getattr(actor, "sweep_width_m", 0.80)))
        return_width = max(0.12, float(getattr(actor, "retreat_x_m", 0.42)))
        base_x = float(actor.x)
        points = (
            (base_x - sweep_width, deep_y),
            (base_x - sweep_width * 0.38, deep_y + center_depth * 0.45),
            (base_x, deep_y + center_depth),
            (
                base_x - return_width * 0.16,
                max(near_y + 0.12, deep_y * 0.72),
            ),
            (base_x - return_width, near_y),
        )
        knots = (0.0, 0.24, 0.50, 0.72, 1.0)
        segment = next(
            (index for index in range(len(knots) - 1) if progress <= knots[index + 1]),
            len(knots) - 2,
        )
        span = max(1e-9, knots[segment + 1] - knots[segment])
        local = _smoothstep((progress - knots[segment]) / span)
        start = points[segment]
        end = points[segment + 1]
        x = start[0] + (end[0] - start[0]) * local
        y = start[1] + (end[1] - start[1]) * local
        return ((x, y, 0.0), (end[0] - start[0], end[1] - start[1]))
    if scenario == "inside_camera_approach_then_exit_left":
        # Positive continuation of the reviewed inside approach/return shape.
        # The early path intentionally matches the hard-negative mechanism:
        # deeper-left -> image center -> near-camera return-left, all while
        # physically inside. The same actor then continues through one exit.
        # Camera A can lose the actor near the final inside point, so runtime
        # end evidence may remain the same approach-like history even though
        # truth crosses shortly afterward. This is the lifecycle ambiguity the
        # real Session-4 A:7 track exposed and must be learned from trajectories,
        # not patched with a hand-written end rule.
        near_y = max(0.12, float(getattr(actor, "near_y_m", 0.38)))
        deep_y = max(near_y + 0.18, float(getattr(actor, "retreat_y_m", 0.72)))
        center_depth = max(0.0, float(getattr(actor, "sweep_depth_m", 0.10)))
        sweep_width = max(0.20, float(getattr(actor, "sweep_width_m", 0.80)))
        return_width = max(0.12, float(getattr(actor, "retreat_x_m", 0.42)))
        crossing_offset = max(
            0.0, float(getattr(actor, "exit_crossing_offset_x_m", 0.0))
        )
        base_x = float(actor.x)
        crossing_x = base_x - crossing_offset
        points = (
            (base_x - sweep_width, deep_y),
            (base_x - sweep_width * 0.38, deep_y + center_depth * 0.45),
            (base_x, deep_y + center_depth),
            (
                base_x - return_width * 0.16,
                max(near_y + 0.12, deep_y * 0.72),
            ),
            (base_x - return_width, near_y),
            (crossing_x, 0.0),
            (crossing_x - 0.08, -1.10),
        )
        # Spend most of the trajectory on the reviewed inside mechanism. The
        # physical crossing is a later continuation, not a replacement for it.
        knots = (0.0, 0.18, 0.38, 0.55, 0.72, 0.88, 1.0)
        segment = next(
            (index for index in range(len(knots) - 1) if progress <= knots[index + 1]),
            len(knots) - 2,
        )
        span = max(1e-9, knots[segment + 1] - knots[segment])
        local = _smoothstep((progress - knots[segment]) / span)
        start = points[segment]
        end = points[segment + 1]
        x = start[0] + (end[0] - start[0]) * local
        y = start[1] + (end[1] - start[1]) * local
        return ((x, y, 0.0), (end[0] - start[0], end[1] - start[1]))
    if scenario == "outside_wide_passby":
        width = max(0.50, float(getattr(actor, "sweep_width_m", 3.40)))
        center_y = min(-0.20, float(getattr(actor, "near_y_m", -0.75)))
        depth = max(0.0, float(getattr(actor, "sweep_depth_m", 0.18)))
        smooth = _smoothstep(progress)
        x = float(actor.x) - width * 0.5 + width * smooth
        y = center_y - depth * math.sin(progress * math.pi)
        return ((x, y, 0.0), (1.0, -depth * math.cos(progress * math.pi)))

    side = 1.0 if scenario.endswith("_left") else -1.0
    near_x = float(actor.x) + side * float(getattr(actor, "near_offset_x_m", 0.55))
    near_y = float(getattr(actor, "near_y_m", 0.36))
    sweep_width = max(0.02, float(getattr(actor, "sweep_width_m", 0.28)))
    sweep_depth = float(getattr(actor, "sweep_depth_m", 0.06))
    crossing_x = float(actor.x) + side * float(
        getattr(actor, "exit_crossing_offset_x_m", 0.0)
    )

    # Waypoints deliberately separate visible near-camera motion from physical
    # crossing. Camera A sits just inside the partition and looks into the room,
    # so after the final near-field point the actor naturally moves behind it.
    points = (
        (float(actor.x) + side * 0.18, 1.20),
        (near_x, near_y),
        (near_x + side * sweep_width, near_y + sweep_depth),
        (near_x + side * 0.04, max(0.24, near_y - 0.02)),
        (crossing_x, 0.0),
        (crossing_x - side * 0.05, -1.10),
    )
    knots = (0.0, 0.34, 0.47, 0.61, 0.78, 1.0)
    segment = next(
        (index for index in range(len(knots) - 1) if progress <= knots[index + 1]),
        len(knots) - 2,
    )
    span = max(1e-9, knots[segment + 1] - knots[segment])
    local = _smoothstep((progress - knots[segment]) / span)
    start = points[segment]
    end = points[segment + 1]
    x = start[0] + (end[0] - start[0]) * local
    y = start[1] + (end[1] - start[1]) * local
    heading = (end[0] - start[0], end[1] - start[1])
    return ((x, y, 0.0), heading)


def _truth_for_actor(world_id: str, actor: Actor | _LegacyActor) -> list[TruthEvent]:
    scenario = str(actor.scenario)
    if scenario == "goal_walk":
        # Truth comes from realized center motion, not the requested goal.
        result = []
        previous = None
        last_plane = None
        for fraction, x, y in actor.floor_trajectory:
            if y == 0:
                last_plane = (fraction, x)
                continue
            if previous is not None and previous[2] * y < 0:
                before, old_x, old_y = previous
                alpha = -old_y / (y - old_y)
                crossing_x = old_x + (x - old_x) * alpha
                crossing_fraction = before + (fraction - before) * alpha
                if last_plane is not None:
                    crossing_fraction, crossing_x = last_plane
                if not Scene().doorway_min_x <= crossing_x <= Scene().doorway_max_x:
                    raise ValueError("simulated actor crossed the partition outside the doorway")
                result.append(TruthEvent(world_id=world_id, actor_id=actor.actor_id,
                    occurrence=len(result), direction="entry" if y > old_y else "exit",
                    timestamp_ms=actor.start_ms + crossing_fraction * (actor.end_ms - actor.start_ms)))
            previous = (fraction, x, y)
            last_plane = None
        return result
    if scenario not in _CROSSING_SCENARIOS:
        return []
    crossings: list[tuple[str, float]] = []
    previous: tuple[float, float] | None = None
    duration = float(actor.end_ms - actor.start_ms)
    for index in range(4001):
        timestamp_ms = float(actor.start_ms) + duration * index / 4000.0
        state = actor_state(actor, timestamp_ms)
        if state is None:
            continue
        y = float(state[0][1])
        if previous is not None and (
            (previous[1] <= 0.0 < y) or (previous[1] >= 0.0 > y)
        ):
            t0, y0 = previous
            delta_y = y - y0
            if abs(delta_y) > 1e-12:
                fraction = -y0 / delta_y
                crossing_ms = t0 + (timestamp_ms - t0) * fraction
                direction = "entry" if y > y0 else "exit"
                if not crossings or abs(crossing_ms - crossings[-1][1]) > 1e-6:
                    crossings.append((direction, crossing_ms))
        previous = (timestamp_ms, y)

    if scenario == "exit_return_entry":
        if [direction for direction, _ in crossings] != ["exit", "entry"]:
            raise RuntimeError(
                f"out-and-back actor {actor.actor_id} expected exit+entry, got {crossings}"
            )
    elif len(crossings) != 1:
        raise RuntimeError(
            f"crossing actor {actor.actor_id} expected one crossing, got {crossings}"
        )
    return [
        TruthEvent(
            world_id=world_id,
            actor_id=actor.actor_id,
            occurrence=occurrence,
            direction=direction,  # type: ignore[arg-type]
            timestamp_ms=crossing_ms,
        )
        for occurrence, (direction, crossing_ms) in enumerate(crossings)
    ]


def truth_for_world(world: World) -> list[TruthEvent]:
    return _truth_for_actor(world.world_id, world.actor)


def truth_for_crowded_world(world: CrowdedWorld) -> list[TruthEvent]:
    return [
        truth
        for actor in world.actors
        for truth in _truth_for_actor(world.world_id, actor)
    ]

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
    "crowded_detection_frame_count",
    "generate_archive_failure_family_worlds",
    "generate_crowded_detection_stream",
    "generate_crowded_worlds",
    "generate_dense_crowd_worlds",
    "generate_continuous_stream_worlds",
    "generate_handoff_robustness_worlds",
    "generate_local_multiplicity_worlds",
    "generate_inside_edge_entry_worlds",
    "generate_mirrored_crowded_worlds",
    "generate_multi_crossing_worlds",
    "generate_near_jamb_worlds",
    "generate_reverse_edge_linger_worlds",
    "generate_slow_passage_worlds",
    "generate_worlds",
    "ideal_detection",
    "installed_research_cameras",
    "modest_observation_stress",
    "sensitivity_research_cameras",
    "stressed_detection",
    "synthetic_observation_stress",
    "truth_for_crowded_world",
    "truth_for_world",
]
