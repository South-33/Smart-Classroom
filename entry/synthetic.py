"""Historical synthetic-data generator for the retired learned passage model.

Production passage is model-free. Keep this as research/reproducibility code;
new production passage work should use the current handoff detector and replay
harness rather than revive this path implicitly.

This is deliberately a geometry/pose generator, not a production dependency.
It creates the high-volume part of the data factory cheaply. It does not
render RGB or reproduce YOLO/ByteTrack errors; a selected subset must be
rendered and passed through the real pose/tracker stack before it can be used
as realism evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from math import cos, pi, radians, sin, tan
from pathlib import Path
import random
from typing import Literal

import numpy as np

from smartcampus.edge.passage import doorway_position_from_image


Scenario = Literal[
    "entry",
    "exit",
    "pass_by",
    "retreat",
    "wait",
    "queue_entry",
    "edge_pass_by",
    "near_camera",
]
Role = Literal["inside", "outside"]
SCENARIOS: tuple[Scenario, ...] = (
    "entry",
    "exit",
    "pass_by",
    "retreat",
    "wait",
    "queue_entry",
    "edge_pass_by",
    "near_camera",
)


@dataclass(frozen=True, slots=True)
class DoorwayScene:
    doorway_x_min: float = 1.63
    doorway_x_max: float = 3.07
    doorway_y: float = 0.0
    classroom_depth: float = 8.0
    hallway_depth: float = 1.8

    @property
    def doorway_center_x(self) -> float:
        return (self.doorway_x_min + self.doorway_x_max) * 0.5


@dataclass(frozen=True, slots=True)
class CameraRig:
    slot_id: str
    role: Role
    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    resolution: tuple[int, int] = (1920, 1080)
    horizontal_fov_deg: float = 82.0
    fps: float = 30.0
    delivery_delay_ms: float = 0.0
    frame_drop_probability: float = 0.02


@dataclass(frozen=True, slots=True)
class ActorRoute:
    actor_id: str
    scenario: Scenario
    started_at_s: float
    duration_s: float
    lateral_x: float
    speed_mps: float
    facing_offset_deg: float


@dataclass(frozen=True, slots=True)
class SimulationPolicy:
    duration_s: float = 7.0
    max_actors: int = 4
    camera_jitter_ms: float = 7.0
    keypoint_drop_probability: float = 0.08
    whole_pose_drop_probability: float = 0.05
    occlusion_probability: float = 0.10
    track_failure_probability: float = 0.004
    track_failure_min_seconds: float = 0.12
    track_failure_max_seconds: float = 0.80
    false_track_probability: float = 0.008


@dataclass(slots=True)
class SyntheticEpisodeFactory:
    seed: int = 0
    scene: DoorwayScene = field(default_factory=DoorwayScene)
    policy: SimulationPolicy = field(default_factory=SimulationPolicy)
    _random: random.Random = field(init=False, repr=False)
    _numpy: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)
        self._numpy = np.random.default_rng(self.seed)

    def cameras(self) -> tuple[CameraRig, CameraRig]:
        doorway_x = self.scene.doorway_center_x
        return (
            CameraRig(
                slot_id="A",
                role="inside",
                position=(3.16, 0.22, 1.68),
                look_at=(doorway_x, 2.0, 1.15),
                horizontal_fov_deg=80.0,
                delivery_delay_ms=16.0,
            ),
            CameraRig(
                slot_id="B",
                role="outside",
                position=(3.16, -0.14, 1.62),
                look_at=(doorway_x, -1.35, 1.15),
                horizontal_fov_deg=88.0,
                delivery_delay_ms=5.0,
            ),
        )

    def episode(self, episode_index: int, *, scenario: Scenario | None = None) -> dict[str, object]:
        selected = scenario or self._random.choice(
            SCENARIOS
        )
        actors = self._routes(selected)
        cameras = self.cameras()
        return {
            "schema_version": 1,
            "episode_id": f"synthetic-{self.seed}-{episode_index:06d}",
            "seed": self.seed,
            "scene": asdict(self.scene),
            "policy": asdict(self.policy),
            "cameras": [asdict(camera) for camera in cameras],
            "actors": [asdict(route) for route in actors],
            "expected_events": self._expected_events(actors),
            "streams": {
                camera.slot_id: self._capture_stream(camera, actors)
                for camera in cameras
            },
        }

    def _routes(self, primary: Scenario) -> list[ActorRoute]:
        if primary == "queue_entry":
            # The lead hides the following person until shortly before the
            # threshold.  Both are valid entries, but their detections are
            # deliberately fragmented by image-plane occlusion.
            actors = [
                self._route("actor-1", "queue_entry", 0.0),
                self._route("actor-0", "queue_entry", 0.42),
            ]
        else:
            actors = [self._route("actor-0", primary, 0.0)]
        extra_count = self._random.randint(0, max(0, self.policy.max_actors - 1))
        background = (
            "pass_by",
            "retreat",
            "wait",
            "entry",
            "exit",
            "queue_entry",
            "edge_pass_by",
            "near_camera",
        )
        for index in range(extra_count):
            actors.append(
                self._route(
                    f"actor-{index + 1}",
                    self._random.choice(background),
                    self._random.uniform(0.0, 2.5),
                )
            )
        return actors

    def _route(self, actor_id: str, scenario: Scenario, started_at_s: float) -> ActorRoute:
        lateral = self._random.uniform(
            self.scene.doorway_x_min + 0.08,
            self.scene.doorway_x_max - 0.08,
        )
        if scenario == "queue_entry":
            lateral = self.scene.doorway_center_x + self._random.uniform(-0.08, 0.08)
        return ActorRoute(
            actor_id=actor_id,
            scenario=scenario,
            started_at_s=started_at_s,
            duration_s=self._random.uniform(3.0, 5.0),
            lateral_x=lateral,
            speed_mps=self._random.uniform(0.55, 2.2),
            facing_offset_deg=self._random.uniform(-65.0, 65.0),
        )

    @staticmethod
    def _expected_events(routes: list[ActorRoute]) -> list[dict[str, object]]:
        return [
            {
                "actor_id": route.actor_id,
                "direction": "entry" if route.scenario == "queue_entry" else route.scenario,
            }
            for route in routes
            if route.scenario in {"entry", "queue_entry", "exit"}
        ]

    def _capture_stream(
        self,
        camera: CameraRig,
        actors: list[ActorRoute],
    ) -> list[dict[str, object]]:
        output: list[dict[str, object]] = []
        frame_index = 0
        captured_at_s = 0.0
        nominal_period = 1.0 / camera.fps
        tracker_state: dict[str, tuple[int, float]] = {
            route.actor_id: (_track_id(camera.slot_id, route.actor_id), 0.0)
            for route in actors
        }
        while captured_at_s <= self.policy.duration_s:
            jitter_s = self._random.uniform(
                -self.policy.camera_jitter_ms,
                self.policy.camera_jitter_ms,
            ) / 1000.0
            captured_at_s += max(0.005, nominal_period + jitter_s)
            if captured_at_s > self.policy.duration_s:
                break
            frame_index += 1
            if self._random.random() < camera.frame_drop_probability:
                continue
            observations = [
                observation
                for route in actors
                if (
                    observation := self._observation(camera, route, captured_at_s, frame_index)
                )
                is not None
            ]
            observations = self._apply_occlusion(observations)
            observations = self._apply_tracker_failures(
                camera,
                observations,
                tracker_state,
                captured_at_s,
            )
            if self._random.random() < self.policy.false_track_probability:
                observations.append(self._false_track(camera, frame_index))
            for observation in observations:
                observation.pop("_camera_depth", None)
            output.append(
                {
                    "frame_index": frame_index,
                    "captured_at_ms": round(captured_at_s * 1000.0, 3),
                    "published_at_ms": round(
                        (captured_at_s + camera.delivery_delay_ms / 1000.0) * 1000.0,
                        3,
                    ),
                    "tracks": observations,
                }
            )
        return output

    def _observation(
        self,
        camera: CameraRig,
        route: ActorRoute,
        at_s: float,
        frame_index: int,
    ) -> dict[str, object] | None:
        world = self._route_world_position(route, at_s)
        if world is None:
            return None
        position, facing, phase = world
        keypoints = self._project_pose(camera, position, facing, phase)
        visible = [point for point in keypoints if point[2] > 0.0]
        if len(visible) < 5 or self._random.random() < self.policy.whole_pose_drop_probability:
            keypoints = []
            visible = []
        if not visible:
            return None
        xs = [point[0] for point in visible]
        ys = [point[1] for point in visible]
        width, height = camera.resolution
        x1, x2 = max(0.0, min(xs)), min(float(width), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(height), max(ys))
        if x2 - x1 < 12.0 or y2 - y1 < 24.0:
            return None
        state = self._state_for(route, camera.role, at_s)
        doorway_position = doorway_position_from_image(
            (x1, y1, x2, y2),
            camera.resolution,
            self._doorway_line(camera),
        )
        return {
            "actor_id": route.actor_id,
            "track_id": _track_id(camera.slot_id, route.actor_id),
            "camera_role": camera.role,
            "frame_index": frame_index,
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "pose_keypoints": keypoints,
            "pose_direction": _pose_direction(facing, position, camera),
            "doorway_position": (
                None if doorway_position is None else round(doorway_position, 4)
            ),
            "motion_state": state,
            "motion_confidence": round(
                0.45 if not keypoints else self._random.uniform(0.72, 0.98),
                4,
            ),
            "_camera_depth": round(_camera_depth(camera, position), 4),
        }

    def _apply_occlusion(self, observations: list[dict[str, object]]) -> list[dict[str, object]]:
        retained: list[dict[str, object]] = []
        for candidate in sorted(observations, key=lambda value: float(value["_camera_depth"])):
            hidden = False
            for nearer in retained:
                if _bbox_iou(candidate["bbox"], nearer["bbox"]) > 0.45:
                    hidden = self._random.random() < 0.78
                    if hidden:
                        break
            if not hidden:
                retained.append(candidate)
        return retained

    def _apply_tracker_failures(
        self,
        camera: CameraRig,
        observations: list[dict[str, object]],
        tracker_state: dict[str, tuple[int, float]],
        captured_at_s: float,
    ) -> list[dict[str, object]]:
        retained: list[dict[str, object]] = []
        for observation in observations:
            actor_id = str(observation["actor_id"])
            track_id, dropped_until_s = tracker_state[actor_id]
            if captured_at_s < dropped_until_s:
                continue
            if self._random.random() < self.policy.track_failure_probability:
                tracker_state[actor_id] = (
                    track_id + 100_000,
                    captured_at_s + self._random.uniform(
                        self.policy.track_failure_min_seconds,
                        self.policy.track_failure_max_seconds,
                    ),
                )
                continue
            observation["track_id"] = track_id
            retained.append(observation)
        return retained

    def _false_track(self, camera: CameraRig, frame_index: int) -> dict[str, object]:
        width, height = camera.resolution
        box_width = self._random.uniform(24.0, 110.0)
        box_height = box_width * self._random.uniform(1.7, 3.0)
        x1 = self._random.uniform(0.0, max(1.0, width - box_width))
        y1 = self._random.uniform(0.0, max(1.0, height - box_height))
        return {
            "actor_id": "false-positive",
            "track_id": 900_000 + frame_index,
            "camera_role": camera.role,
            "frame_index": frame_index,
            "bbox": [round(x1, 2), round(y1, 2), round(x1 + box_width, 2), round(y1 + box_height, 2)],
            "pose_keypoints": [],
            "pose_direction": "UNCERTAIN",
            "doorway_position": None,
            "motion_state": "uncertain",
            "motion_confidence": 0.20,
            "_camera_depth": 99.0,
        }

    def _route_world_position(
        self,
        route: ActorRoute,
        at_s: float,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        local = (at_s - route.started_at_s) / route.duration_s
        if not 0.0 <= local <= 1.0:
            return None
        doorway_x = route.lateral_x
        hallway_y = -min(self.scene.hallway_depth, route.speed_mps * route.duration_s * 0.5)
        classroom_y = min(self.scene.classroom_depth, route.speed_mps * route.duration_s * 0.5)
        if route.scenario in {"entry", "queue_entry"}:
            y = hallway_y + (classroom_y - hallway_y) * _smoothstep(local)
        elif route.scenario == "exit":
            y = classroom_y + (hallway_y - classroom_y) * _smoothstep(local)
        elif route.scenario == "pass_by":
            y = -0.9 if route.actor_id.endswith(("0", "2", "4", "6", "8")) else 1.5
            doorway_x = self.scene.doorway_x_min - 1.4 + 4.2 * local
        elif route.scenario == "edge_pass_by":
            y = -0.72
            doorway_x = self.scene.doorway_x_min - 1.05 + 0.75 * local
        elif route.scenario == "near_camera":
            y = -0.30 - 1.05 * local
            doorway_x = 2.85 + 0.65 * local
        elif route.scenario == "retreat":
            progress = _triangle(local)
            y = hallway_y + (0.16 - hallway_y) * progress
        else:  # wait
            progress = min(1.0, local / 0.30)
            # Stop in the outside camera's visible approach zone rather than
            # crossing the threshold.  This gives the classifier a genuine
            # wait/turn-away negative instead of an invisible actor.
            y = hallway_y + (-0.85 - hallway_y) * progress
        point = np.array((doorway_x, y, 0.0), dtype=np.float64)
        previous_local = max(0.0, local - 0.01)
        next_local = min(1.0, local + 0.01)
        previous = self._route_position_only(route, previous_local, hallway_y, classroom_y)
        following = self._route_position_only(route, next_local, hallway_y, classroom_y)
        facing = following - previous
        facing[2] = 0.0
        if np.linalg.norm(facing) < 1e-4:
            facing = np.array((0.0, 1.0, 0.0), dtype=np.float64)
        facing /= np.linalg.norm(facing)
        offset = radians(route.facing_offset_deg)
        facing = _rotate_z(facing, offset)
        return point, facing, local * route.duration_s

    def _route_position_only(
        self,
        route: ActorRoute,
        local: float,
        hallway_y: float,
        classroom_y: float,
    ) -> np.ndarray:
        if route.scenario in {"entry", "queue_entry"}:
            y = hallway_y + (classroom_y - hallway_y) * _smoothstep(local)
            x = route.lateral_x
        elif route.scenario == "exit":
            y = classroom_y + (hallway_y - classroom_y) * _smoothstep(local)
            x = route.lateral_x
        elif route.scenario == "pass_by":
            y = -0.9 if route.actor_id.endswith(("0", "2", "4", "6", "8")) else 1.5
            x = self.scene.doorway_x_min - 1.4 + 4.2 * local
        elif route.scenario == "edge_pass_by":
            y = -0.72
            x = self.scene.doorway_x_min - 1.05 + 0.75 * local
        elif route.scenario == "near_camera":
            y = -0.30 - 1.05 * local
            x = 2.85 + 0.65 * local
        elif route.scenario == "retreat":
            y = hallway_y + (0.16 - hallway_y) * _triangle(local)
            x = route.lateral_x
        else:
            y = hallway_y + (-0.85 - hallway_y) * min(1.0, local / 0.30)
            x = route.lateral_x
        return np.array((x, y, 0.0), dtype=np.float64)

    def _state_for(self, route: ActorRoute, role: Role, at_s: float) -> str:
        local = (at_s - route.started_at_s) / route.duration_s
        if route.scenario in {"entry", "queue_entry"}:
            if role == "outside" and 0.30 <= local <= 0.62:
                return "approach_handoff"
            if role == "inside" and 0.44 <= local <= 0.78:
                return "emerge_handoff"
        elif route.scenario == "exit":
            if role == "inside" and 0.30 <= local <= 0.62:
                return "approach_handoff"
            if role == "outside" and 0.44 <= local <= 0.78:
                return "emerge_handoff"
        elif route.scenario in {"pass_by", "edge_pass_by", "near_camera"}:
            return "pass_by"
        elif route.scenario == "retreat":
            return "approach_handoff" if local < 0.5 else "retreat"
        elif route.scenario == "wait":
            return "wait" if local > 0.3 else "approach_handoff"
        return "other"

    def _project_pose(
        self,
        camera: CameraRig,
        root: np.ndarray,
        facing: np.ndarray,
        phase: float,
    ) -> list[list[float]]:
        lateral = np.array((-facing[1], facing[0], 0.0), dtype=np.float64)
        arm_swing = sin(phase * 2.0 * pi) * 0.18
        leg_swing = sin(phase * 2.0 * pi + pi) * 0.22
        local = (
            (0.00, 0.06, 1.65),  # nose
            (-0.04, 0.08, 1.70), (0.04, 0.08, 1.70),
            (-0.08, 0.06, 1.69), (0.08, 0.06, 1.69),
            (-0.20, 0.0, 1.45), (0.20, 0.0, 1.45),
            (-0.34, arm_swing, 1.15), (0.34, -arm_swing, 1.15),
            (-0.38, arm_swing * 1.6, 0.95), (0.38, -arm_swing * 1.6, 0.95),
            (-0.14, 0.0, 0.95), (0.14, 0.0, 0.95),
            (-0.14, leg_swing, 0.48), (0.14, -leg_swing, 0.48),
            (-0.14, leg_swing * 1.4, 0.04), (0.14, -leg_swing * 1.4, 0.04),
        )
        result: list[list[float]] = []
        for local_x, local_y, local_z in local:
            world = root + lateral * local_x + facing * local_y + np.array((0.0, 0.0, local_z))
            point = _project(camera, world)
            if point is None or self._random.random() < self.policy.keypoint_drop_probability:
                result.append((0.0, 0.0, 0.0))
                continue
            confidence = 0.9
            if self._random.random() < self.policy.occlusion_probability:
                confidence *= self._random.uniform(0.10, 0.45)
            result.append((round(point[0], 2), round(point[1], 2), round(confidence, 3)))
        return [list(point) for point in result]

    def _doorway_line(self, camera: CameraRig) -> tuple[float, float, float, float] | None:
        # The calibration line lives in the camera's visible depth plane, not
        # on a bird's-eye floor map.  Production gets the equivalent four
        # normalized image coordinates from an operator-marked camera view.
        depth_plane_y = camera.look_at[1]
        left = _project(
            camera,
            np.array((self.scene.doorway_x_min, depth_plane_y, 1.15)),
        )
        right = _project(
            camera,
            np.array((self.scene.doorway_x_max, depth_plane_y, 1.15)),
        )
        if left is None or right is None:
            return None
        width, height = camera.resolution
        return (left[0] / width, left[1] / height, right[0] / width, right[1] / height)


def _project(camera: CameraRig, point: np.ndarray) -> tuple[float, float] | None:
    position = np.asarray(camera.position, dtype=np.float64)
    forward = np.asarray(camera.look_at, dtype=np.float64) - position
    forward /= max(1e-9, np.linalg.norm(forward))
    right = np.cross(forward, np.array((0.0, 0.0, 1.0)))
    right /= max(1e-9, np.linalg.norm(right))
    up = np.cross(right, forward)
    relative = point - position
    depth = float(np.dot(relative, forward))
    if depth <= 0.05:
        return None
    horizontal = float(np.dot(relative, right))
    vertical = float(np.dot(relative, up))
    width, height = camera.resolution
    focal = (width * 0.5) / tan(radians(camera.horizontal_fov_deg) * 0.5)
    x = width * 0.5 + focal * horizontal / depth
    y = height * 0.5 - focal * vertical / depth
    if not (0.0 <= x < width and 0.0 <= y < height):
        return None
    return x, y


def _pose_direction(facing: np.ndarray, root: np.ndarray, camera: CameraRig) -> str:
    camera_vector = np.asarray(camera.position, dtype=np.float64) - root
    camera_vector[2] = 0.0
    if np.linalg.norm(camera_vector) < 1e-6:
        return "UNCERTAIN"
    camera_vector /= np.linalg.norm(camera_vector)
    alignment = float(np.dot(facing[:2], camera_vector[:2]))
    if alignment > 0.55:
        return "FRONT"
    if alignment < -0.55:
        return "AWAY"
    return "SIDE"


def _camera_depth(camera: CameraRig, point: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(camera.position, dtype=np.float64) - point))


def _bbox_iou(first: object, second: object) -> float:
    x1, y1, x2, y2 = (float(value) for value in first)  # type: ignore[union-attr]
    other_x1, other_y1, other_x2, other_y2 = (
        float(value) for value in second  # type: ignore[union-attr]
    )
    width = max(0.0, min(x2, other_x2) - max(x1, other_x1))
    height = max(0.0, min(y2, other_y2) - max(y1, other_y1))
    intersection = width * height
    first_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    second_area = max(0.0, other_x2 - other_x1) * max(0.0, other_y2 - other_y1)
    return intersection / max(1e-6, first_area + second_area - intersection)


def _track_id(slot_id: str, actor_id: str) -> int:
    return (1 if slot_id == "A" else 10_000) + int(actor_id.rsplit("-", 1)[-1])


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def _triangle(value: float) -> float:
    return 2.0 * value if value <= 0.5 else 2.0 * (1.0 - value)


def _rotate_z(vector: np.ndarray, angle: float) -> np.ndarray:
    return np.array(
        (
            vector[0] * cos(angle) - vector[1] * sin(angle),
            vector[0] * sin(angle) + vector[1] * cos(angle),
            vector[2],
        ),
        dtype=np.float64,
    )


def write_episodes(
    output: Path,
    *,
    episodes: int,
    seed: int,
    scenario: Scenario | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    factory = SyntheticEpisodeFactory(seed=seed)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(episodes):
            selected = scenario or SCENARIOS[index % len(SCENARIOS)]
            handle.write(json.dumps(factory.episode(index, scenario=selected), separators=(",", ":")))
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paired synthetic doorway episodes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default=None,
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    write_episodes(
        args.output,
        episodes=args.episodes,
        seed=args.seed,
        scenario=args.scenario,
    )


if __name__ == "__main__":
    main()
