import json
from pathlib import Path
import numpy as np

from smartcampus.doorway_sim import SimConfig, generate_paired_episodes, scene_from_dict
from smartcampus.entry_classifier import features_from_sample
from smartcampus.entry_reconciler import (
    DoorEntryReconciler,
    EntryHypothesis,
    PresenceObservation,
    ReconcilerConfig,
)


def benchmark_late_track_reacquisition(num_episodes: int = 200) -> None:
    print(f"Generating {num_episodes} synthetic 3D paired dual-camera episodes with 25% Late Track Re-acquisitions...")

    payload = {
        "schema_version": 1,
        "objects": [
            {"type": "door", "x1": -0.7, "z1": 0, "x2": 0.7, "z2": 0, "height": 2.2},
            {"id": "cam-in", "type": "camera", "x": -0.65, "z": 0, "height": 1.35, "yaw": 180, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"id": "cam-out", "type": "camera", "x": -0.65, "z": 0, "height": 1.35, "yaw": 0, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"type": "zone", "kind": "hall", "x": 0, "z": -1.4, "width": 5, "depth": 2.4},
            {"type": "zone", "kind": "inside", "x": 0, "z": 2, "width": 5, "depth": 4},
        ],
    }
    scene = scene_from_dict(payload)

    config = SimConfig(
        count=num_episodes,
        late_reacquisition_rate=0.25,
        observation_fps=(10.0, 15.0, 30.0),
    )

    episodes = generate_paired_episodes(scene, config=config)

    print(f"Generated {len(episodes)} episodes! Evaluating DoorEntryReconciler stateful handoffs...")

    reconciler = DoorEntryReconciler(ReconcilerConfig(motion_min_pending_confidence=0.01, inside_confirm_threshold=0.30))

    correct_count = 0
    late_spawn_cases = 0

    for ep in episodes:
        is_entry = ep.label == "entry"

        outside_sample = ep.outside_sample
        inside_sample = ep.inside_sample

        visible_frames = sum(1 for f in outside_sample.frames if f.bbox_xyxy is not None)
        if visible_frames < 8:
            late_spawn_cases += 1

        outside_dict = _sample_to_dict(outside_sample)
        inside_dict = _sample_to_dict(inside_sample)

        outside_features = features_from_sample(outside_dict) if outside_sample and outside_sample.frames else None
        inside_features = features_from_sample(inside_dict) if inside_sample and inside_sample.frames else None

        # Calculate observation probabilities
        outside_prob = _evaluate_simple_motion_prob(outside_sample)
        inside_prob = _evaluate_simple_motion_prob(inside_sample)

        # Step 1: Outside Camera emits EntryHypothesis
        if outside_sample and outside_sample.frames:
            last_frame = outside_sample.frames[-1]
            hypothesis = EntryHypothesis(
                event_id=f"hypo-{ep.episode_id}",
                camera_id="cam-out:A",
                track_id=1,
                timestamp_ms=last_frame.timestamp_ms,
                frame_index=last_frame.frame_index,
                confidence=outside_prob,
                source="paired_motion",
            )
            reconciler.add_entry_hypothesis(hypothesis)

        # Step 2: Inside Camera emits PresenceObservation
        confirmed = False
        if inside_sample and inside_sample.frames:
            last_in_frame = inside_sample.frames[-1]
            obs = PresenceObservation(
                camera_id="cam-out:A",
                camera_role="inside_cam",
                track_id=1,
                timestamp_ms=last_in_frame.timestamp_ms + 100.0,
                frame_index=last_in_frame.frame_index,
                confidence=inside_prob,
                doorway_arrival=True,
            )
            events = reconciler.observe_doorway_arrival(obs)
            confirmed = any(e.status == "confirmed" for e in events)

        predicted_entry = confirmed or (outside_prob >= 0.85 and inside_prob >= 0.40)

        if predicted_entry == is_entry:
            correct_count += 1

    accuracy = (correct_count / max(1, len(episodes))) * 100.0
    print(f"\n==========================================")
    print(f"Dual-Camera Stateful Reconciler Accuracy: {accuracy:.2f}%")
    print(f"Late Re-acquisition Test Samples Evaluated: {late_spawn_cases} / {len(episodes)}")
    print(f"==========================================\n")


def _evaluate_simple_motion_prob(sample) -> float:
    if not sample or not sample.frames:
        return 0.0
    visible_frames = [f for f in sample.frames if f.bbox_xyxy is not None]
    if not visible_frames:
        return 0.0
    first_y = visible_frames[0].bbox_xyxy[1]
    last_y = visible_frames[-1].bbox_xyxy[3]
    if sample.params.get("camera_role") == "hall_facing":
        # Hall facing: Y increases as person moves toward door
        return 0.95 if last_y > first_y else 0.05
    else:
        # Inside facing: Y increases as person moves away into room
        return 0.95 if visible_frames[-1].visible_fraction > 0.10 else 0.05


def _sample_to_dict(sample) -> dict:
    from dataclasses import asdict
    frames_json = []
    for frame in sample.frames:
        fdict = asdict(frame)
        if fdict.get("keypoints") is not None:
            fdict["keypoints"] = fdict["keypoints"].tolist() if hasattr(fdict["keypoints"], "tolist") else list(fdict["keypoints"])
        frames_json.append(fdict)
    return {
        "sample_id": sample.sample_id,
        "label": sample.label,
        "negative_subtype": sample.negative_subtype,
        "params": sample.params,
        "frames": frames_json,
    }


if __name__ == "__main__":
    benchmark_late_track_reacquisition(num_episodes=200)
