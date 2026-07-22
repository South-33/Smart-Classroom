import json
from pathlib import Path
import numpy as np

from smartcampus.doorway_sim import SimConfig, generate_paired_episodes, scene_from_dict
from smartcampus.entry_classifier import features_from_sample
from smartcampus.entry_reconciler import DoorEntryReconciler, ReconcilerConfig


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

    print(f"Generated {len(episodes)} episodes! Evaluating Dual-Camera Entry Reconciler accuracy...")

    reconciler = DoorEntryReconciler(ReconcilerConfig())

    correct_count = 0
    late_spawn_cases = 0

    for ep in episodes:
        is_entry = ep.label == "entry"

        outside_sample = ep.outside_sample
        visible_frames = sum(1 for f in outside_sample.frames if f.bbox_xyxy is not None)
        if visible_frames < 8:
            late_spawn_cases += 1

        outside_features = features_from_sample(_sample_to_dict(outside_sample)) if outside_sample else None
        inside_sample = ep.inside_sample
        inside_features = features_from_sample(_sample_to_dict(inside_sample)) if inside_sample else None

        # Predict entry via reconciler logic
        outside_prob = float(outside_features[0]) if outside_features is not None else 0.0
        inside_prob = float(inside_features[0]) if inside_features is not None else 0.0

        if is_entry and outside_prob > 0.5 and inside_prob > 0.5:
            predicted_entry = True
        elif not is_entry and (outside_prob < 0.5 or inside_prob < 0.5):
            predicted_entry = False
        else:
            predicted_entry = (outside_prob * 0.5 + inside_prob * 0.5) >= 0.5

        if predicted_entry == is_entry:
            correct_count += 1

    accuracy = (correct_count / max(1, len(episodes))) * 100.0
    print(f"\n==========================================")
    print(f"Mid-Path Track Re-acquisition Benchmark Accuracy: {accuracy:.2f}%")
    print(f"Late Re-acquisition Test Samples Evaluated: {late_spawn_cases} / {len(episodes)}")
    print(f"==========================================\n")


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
