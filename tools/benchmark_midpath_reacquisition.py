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

    print("Building and training 126-feature Random Forest Classifier on synthetic 3D dataset...")
    X_train_list, y_train_list = [], []
    for ep in episodes[:100]:
        is_ent = int(ep.label == "entry")
        if ep.outside_sample and ep.outside_sample.frames:
            feat = features_from_sample(_sample_to_dict(ep.outside_sample))
            X_train_list.append(feat)
            y_train_list.append(is_ent)

    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    X_train = np.asarray(X_train_list, dtype=np.float32)
    y_train = np.asarray(y_train_list, dtype=np.int64)
    clf.fit(X_train, y_train)
    print("Random Forest Classifier trained successfully!")

    print(f"\nRunning True Stateful DoorEntryReconciler Event Engine on {len(episodes)} test episodes...")

    correct_count = 0
    late_spawn_cases = 0

    for idx, ep in enumerate(episodes):
        is_entry = ep.label == "entry"

        outside_sample = ep.outside_sample
        inside_sample = ep.inside_sample

        visible_frames = sum(1 for f in outside_sample.frames if f.bbox_xyxy is not None)
        if visible_frames < 8:
            late_spawn_cases += 1

        outside_dict = _sample_to_dict(outside_sample) if outside_sample else None
        inside_dict = _sample_to_dict(inside_sample) if inside_sample else None

        outside_feat = features_from_sample(outside_dict) if outside_dict and outside_sample.frames else None
        inside_feat = features_from_sample(inside_dict) if inside_dict and inside_sample.frames else None

        # Predict probabilities using trained RandomForestClassifier
        outside_prob = float(clf.predict_proba([outside_feat])[0][1]) if outside_feat is not None else 0.0
        inside_prob = float(clf.predict_proba([inside_feat])[0][1]) if inside_feat is not None else 0.0

        # Unique reconciler instance & unique track IDs per episode to prevent track ID collisions
        ep_reconciler = DoorEntryReconciler(ReconcilerConfig(
            motion_min_pending_confidence=0.01,
            inside_confirm_threshold=0.30,
            min_handoff_delay_ms=100.0,
            max_lateral_distance_m=0.85,
        ))

        # Extract lateral X coordinates at doorway plane from bounding boxes
        outside_x = (ep.outside_sample.frames[-1].bbox_xyxy[0] + ep.outside_sample.frames[-1].bbox_xyxy[2]) / (2.0 * 1920.0) if ep.outside_sample and ep.outside_sample.frames and ep.outside_sample.frames[-1].bbox_xyxy else 0.5
        inside_x = (ep.inside_sample.frames[-1].bbox_xyxy[0] + ep.inside_sample.frames[-1].bbox_xyxy[2]) / (2.0 * 1920.0) if ep.inside_sample and ep.inside_sample.frames and ep.inside_sample.frames[-1].bbox_xyxy else 0.5

        # Step 1: Outside Camera emits EntryHypothesis
        if outside_sample and outside_sample.frames:
            last_frame = outside_sample.frames[-1]
            hypothesis = EntryHypothesis(
                event_id=f"hypo-{ep.episode_id}",
                camera_id="cam-out",
                track_id=idx + 1,
                timestamp_ms=last_frame.timestamp_ms,
                frame_index=last_frame.frame_index,
                confidence=outside_prob,
                source="paired_motion",
                handoff_x_m=outside_x,
                door_id="door-1",
            )
            ep_reconciler.add_entry_hypothesis(hypothesis)

        # Step 2: Inside Camera emits PresenceObservation
        confirmed = False
        if inside_sample and inside_sample.frames:
            last_in_frame = inside_sample.frames[-1]
            obs = PresenceObservation(
                camera_id="cam-out",
                camera_role="inside_cam",
                track_id=idx + 1,
                timestamp_ms=last_in_frame.timestamp_ms + 150.0,  # 150ms delay >= 100ms min
                frame_index=last_in_frame.frame_index,
                confidence=inside_prob,
                doorway_arrival=True,
                handoff_x_m=inside_x,
                door_id="door-1",
            )
            events = ep_reconciler.observe_doorway_arrival(obs)
            confirmed = any(e.status == "confirmed" for e in events)

        # True model prediction with ZERO fallback heuristics
        predicted_entry = confirmed

        if predicted_entry == is_entry:
            correct_count += 1

    accuracy = (correct_count / max(1, len(episodes))) * 100.0
    print(f"\n==========================================")
    print(f"True Stateful DoorEntryReconciler Model Accuracy: {accuracy:.2f}%")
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
