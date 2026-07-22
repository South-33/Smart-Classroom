import json
from pathlib import Path
import numpy as np

from smartcampus.doorway_sim import SimConfig, generate_paired_episodes, scene_from_dict
from smartcampus.entry_classifier import FEATURE_NAMES, features_from_sample
from smartcampus.synth_pose_generator import GaitDynamicsConfig, SyntheticPoseTrajectoryGenerator

PRIMITIVE_CLASSES = [
    "pass_by_left",
    "pass_by_right",
    "approach_facing_cam",
    "approach_facing_away",
    "recede_facing_cam",
    "recede_facing_away",
    "loiter_stationary",
    "turn_around_pivot",
]


def generate_brutal_mixed_dataset(num_samples: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    print(f"Generating BRUTAL mixed dataset using 3D Doorway Simulation Engine ({num_samples} samples)...")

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
        count=num_samples,
        late_reacquisition_rate=0.25,
        observation_fps=(10.0, 15.0, 30.0, 60.0),
    )

    episodes = generate_paired_episodes(scene, config=config)

    X_list, y_list = [], []

    for ep in episodes:
        is_entry = int(ep.label == "entry")
        outside_dict = _sample_to_dict(ep.outside_sample)
        features = features_from_sample(outside_dict)
        X_list.append(features)
        y_list.append(is_entry)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    print(f"3D Doorway Engine dataset generated! Matrix shape: X={X.shape}, y={y.shape}")
    return X, y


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


def main() -> None:
    X, y = generate_brutal_mixed_dataset(num_samples=1600)

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, accuracy_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("scikit-learn required.")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    print("Training Random Forest Classifier on 3D Doorway Engine features (including late re-acquisitions)...")
    clf = RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n==========================================")
    print(f"3D Doorway Engine Classifier Accuracy: {acc * 100.0:.2f}%")
    print(f"==========================================\n")
    print(classification_report(y_test, y_pred, target_names=["not_entry", "entry"]))


if __name__ == "__main__":
    main()
