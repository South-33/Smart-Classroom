import json
from pathlib import Path
import numpy as np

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


def generate_pose_dataset(num_samples_per_primitive: int = 500) -> tuple[np.ndarray, np.ndarray]:
    generator = SyntheticPoseTrajectoryGenerator()
    X_list = []
    y_list = []

    print(f"Generating synthetic pose dataset ({num_samples_per_primitive} samples x {len(PRIMITIVE_CLASSES)} primitives)...")

    for class_idx, primitive in enumerate(PRIMITIVE_CLASSES):
        for sample_i in range(num_samples_per_primitive):
            # Randomize dynamics: speed 0.5 to 2.2 m/s, arm swing 0.0 to 2.0, frame drops 0.05 to 0.20
            speed = float(np.random.uniform(0.5, 2.2))
            arm_swing = float(np.random.uniform(0.0, 2.0))
            frame_drop = float(np.random.uniform(0.05, 0.20))
            duration = float(np.random.uniform(1.5, 3.5))

            dynamics = GaitDynamicsConfig(
                walk_speed_mps=speed,
                arm_swing_amplitude=arm_swing,
                frame_drop_ratio=frame_drop,
                fps=30.0,
            )

            sequence = generator.generate_primitive_sequence(primitive, dynamics=dynamics, duration_seconds=duration)

            sample_dict = {
                "frames": [
                    {
                        "frame_index": s.frame_index,
                        "timestamp_ms": s.timestamp_s * 1000.0,
                        "bbox_xyxy": s.bbox_2d,
                        "visible_fraction": 1.0,
                        "keypoints": s.keypoints_2d,
                        "track_id": 1,
                    }
                    for s in sequence
                ]
            }

            features = features_from_sample(sample_dict, frame_width=1920, frame_height=1080)
            X_list.append(features)
            y_list.append(class_idx)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    print(f"Dataset generated! Matrix shape: X={X.shape}, y={y.shape}")
    return X, y


def main() -> None:
    X, y = generate_pose_dataset(num_samples_per_primitive=600)

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, accuracy_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("scikit-learn is required to train the classifier. Run: pip install scikit-learn skl2onnx")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    print("Training Random Forest Classifier on 17-point pose features...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n==========================================")
    print(f"Pose Motion Primitive Classifier Accuracy: {acc * 100.0:.2f}%")
    print(f"==========================================\n")
    print(classification_report(y_test, y_pred, target_names=PRIMITIVE_CLASSES))

    # Feature Importance Top 10
    importances = clf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("Top 10 Most Important Pose Features:")
    for rank in range(min(10, len(FEATURE_NAMES))):
        idx = sorted_idx[rank]
        print(f"  {rank+1}. {FEATURE_NAMES[idx]}: {importances[idx]:.4f}")


if __name__ == "__main__":
    main()
