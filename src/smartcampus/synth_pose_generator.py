from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class GaitDynamicsConfig:
    walk_speed_mps: float = 1.2         # Walking speed in m/s (0.5 to 2.2)
    arm_swing_amplitude: float = 1.0    # Arm swing scale (0.0=static, 1.0=normal, 2.0=exaggerated)
    cadence_hz: float = 2.0             # Step cadence in Hz
    speed_mode: str = "constant"        # "constant", "accelerating", "decelerating", "loitering"
    fps: float = 30.0                   # Frame rate
    noise_sigma_pixels: float = 1.5     # Pixel noise
    frame_drop_ratio: float = 0.10      # Random frame drop probability


# Standard COCO 17 Keypoint Indices
NOSE = 0
L_EYE = 1
R_EYE = 2
L_EAR = 3
R_EAR = 4
L_SHOULDER = 5
R_SHOULDER = 6
L_ELBOW = 7
R_ELBOW = 8
L_WRIST = 9
R_WRIST = 10
L_HIP = 11
R_HIP = 12
L_KNEE = 13
R_KNEE = 14
L_ANKLE = 15
R_ANKLE = 16


@dataclass(slots=True)
class PoseFrameSample:
    frame_index: int
    timestamp_s: float
    bbox_2d: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    keypoints_2d: np.ndarray             # Shape (17, 3): [x, y, conf]
    torso_yaw_deg: float
    is_facing_camera: bool
    movement_primitive: str


class SyntheticPoseTrajectoryGenerator:
    """Generates realistic 3D human pose trajectories and projects them onto camera planes with self-occlusion physics."""

    def __init__(
        self,
        camera_height_m: float = 2.2,
        camera_pitch_deg: float = 15.0,
        focal_length_px: float = 1150.0,
        frame_width: int = 1920,
        frame_height: int = 1080,
    ) -> None:
        self.cam_height = camera_height_m
        self.cam_pitch_rad = math.radians(camera_pitch_deg)
        self.focal = focal_length_px
        self.width = frame_width
        self.height = frame_height

    def project_3d_to_2d(self, point_3d: np.ndarray) -> tuple[float, float, float]:
        """Project a 3D point (X, Y, Z) in camera coordinate system to 2D pixel coordinates (x, y, z_depth)."""
        X, Y, Z = point_3d
        if Z <= 0.1:
            return -999.0, -999.0, Z

        u = (self.focal * X / Z) + (self.width / 2.0)
        v = (self.focal * Y / Z) + (self.height / 2.0)
        return u, v, Z

    def compute_self_occlusion_confidence(
        self,
        joint_idx: int,
        torso_yaw_deg: float,
        is_in_frame: bool,
    ) -> float:
        """Calculate joint visibility confidence (0.0 to 1.0) based on 3D torso facing angle."""
        if not is_in_frame:
            return 0.0

        yaw_mod = torso_yaw_deg % 360.0

        # Profile view facing left (yaw ~ 90 deg): right-side joints occluded
        if 45.0 <= yaw_mod <= 135.0:
            if joint_idx in (R_EYE, R_EAR, R_SHOULDER, R_ELBOW, R_WRIST):
                return float(np.random.uniform(0.0, 0.15))

        # Profile view facing right (yaw ~ 270 deg): left-side joints occluded
        if 225.0 <= yaw_mod <= 315.0:
            if joint_idx in (L_EYE, L_EAR, L_SHOULDER, L_ELBOW, L_WRIST):
                return float(np.random.uniform(0.0, 0.15))

        # Back turned away (yaw ~ 180 deg): facial joints occluded
        if 135.0 < yaw_mod < 225.0:
            if joint_idx in (NOSE, L_EYE, R_EYE):
                return float(np.random.uniform(0.0, 0.10))

        return float(np.random.uniform(0.85, 0.98))

    def generate_primitive_sequence(
        self,
        primitive_label: str,
        dynamics: GaitDynamicsConfig = GaitDynamicsConfig(),
        duration_seconds: float = 3.0,
    ) -> list[PoseFrameSample]:
        """Generate a complete 17-point pose sequence for a specified motion primitive."""
        num_frames = max(10, int(duration_seconds * dynamics.fps))
        dt = 1.0 / dynamics.fps

        samples: list[PoseFrameSample] = []
        person_height = 1.70  # meters

        # Initialize start 3D position (X=left/right, Y=up/down, Z=depth)
        if "pass_by_left" in primitive_label:
            start_pos = np.array([2.5, 0.2, 4.0])
            velocity = np.array([-dynamics.walk_speed_mps, 0.0, 0.0])
            yaw = 90.0
        elif "pass_by_right" in primitive_label:
            start_pos = np.array([-2.5, 0.2, 4.0])
            velocity = np.array([dynamics.walk_speed_mps, 0.0, 0.0])
            yaw = 270.0
        elif "approach_facing_cam" in primitive_label:
            start_pos = np.array([0.0, 0.2, 6.0])
            velocity = np.array([0.0, 0.0, -dynamics.walk_speed_mps])
            yaw = 0.0
        elif "approach_facing_away" in primitive_label:
            start_pos = np.array([0.0, 0.2, 6.0])
            velocity = np.array([0.0, 0.0, -dynamics.walk_speed_mps])
            yaw = 180.0
        elif "recede_facing_cam" in primitive_label:
            start_pos = np.array([0.0, 0.2, 2.0])
            velocity = np.array([0.0, 0.0, dynamics.walk_speed_mps])
            yaw = 0.0
        elif "recede_facing_away" in primitive_label:
            start_pos = np.array([0.0, 0.2, 2.0])
            velocity = np.array([0.0, 0.0, dynamics.walk_speed_mps])
            yaw = 180.0
        elif "loiter_stationary" in primitive_label:
            start_pos = np.array([0.2, 0.2, 3.5])
            velocity = np.array([0.02, 0.0, 0.01])
            yaw = 45.0
        elif "turn_around_pivot" in primitive_label:
            start_pos = np.array([0.0, 0.2, 5.0])
            velocity = np.array([0.0, 0.0, -dynamics.walk_speed_mps])
            yaw = 0.0
        else:
            start_pos = np.array([0.0, 0.2, 4.0])
            velocity = np.array([0.0, 0.0, 0.0])
            yaw = 0.0

        current_pos = np.copy(start_pos)

        for step in range(num_frames):
            # Random frame drop simulation
            if np.random.rand() < dynamics.frame_drop_ratio and step > 0 and step < num_frames - 1:
                continue

            t_sec = step * dt

            # Handle pivot dynamics for turn_around_pivot
            if "turn_around_pivot" in primitive_label and step > num_frames // 2:
                yaw = 180.0
                velocity = np.array([0.0, 0.0, dynamics.walk_speed_mps])

            # Update position
            current_pos += velocity * dt

            # Generate 17 3D joints in body frame relative to current_pos
            gait_phase = 2.0 * math.pi * dynamics.cadence_hz * t_sec
            arm_offset = math.sin(gait_phase) * 0.25 * dynamics.arm_swing_amplitude
            leg_offset = math.sin(gait_phase) * 0.30

            # 3D Joint offsets relative to root (Hips)
            joints_local = np.array([
                [0.0, -0.70, 0.15],                      # 0: Nose
                [-0.07, -0.73, 0.12],                    # 1: L_Eye
                [0.07, -0.73, 0.12],                     # 2: R_Eye
                [-0.14, -0.72, 0.02],                    # 3: L_Ear
                [0.14, -0.72, 0.02],                     # 4: R_Ear
                [-0.22, -0.50, 0.0],                     # 5: L_Shoulder
                [0.22, -0.50, 0.0],                      # 6: R_Shoulder
                [-0.26, -0.25, -arm_offset],             # 7: L_Elbow
                [0.26, -0.25, arm_offset],              # 8: R_Elbow
                [-0.30, 0.0, -arm_offset * 1.2],         # 9: L_Wrist
                [0.30, 0.0, arm_offset * 1.2],          # 10: R_Wrist
                [-0.12, 0.0, 0.0],                       # 11: L_Hip
                [0.12, 0.0, 0.0],                        # 12: R_Hip
                [-0.14, 0.40, leg_offset],               # 13: L_Knee
                [0.14, 0.40, -leg_offset],              # 14: R_Knee
                [-0.15, 0.85, leg_offset * 1.1],         # 15: L_Ankle
                [0.15, 0.85, -leg_offset * 1.1],        # 16: R_Ankle
            ], dtype=np.float32)

            # Rotate joints by yaw
            yaw_rad = math.radians(yaw)
            cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
            rot_y = np.array([
                [cos_y, 0.0, sin_y],
                [0.0, 1.0, 0.0],
                [-sin_y, 0.0, cos_y]
            ], dtype=np.float32)

            joints_world = (joints_local @ rot_y.T) + current_pos

            # Project 3D joints to 2D pixel coordinates
            keypoints_2d = np.zeros((17, 3), dtype=np.float32)
            valid_x, valid_y = [], []

            for i in range(17):
                px, py, pz = self.project_3d_to_2d(joints_world[i])
                in_frame = (0 <= px < self.width) and (0 <= py < self.height) and (pz > 0.3)

                if in_frame:
                    px += np.random.normal(0.0, dynamics.noise_sigma_pixels)
                    py += np.random.normal(0.0, dynamics.noise_sigma_pixels)
                    valid_x.append(px)
                    valid_y.append(py)

                conf = self.compute_self_occlusion_confidence(i, yaw, in_frame)
                keypoints_2d[i] = [px, py, conf]

            if len(valid_x) > 0:
                x1 = int(max(0, min(valid_x) - 15))
                y1 = int(max(0, min(valid_y) - 20))
                x2 = int(min(self.width - 1, max(valid_x) + 15))
                y2 = int(min(self.height - 1, max(valid_y) + 20))
                bbox_2d = (x1, y1, x2, y2)
            else:
                bbox_2d = (0, 0, 0, 0)

            is_facing = abs(yaw % 360.0) < 45.0 or abs(yaw % 360.0) > 315.0

            samples.append(
                PoseFrameSample(
                    frame_index=step,
                    timestamp_s=t_sec,
                    bbox_2d=bbox_2d,
                    keypoints_2d=keypoints_2d,
                    torso_yaw_deg=yaw,
                    is_facing_camera=is_facing,
                    movement_primitive=primitive_label,
                )
            )

        return samples
