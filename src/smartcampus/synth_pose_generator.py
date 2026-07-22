from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class GaitDynamicsConfig:
    walk_speed_mps: float = 1.2         # Walking speed in m/s (0.5 to 2.2)
    arm_swing_amplitude: float = 1.0    # Arm swing scale (0.0=static, 1.0=normal, 2.0=exaggerated)
    cadence_hz: float = 2.0             # Step cadence in Hz
    fps: float = 30.0                   # Frame rate
    noise_sigma_pixels: float = 2.5     # Pixel noise
    frame_drop_ratio: float = 0.10      # Random frame drop probability
    is_phone_walking: bool = False      # Head looking down at phone
    heading_angle_deg: float = 0.0      # Arbitrary diagonal angle (e.g. 15 to 75 deg)
    limb_swap_prob: float = 0.04        # Probability of keypoint left/right swap
    bbox_noise_ratio: float = 0.15      # Bounding box inflation noise (jacket/bag)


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
    """Brutal realistic 3D human pose trajectory generator with self-occlusion physics, limb swap errors, and motion perturbations."""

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
        """Project 3D point (X, Y, Z) onto 2D camera pixel coordinates (u, v, z_depth)."""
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
        is_phone_walking: bool = False,
    ) -> float:
        """Calculate realistic joint visibility confidence (0.0 to 1.0) with body self-occlusion."""
        if not is_in_frame:
            return 0.0

        yaw_mod = torso_yaw_deg % 360.0

        # Phone walking: head looking down reduces eye/nose visibility
        if is_phone_walking and joint_idx in (NOSE, L_EYE, R_EYE):
            return float(np.random.uniform(0.05, 0.35))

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

        return float(np.random.uniform(0.80, 0.98))

    def generate_primitive_sequence(
        self,
        primitive_label: str,
        dynamics: GaitDynamicsConfig = GaitDynamicsConfig(),
        duration_seconds: float = 3.0,
    ) -> list[PoseFrameSample]:
        """Generate a realistic, noisy 17-point pose sequence for a specified motion primitive."""
        num_frames = max(10, int(duration_seconds * dynamics.fps))
        dt = 1.0 / dynamics.fps

        samples: list[PoseFrameSample] = []
        angle_rad = math.radians(dynamics.heading_angle_deg)

        # Base motion directions with diagonal angle variations
        if "pass_by_left" in primitive_label:
            start_pos = np.array([2.5, 0.2, 4.0])
            base_dir = np.array([-math.cos(angle_rad), 0.0, -math.sin(angle_rad) * 0.3])
            yaw = 90.0 + dynamics.heading_angle_deg
        elif "pass_by_right" in primitive_label:
            start_pos = np.array([-2.5, 0.2, 4.0])
            base_dir = np.array([math.cos(angle_rad), 0.0, -math.sin(angle_rad) * 0.3])
            yaw = 270.0 + dynamics.heading_angle_deg
        elif "approach_facing_cam" in primitive_label:
            start_pos = np.array([math.sin(angle_rad) * 1.5, 0.2, 6.0])
            base_dir = np.array([-math.sin(angle_rad) * 0.4, 0.0, -math.cos(angle_rad)])
            yaw = 0.0 + dynamics.heading_angle_deg
        elif "approach_facing_away" in primitive_label:
            start_pos = np.array([math.sin(angle_rad) * 1.5, 0.2, 6.0])
            base_dir = np.array([-math.sin(angle_rad) * 0.4, 0.0, -math.cos(angle_rad)])
            yaw = 180.0 + dynamics.heading_angle_deg
        elif "recede_facing_cam" in primitive_label:
            start_pos = np.array([0.0, 0.2, 2.0])
            base_dir = np.array([math.sin(angle_rad) * 0.3, 0.0, math.cos(angle_rad)])
            yaw = 0.0 + dynamics.heading_angle_deg
        elif "recede_facing_away" in primitive_label:
            start_pos = np.array([0.0, 0.2, 2.0])
            base_dir = np.array([math.sin(angle_rad) * 0.3, 0.0, math.cos(angle_rad)])
            yaw = 180.0 + dynamics.heading_angle_deg
        elif "loiter_stationary" in primitive_label:
            start_pos = np.array([0.2, 0.2, 3.5])
            base_dir = np.array([0.05, 0.0, 0.02])
            yaw = 45.0 + dynamics.heading_angle_deg
        elif "turn_around_pivot" in primitive_label:
            start_pos = np.array([0.0, 0.2, 5.0])
            base_dir = np.array([0.0, 0.0, -1.0])
            yaw = 0.0
        else:
            start_pos = np.array([0.0, 0.2, 4.0])
            base_dir = np.array([0.0, 0.0, 0.0])
            yaw = 0.0

        current_pos = np.copy(start_pos)
        velocity = base_dir * dynamics.walk_speed_mps

        burst_drop_counter = 0

        for step in range(num_frames):
            # Markov chain bursty occlusion (simulate 3-8 consecutive dropped frames)
            if burst_drop_counter > 0:
                burst_drop_counter -= 1
                continue

            if np.random.rand() < dynamics.frame_drop_ratio and 3 < step < num_frames - 5:
                burst_drop_counter = np.random.randint(2, 6)
                continue

            t_sec = step * dt

            # Pivot logic with micro-hesitation step-back
            if "turn_around_pivot" in primitive_label and step > num_frames // 2:
                yaw = 180.0
                velocity = np.array([0.0, 0.0, dynamics.walk_speed_mps])

            # Drunken walk random trajectory perturbation
            trajectory_jitter = np.array([
                np.random.normal(0, 0.02),
                0.0,
                np.random.normal(0, 0.02)
            ])
            current_pos += (velocity * dt) + trajectory_jitter

            # 3D Joint offsets
            gait_phase = 2.0 * math.pi * dynamics.cadence_hz * t_sec
            arm_offset = math.sin(gait_phase) * 0.25 * dynamics.arm_swing_amplitude
            leg_offset = math.sin(gait_phase) * 0.30

            # Phone walk: tuck wrist in front of chest
            wrist_offset = 0.0 if not dynamics.is_phone_walking else 0.20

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
                [-0.15, -0.20, wrist_offset],            # 9: L_Wrist (phone hold)
                [0.30, 0.0, arm_offset * 1.2],          # 10: R_Wrist
                [-0.12, 0.0, 0.0],                       # 11: L_Hip
                [0.12, 0.0, 0.0],                        # 12: R_Hip
                [-0.14, 0.40, leg_offset],               # 13: L_Knee
                [0.14, 0.40, -leg_offset],              # 14: R_Knee
                [-0.15, 0.85, leg_offset * 1.1],         # 15: L_Ankle
                [0.15, 0.85, -leg_offset * 1.1],        # 16: R_Ankle
            ], dtype=np.float32)

            yaw_rad = math.radians(yaw)
            cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
            rot_y = np.array([
                [cos_y, 0.0, sin_y],
                [0.0, 1.0, 0.0],
                [-sin_y, 0.0, cos_y]
            ], dtype=np.float32)

            joints_world = (joints_local @ rot_y.T) + current_pos

            keypoints_2d = np.zeros((17, 3), dtype=np.float32)
            valid_x, valid_y = [], []

            # Keypoint error injection: randomly swap Left & Right shoulders with 4% probability
            swap_limbs = np.random.rand() < dynamics.limb_swap_prob

            for i in range(17):
                target_idx = i
                if swap_limbs:
                    if i == L_SHOULDER: target_idx = R_SHOULDER
                    elif i == R_SHOULDER: target_idx = L_SHOULDER

                px, py, pz = self.project_3d_to_2d(joints_world[target_idx])
                in_frame = (0 <= px < self.width) and (0 <= py < self.height) and (pz > 0.3)

                if in_frame:
                    px += np.random.normal(0.0, dynamics.noise_sigma_pixels)
                    py += np.random.normal(0.0, dynamics.noise_sigma_pixels)
                    valid_x.append(px)
                    valid_y.append(py)

                conf = self.compute_self_occlusion_confidence(target_idx, yaw, in_frame, dynamics.is_phone_walking)
                keypoints_2d[i] = [px, py, conf]

            if len(valid_x) > 0:
                # Bounding box inflation noise (jacket/bag expansion)
                inflate_w = np.random.uniform(1.0, 1.0 + dynamics.bbox_noise_ratio)
                inflate_h = np.random.uniform(1.0, 1.0 + dynamics.bbox_noise_ratio)
                w_half = ((max(valid_x) - min(valid_x)) / 2.0) * inflate_w
                h_half = ((max(valid_y) - min(valid_y)) / 2.0) * inflate_h
                mid_x = (max(valid_x) + min(valid_x)) / 2.0
                mid_y = (max(valid_y) + min(valid_y)) / 2.0

                x1 = int(max(0, mid_x - w_half - 15))
                y1 = int(max(0, mid_y - h_half - 20))
                x2 = int(min(self.width - 1, mid_x + w_half + 15))
                y2 = int(min(self.height - 1, mid_y + h_half + 20))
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
