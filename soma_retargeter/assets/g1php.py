"""Loader for PHP locomotion NPZ motions recorded with the Unitree G1."""

from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from soma_retargeter.animation.animation_buffer import AnimationBuffer, create_animation_buffer_for_skeleton
from soma_retargeter.animation.skeleton import Skeleton


G1PHP_JOINTS = (
    "Hips", "Chest",
    "LeftArm", "LeftForeArm", "LeftHand",
    "RightArm", "RightForeArm", "RightHand",
    "LeftLeg", "LeftShin", "LeftFoot",
    "RightLeg", "RightShin", "RightFoot",
)
G1PHP_PARENTS = (-1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 9, 0, 11, 12)
G1PHP_BODY_NAMES = (
    "pelvis", "torso_link",
    "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_elbow_link", "right_wrist_yaw_link",
    "left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_knee_link", "right_ankle_roll_link",
)


def load_g1php_npz(path: str | Path, input_skeleton: Skeleton | None = None):
    """Load G1PHP world body poses (WXYZ quaternions) as canonical local effectors."""
    with np.load(path, allow_pickle=False) as data:
        required = {"fps", "body_pos_w", "body_quat_w", "body_names"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"G1PHP motion is missing NPZ arrays: {sorted(missing)}")
        body_names = [str(name) for name in data["body_names"].tolist()]
        positions = np.asarray(data["body_pos_w"], dtype=np.float64)
        quaternions_wxyz = np.asarray(data["body_quat_w"], dtype=np.float64)
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"G1PHP fps must be finite and positive, got {fps}")
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"G1PHP body_pos_w must have shape (frames, bodies, 3), got {positions.shape}")
    if quaternions_wxyz.shape != (*positions.shape[:2], 4):
        raise ValueError(
            "G1PHP body_quat_w must have shape (frames, bodies, 4) matching body_pos_w; "
            f"got {quaternions_wxyz.shape} and {positions.shape}")
    if positions.shape[0] == 0 or not np.isfinite(positions).all() or not np.isfinite(quaternions_wxyz).all():
        raise ValueError("G1PHP motion must contain finite body transforms and at least one frame")
    if len(set(body_names)) != len(body_names) or len(body_names) != positions.shape[1]:
        raise ValueError("G1PHP body_names must be unique and match the body array width")
    missing_bodies = sorted(set(G1PHP_BODY_NAMES) - set(body_names))
    if missing_bodies:
        raise ValueError(f"G1PHP motion is missing required G1 bodies: {missing_bodies}")

    quat_norms = np.linalg.norm(quaternions_wxyz, axis=-1)
    if np.any(quat_norms < 1e-8):
        raise ValueError("G1PHP body_quat_w contains a zero quaternion")
    # The PHP export follows Isaac Lab's WXYZ convention; scipy and Newton use XYZW.
    world_rotations = {
        name: Rotation.from_quat(
            quaternions_wxyz[:, body_names.index(name), :][..., [1, 2, 3, 0]]
            / quat_norms[:, body_names.index(name), None])
        for name in G1PHP_BODY_NAMES
    }
    world_positions = positions
    body_indices = {name: body_names.index(name) for name in G1PHP_BODY_NAMES}

    local = np.zeros((positions.shape[0], len(G1PHP_JOINTS)), dtype=wp.transform)
    for joint_idx, (name, body_name) in enumerate(zip(G1PHP_JOINTS, G1PHP_BODY_NAMES)):
        body_idx = body_indices[body_name]
        parent_idx = G1PHP_PARENTS[joint_idx]
        if parent_idx < 0:
            local_positions = world_positions[:, body_idx]
            local_rotations = world_rotations[body_name]
        else:
            parent_body_idx = body_indices[G1PHP_BODY_NAMES[parent_idx]]
            parent_body_name = G1PHP_BODY_NAMES[parent_idx]
            parent_rotations = world_rotations[parent_body_name]
            local_positions = parent_rotations.inv().apply(
                world_positions[:, body_idx] - world_positions[:, parent_body_idx])
            local_rotations = parent_rotations.inv() * world_rotations[body_name]
        local_quaternions = local_rotations.as_quat()
        for frame in range(positions.shape[0]):
            local[frame, joint_idx] = wp.transform(
                wp.vec3(*local_positions[frame]), wp.quat(*local_quaternions[frame]))

    skeleton = Skeleton(len(G1PHP_JOINTS), G1PHP_JOINTS, G1PHP_PARENTS, local[0])
    skeleton.up_axis = wp.vec3(0.0, 0.0, 1.0)
    skeleton.forward_axis = wp.vec3(1.0, 0.0, 0.0)
    animation = AnimationBuffer(skeleton, positions.shape[0], fps, local)
    if input_skeleton is not None:
        return input_skeleton, create_animation_buffer_for_skeleton(animation, input_skeleton)
    return skeleton, animation
