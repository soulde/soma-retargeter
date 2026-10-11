#!/usr/bin/env python3
"""Generate G1PHP-source calibration and IK configs for Chocolate.

The source reference comes from the bundled Unitree G1 MJCF neutral pose.
The target path must be the exact Chocolate MJCF installed by its asset package.
"""

import argparse
from pathlib import Path

import newton
import warp as wp
from scipy.spatial.transform import Rotation

from soma_retargeter.io.utils import get_asset_file, save_json

SOURCE_TO_BODY = {
    "Hips": "pelvis", "Chest": "torso_link",
    "LeftArm": "left_shoulder_pitch_link", "LeftForeArm": "left_elbow_link",
    "LeftHand": "left_wrist_yaw_link",
    "RightArm": "right_shoulder_pitch_link", "RightForeArm": "right_elbow_link",
    "RightHand": "right_wrist_yaw_link",
    "LeftLeg": "left_hip_pitch_link", "LeftShin": "left_knee_link",
    "LeftFoot": "left_ankle_roll_link",
    "RightLeg": "right_hip_pitch_link", "RightShin": "right_knee_link",
    "RightFoot": "right_ankle_roll_link",
}
TARGET_TO_BODY = {
    "Hips": "pelvis", "Chest": "torso_link",
    "LeftArm": "left_shoulder_pitch_link", "LeftForeArm": "left_elbow_link",
    "LeftHand": "left_wrist_link",
    "RightArm": "right_shoulder_pitch_link", "RightForeArm": "right_elbow_link",
    "RightHand": "right_wrist_link",
    "LeftLeg": "left_hip_pitch_link", "LeftShin": "left_knee_link",
    "LeftFoot": "left_ankle_roll_link",
    "RightLeg": "right_hip_pitch_link", "RightShin": "right_knee_link",
    "RightFoot": "right_ankle_roll_link",
}
WEIGHTS = {
    "Hips": (30.0, 2.0), "Chest": (2.0, 2.0),
    "LeftArm": (1.5, 1.0), "RightArm": (1.5, 1.0),
    "LeftForeArm": (3.0, 1.0), "RightForeArm": (3.0, 1.0),
    "LeftHand": (6.0, 0.0), "RightHand": (6.0, 0.0),
    "LeftLeg": (1.5, 0.15), "RightLeg": (1.5, 0.15),
    "LeftShin": (6.0, 0.5), "RightShin": (6.0, 0.5),
    "LeftFoot": (30.0, 2.0), "RightFoot": (30.0, 2.0),
}
LEG_CHAINS = {
    side: (f"{side}_hip_pitch_link", f"{side}_knee_link", f"{side}_ankle_roll_link")
    for side in ("left", "right")
}


def model_fk(path: Path):
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(path))
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, wp.zeros(model.joint_dof_count), state)
    labels = [str(label).rsplit("/", 1)[-1] for label in model.body_label]
    return model, state.body_q.numpy(), {name: i for i, name in enumerate(labels)}


def mean_leg_length(body_poses, body_indices):
    """Estimate leg length as hip-to-knee plus knee-to-ankle, averaged by side."""
    side_lengths = {}
    for side, (hip_name, knee_name, ankle_name) in LEG_CHAINS.items():
        hip = body_poses[body_indices[hip_name], :3]
        knee = body_poses[body_indices[knee_name], :3]
        ankle = body_poses[body_indices[ankle_name], :3]
        side_lengths[side] = float(
            ((hip - knee) ** 2).sum() ** 0.5 + ((knee - ankle) ** 2).sum() ** 0.5
        )
    return sum(side_lengths.values()) / len(side_lengths), side_lengths


def generate(chocolate_mjcf: Path, output_dir: Path):
    wp.set_device("cpu")
    g1_mjcf = get_asset_file("robotics", "unitree", "g1", "desc", "mjcf", "g1_29dof_rev_1_0.xml")
    _, source_bodies, source_indices = model_fk(g1_mjcf)
    target_model, target_bodies, target_indices = model_fk(chocolate_mjcf)
    for name in set(SOURCE_TO_BODY.values()) - set(source_indices):
        raise ValueError(f"G1 reference model is missing body {name}")
    for name in set(TARGET_TO_BODY.values()) - set(target_indices):
        raise ValueError(f"Chocolate reference model is missing body {name}")

    source_leg_length, source_side_lengths = mean_leg_length(source_bodies, source_indices)
    target_leg_length, target_side_lengths = mean_leg_length(target_bodies, target_indices)
    if source_leg_length <= 0 or target_leg_length <= 0:
        raise ValueError("Measured G1 and Chocolate leg lengths must be positive")
    ratio = target_leg_length / source_leg_length
    print(f"G1 leg lengths (m): {source_side_lengths}; mean={source_leg_length:.6f}")
    print(f"Chocolate leg lengths (m): {target_side_lengths}; mean={target_leg_length:.6f}")
    print(f"human_scale_ratio = Chocolate/G1 = {ratio:.8f}")
    offsets = {}
    matches = {}
    for name, source_body in SOURCE_TO_BODY.items():
        target_body = TARGET_TO_BODY[name]
        human = source_bodies[source_indices[source_body]]
        robot = target_bodies[target_indices[target_body]]
        human_rotation = Rotation.from_quat(human[3:])
        robot_rotation = Rotation.from_quat(robot[3:])
        translation = robot_rotation.inv().apply(robot[:3] - ratio * human[:3])
        rotation = human_rotation.inv() * robot_rotation
        offsets[name] = [translation.tolist(), rotation.as_quat().tolist()]
        t_weight, r_weight = WEIGHTS[name]
        matches[name] = {
            "t_body": target_body, "r_body": target_body,
            "t_weight": t_weight, "r_weight": r_weight,
        }

    scaler = {
        "human_type": "g1php", "human_root": "Hips",
        "robot_type": "chocolate", "robot_root": "pelvis",
        "human_scale_ratio": ratio,
        "reference_joint_q": target_model.joint_q.numpy().tolist(),
        "human_joint_offsets": offsets,
    }
    retargeter = {
        "num_initialization_frames": 10,
        "num_stabilization_frames": 5,
        "human_robot_scaler_config": "retargeting/g1php_scaler.json",
        "ik_iterations": 32,
        "joint_limit_weight": 15.0,
        "smooth_joint_filter_weight": 12.0,
        "enable_post_processing": False,
        "enable_contact_processing": False,
        "ik_match_table": matches,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "g1php_scaler.json", scaler)
    save_json(output_dir / "g1php.json", retargeter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chocolate-mjcf", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    generate(args.chocolate_mjcf, args.output_dir)
