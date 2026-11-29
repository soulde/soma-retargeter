import json

import numpy as np
import warp as wp

from soma_retargeter.animation.skeleton import Skeleton, SkeletonInstance
from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler


def test_segment_scale_preserves_parent_joint_anchor_and_scales_bone_length(tmp_path):
    names = ["Hips", "Spine2", "LeftArm", "LeftForeArm"]
    parents = [-1, 0, 1, 2]
    local = np.array([
        [0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 1],
    ], dtype=np.float32)
    skeleton = Skeleton(4, names, parents, local)
    instance = SkeletonInstance(skeleton, wp.vec3(1, 1, 1), wp.transform_identity())
    config = {
        "robot_type": "test",
        "human_height_assumption": 1.0,
        "joint_scales": {"Hips": 1.0, "Spine2": 1.0, "LeftArm": 0.5, "LeftForeArm": 0.25},
        "joint_scale_modes": {"LeftArm": "segment", "LeftForeArm": "segment"},
        "joint_parents": {"Hips": "", "Spine2": "Hips", "LeftArm": "Spine2", "LeftForeArm": "LeftArm"},
        "joint_offsets": {name: [[0, 0, 0], [0, 0, 0, 1]] for name in names},
    }
    path = tmp_path / "scaler.json"
    path.write_text(json.dumps(config))

    scaled = HumanToRobotScaler(skeleton, 1.0, str(path)).compute_effectors_from_skeleton(instance, True)

    np.testing.assert_allclose(scaled[:, :3], [
        [0, 0, 0], [1, 0, 0], [1, 0.5, 0], [1, 0.75, 0]
    ], atol=1e-6)


def test_segment_scale_preserves_source_world_direction(tmp_path):
    local = np.array([
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
    ], dtype=np.float32)
    skeleton = Skeleton(3, ["Hips", "Spine2", "LeftArm"], [-1, 0, 1], local)
    instance = SkeletonInstance(skeleton, wp.vec3(1, 1, 1), wp.transform_identity())
    config = {
        "robot_type": "test",
        "human_height_assumption": 1.0,
        "joint_scales": {"Hips": 1.0, "Spine2": 1.0, "LeftArm": 0.5},
        "joint_scale_modes": {"LeftArm": "segment"},
        "joint_parents": {"Hips": "", "Spine2": "Hips", "LeftArm": "Spine2"},
        "joint_offsets": {
            "Hips": [[0, 0, 0], [0, 0, 0, 1]],
            "Spine2": [[0, 0, 0], [0, 0, 2 ** -0.5, 2 ** -0.5]],
            "LeftArm": [[0, 0, 0], [0, 0, 0, 1]],
        },
    }
    path = tmp_path / "rotated_scaler.json"
    path.write_text(json.dumps(config))

    scaled = HumanToRobotScaler(skeleton, 1.0, str(path)).compute_effectors_from_skeleton(instance, True)

    np.testing.assert_allclose(scaled[2, :3], [0.5, 0, 0], atol=1e-6)


def test_urdf_anchor_places_shoulder_at_measured_parent_relative_position(tmp_path):
    local = np.array([
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [-1, 0, 0, 0, 0, 0, 1],
    ], dtype=np.float32)
    names = ["Hips", "Spine2", "LeftArm", "RightArm"]
    skeleton = Skeleton(4, names, [-1, 0, 1, 1], local)
    instance = SkeletonInstance(skeleton, wp.vec3(1, 1, 1), wp.transform_identity())
    config = {
        "robot_type": "test",
        "human_height_assumption": 1.0,
        "joint_scales": {name: 1.0 for name in names},
        "joint_scale_modes": {"LeftArm": "anchor", "RightArm": "anchor"},
        "joint_anchor_offsets": {
            "LeftArm": [0.017, 0.181, 0.0485],
            "RightArm": [0.017, -0.181, 0.0485],
        },
        "joint_parents": {
            "Hips": "", "Spine2": "Hips",
            "LeftArm": "Spine2", "RightArm": "Spine2",
        },
        "joint_offsets": {
            name: [[0, 0, 0], [0, 0, 0, 1]] for name in names
        },
    }
    path = tmp_path / "anchor_scaler.json"
    path.write_text(json.dumps(config))

    scaled = HumanToRobotScaler(skeleton, 1.0, str(path)).compute_effectors_from_skeleton(instance, True)

    np.testing.assert_allclose(scaled[2, :3], [0.017, 0.181, 0.0485], atol=1e-6)
    np.testing.assert_allclose(scaled[3, :3], [0.017, -0.181, 0.0485], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(scaled[2, :3] - scaled[3, :3]), 0.362, atol=1e-6)
