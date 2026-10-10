#!/usr/bin/env python3
"""Calibrate DR02 v0.2 effectors against model FK, retaining legacy configs.

Run with the soma-retargeter environment and a standard LAFAN1 BVH:
  .venv/bin/python scripts/generate_dr02_configs.py --lafan1-reference <clip.bvh>
Calibration uses frame zero. Generated files need motion-quality validation
after changing the reference clip; LAFAN1 hierarchy offsets are not a rest pose.
"""

import argparse
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from soma_retargeter.assets.lafan1 import load_lafan1_bvh
from soma_retargeter.assets.smplx import create_smplx_skeleton
from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.io.utils import get_asset_file, get_config_file, save_json
from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source


SOMA_TO_LAFAN1 = {
    "Hips": "Hips", "Chest": "Spine2",
    "LeftArm": "LeftArm", "LeftForeArm": "LeftForeArm", "LeftHand": "LeftHand",
    "RightArm": "RightArm", "RightForeArm": "RightForeArm", "RightHand": "RightHand",
    "LeftLeg": "LeftUpLeg", "LeftShin": "LeftLeg", "LeftFoot": "LeftFoot",
    "RightLeg": "RightUpLeg", "RightShin": "RightLeg", "RightFoot": "RightFoot",
}


def generate(lafan1_reference: Path, output_dir: Path) -> None:
    """Write current-schema configs with effectors aligned to DR02's neutral FK."""
    wp.set_device("cpu")
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(get_config_file("dr02", "mjcf", "dr02_robot.xml")))
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, wp.zeros(model.joint_dof_count), state)
    body_transforms = state.body_q.numpy()
    bodies = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(model.body_label)}
    soma_skeleton, soma_anim = load_bvh(str(get_asset_file("soma", "soma_zero_frame0.bvh")))
    lafan_skeleton, lafan_anim = load_lafan1_bvh(lafan1_reference)
    smplx_skeleton = create_smplx_skeleton()
    smplx_local = smplx_skeleton.reference_local_transforms.copy()
    # The exported SMPL-X template is centered around the model origin,
    # rather than standing on the world ground. Lift only the calibration pose.
    smplx_global = np.asarray(smplx_skeleton.compute_global_transforms(smplx_local, wp.transform_identity()))
    smplx_local[0, 2] -= min(float(smplx_global[smplx_skeleton.joint_index(name), 2])
                             for name in ("left_foot", "right_foot"))
    sources = {
        "soma": (soma_skeleton, soma_anim.get_local_transforms(0)),
        "smplx": (smplx_skeleton, smplx_local),
        "lafan1": (lafan_skeleton, lafan_anim.get_local_transforms(0)),
    }
    root = get_config_file("dr02")
    legacy_soma = json.loads((root / "soma_to_dr02_retargeter_config.json").read_text())
    robot_root = body_transforms[bodies["base_link"]]
    for source, (skeleton, local) in sources.items():
        legacy_source = "soma" if source == "lafan1" else source
        legacy = json.loads((root / f"{legacy_source}_to_dr02_retargeter_config.json").read_text())
        matches = legacy.get("ik_map", legacy.get("ik_match_table"))
        if matches is None:
            raise ValueError(f"{source} DR02 config is missing ik_map/ik_match_table")
        if source == "lafan1":
            soma_matches = legacy_soma.get("ik_map", legacy_soma.get("ik_match_table"))
            matches = {SOMA_TO_LAFAN1[name]: entry for name, entry in soma_matches.items() if name in SOMA_TO_LAFAN1}
            # Track anatomical joint positions after morphology calibration.
            # Keep orientation constraints weaker than elbow/wrist positions.
            for name in ("LeftArm", "RightArm"):
                matches[name]["t_weight"] = 4.0
                matches[name]["r_body"] = f"{name.replace('Arm', '').lower()}_shoulder_z_link"
                matches[name]["r_weight"] = 0.1
            for name in ("LeftForeArm", "RightForeArm"):
                matches[name]["t_weight"] = 4.0
                matches[name]["r_weight"] = 0.3
            for name in ("LeftHand", "RightHand"):
                matches[name]["t_body"] = f"{name.replace('Hand', '').lower()}_wrist_z_link"
                matches[name]["t_weight"] = 6.0
                matches[name]["r_weight"] = 0.1
            for side in ("Left", "Right"):
                matches[f"{side}UpLeg"]["t_body"] = f"{side.lower()}_hip_y_link"
        globals_ = np.asarray(skeleton.compute_global_transforms(
            local, get_view_transform_for_source(source, "Mujoco")))
        human_root = "pelvis" if source == "smplx" else "Hips"
        if source == "lafan1":
            # Reference clips include world-space travel. Calibrate morphology
            # around the pelvis, without baking the clip origin into offsets.
            globals_[:, :2] -= globals_[skeleton.joint_index(human_root), :2].copy()
        hip_height = float(globals_[skeleton.joint_index(human_root), 2])
        if hip_height <= 0:
            raise ValueError(f"{source} reference must have positive pelvis height")
        ratio = float(robot_root[2]) / hip_height
        if source == "lafan1":
            # Keep LAFAN1 morphology unscaled: DR02 is taller than the source.
            ratio = 1.0
        segment_scales = {}
        parent_anchors = {}
        forearm_alignments = {}
        upper_arm_alignments = {}
        if source == "lafan1":
            for side in ("Left", "Right"):
                shoulder = globals_[skeleton.joint_index(f"{side}Arm"), :3]
                elbow = globals_[skeleton.joint_index(f"{side}ForeArm"), :3]
                wrist = globals_[skeleton.joint_index(f"{side}Hand"), :3]
                robot_elbow = body_transforms[bodies[f"{side.lower()}_elbow_link"], :3]
                robot_wrist = body_transforms[bodies[f"{side.lower()}_wrist_z_link"], :3]
                robot_shoulder = body_transforms[bodies[f"{side.lower()}_shoulder_y_link"], :3]
                human_upper = elbow - shoulder
                robot_upper = robot_elbow - robot_shoulder
                human_axis = wrist - elbow
                robot_axis = robot_wrist - robot_elbow
                # Match actual bone lengths; Hand maps to the wrist joint,
                # before the extra 8 cm offset to the distal wrist_x link.
                # DR02's shoulder mount is fixed in the chest frame. Scaling
                # the source clavicle vector also preserves unreachable
                # front/back and vertical shoulder displacement.
                robot_chest = body_transforms[bodies["body"]]
                parent_anchors[f"{side}Arm"] = Rotation.from_quat(robot_chest[3:]).inv().apply(
                    robot_shoulder - robot_chest[:3]).tolist()
                segment_scales[f"{side}ForeArm"] = float(np.linalg.norm(robot_upper) / (ratio * np.linalg.norm(human_upper)))
                segment_scales[f"{side}Hand"] = float(np.linalg.norm(robot_axis) / (ratio * np.linalg.norm(human_axis)))
                human_hip = globals_[skeleton.joint_index(f"{side}UpLeg"), :3]
                human_knee = globals_[skeleton.joint_index(f"{side}Leg"), :3]
                human_ankle = globals_[skeleton.joint_index(f"{side}Foot"), :3]
                robot_hip = body_transforms[bodies[f"{side.lower()}_hip_y_link"], :3]
                robot_knee = body_transforms[bodies[f"{side.lower()}_knee_link"], :3]
                robot_ankle = body_transforms[bodies[f"{side.lower()}_ankle_x_link"], :3]
                segment_scales[f"{side}UpLeg"] = 1.5
                segment_scales[f"{side}Leg"] = float(np.linalg.norm(robot_knee - robot_hip) / (ratio * np.linalg.norm(human_knee - human_hip)))
                segment_scales[f"{side}Foot"] = float(np.linalg.norm(robot_ankle - robot_knee) / (ratio * np.linalg.norm(human_ankle - human_knee)))
                human_normal = np.cross(human_upper, human_axis)
                robot_normal = np.cross(robot_upper, robot_axis)
                if min(np.linalg.norm(human_normal), np.linalg.norm(robot_normal)) < 1e-8:
                    raise ValueError(f"{side} calibration arm must be bent to define its elbow plane")
                human_normal /= np.linalg.norm(human_normal)
                robot_normal /= np.linalg.norm(robot_normal)
                upper_arm_alignments[side], _ = Rotation.align_vectors(
                    [human_upper / np.linalg.norm(human_upper), human_normal],
                    [robot_upper / np.linalg.norm(robot_upper), robot_normal])
                forearm_alignments[side], _ = Rotation.align_vectors(
                    [human_axis / np.linalg.norm(human_axis), human_normal],
                    [robot_axis / np.linalg.norm(robot_axis), robot_normal])
        offsets = {}
        for name, entry in matches.items():
            human = globals_[skeleton.joint_index(name)]
            robot = body_transforms[bodies[entry["t_body"]]]
            human_rotation = Rotation.from_quat(human[3:])
            robot_rotation = Rotation.from_quat(body_transforms[bodies[entry["r_body"]]][3:])
            effector_rotation = robot_rotation
            if source == "lafan1":
                for side in ("Left", "Right"):
                    if name == f"{side}Arm":
                        effector_rotation = upper_arm_alignments[side] * robot_rotation
                        break
                    if name in (f"{side}ForeArm", f"{side}Hand"):
                        # Calibrate the bone axis, rather than forcing a bent
                        # walking frame's orientation onto neutral robot FK.
                        effector_rotation = forearm_alignments[side] * robot_rotation
                        break
            position_rotation = Rotation.from_quat(robot[3:])
            translation = position_rotation.inv().apply(robot[:3] - ratio * human[:3]).tolist()
            if source == "lafan1":
                translation = [0.0, 0.0, 0.0]
                if name == "Spine2":
                    # The source chest landmark is above DR02's chest origin.
                    # Correct in chest axes so the shoulder mounts also follow
                    # this displacement during leaning and torso rotation.
                    translation[2] = -0.0252
            offsets[name] = [
                translation,
                (human_rotation.inv() * effector_rotation).as_quat().tolist(),
            ]
        scaler = {
            "human_type": source, "human_root": human_root,
            "robot_type": "dr02", "robot_root": "base_link",
            "human_scale_ratio": ratio,
            "reference_joint_q": model.joint_q.numpy().tolist(),
            "human_joint_offsets": offsets,
        }
        if source == "lafan1":
            scaler["human_joint_segment_scales"] = segment_scales
            scaler["human_joint_parent_anchors"] = parent_anchors
            # Shoulder mounts follow calibrated chest orientation.
            scaler["human_joint_world_offsets"] = {
                f"{side}{joint}": [0.0, 0.0, 0.0]
                for side in ("Left", "Right") for joint in ("Arm", "ForeArm", "Hand")
            }
        config = {key: value for key, value in legacy.items()
                  if key not in ("initialization_pose", "model_height", "feet_stabilizer_config", "ik_map", "ik_match_table", "feet_joint_names", "collision_weight")}
        config.update({
            "human_robot_scaler_config": f"../../../configs/dr02/{source}_to_dr02_scaler_config.json",
            "ik_match_table": matches,
            "post_processing": {"robot_config": "../../../configs/dr02/dr02_post_processing_config.json"},
            # Preserve legacy behavior. Plant correction additionally requires
            # authored source foot landmarks (currently bundled only for SOMA).
            "enable_contact_processing": False,
        })
        # Current smooth-filter masks include weight and lower/upper limit margins.
        config["smooth_joint_filter_objective_body_masks"] = {
            name: [weight[0] if isinstance(weight, list) else weight, 1.0, 1.0]
            for name, weight in legacy["smooth_joint_filter_objective_body_masks"].items()
        }
        if source == "lafan1":
            for side in ("left", "right"):
                for joint in ("elbow", "wrist_z", "wrist_y", "wrist_x"):
                    config["smooth_joint_filter_objective_body_masks"][f"{side}_{joint}_link"] = [0.15, 1.0, 1.0]
        save_json(output_dir / f"{source}_to_dr02_scaler_config.json", scaler)
        save_json(output_dir / f"{source}_to_dr02_retargeter_config.json", config)
    stabilizer = json.loads((root / "dr02_feet_stabilizer_config.json").read_text())
    stabilizer.pop("robot_type", None)
    stabilizer["ik_limbs"] = {
        "LeftFoot": stabilizer["ik_limbs"]["left_leg"],
        "RightFoot": stabilizer["ik_limbs"]["right_leg"],
    }
    stabilizer["ik_limbs"]["left_ankle"] = stabilizer["ik_limbs"]["LeftFoot"]
    stabilizer["ik_limbs"]["right_ankle"] = stabilizer["ik_limbs"]["RightFoot"]
    stabilizer["root_correction_ratio"] = 0.0
    stabilizer["root_smooth_alpha"] = 0.8
    save_json(output_dir / "dr02_post_processing_config.json", {
        "limb_stabilizer": stabilizer,
        "contact_correction": {
            "transition_frames": 4, "propagation_ratio": 0.4,
            "rotation_propagation_ratio": 0.15,
            "enable_flatten_foot_plant": True, "sole_normal_local": [0.0, 0.0, 1.0],
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lafan1-reference", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=get_config_file("dr02"))
    args = parser.parse_args()
    generate(args.lafan1_reference, args.output_dir)
