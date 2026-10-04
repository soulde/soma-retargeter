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
        globals_ = np.asarray(skeleton.compute_global_transforms(
            local, get_view_transform_for_source(source, "Mujoco")))
        human_root = "pelvis" if source == "smplx" else "Hips"
        hip_height = float(globals_[skeleton.joint_index(human_root), 2])
        if hip_height <= 0:
            raise ValueError(f"{source} reference must have positive pelvis height")
        ratio = float(robot_root[2]) / hip_height
        offsets = {}
        for name, entry in matches.items():
            human = globals_[skeleton.joint_index(name)]
            robot = body_transforms[bodies[entry["t_body"]]]
            human_rotation = Rotation.from_quat(human[3:])
            robot_rotation = Rotation.from_quat(robot[3:])
            offsets[name] = [
                robot_rotation.inv().apply(robot[:3] - ratio * human[:3]).tolist(),
                (human_rotation.inv() * robot_rotation).as_quat().tolist(),
            ]
        scaler = {
            "human_type": source, "human_root": human_root,
            "robot_type": "dr02", "robot_root": "base_link",
            "human_scale_ratio": ratio,
            "reference_joint_q": model.joint_q.numpy().tolist(),
            "human_joint_offsets": offsets,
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
