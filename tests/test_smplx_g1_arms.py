import copy
import json
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp

from scripts.generate_smplx_configs import generate_retargeter_config
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline


DANCE_SAMPLE = Path.home() / "dance_gvhmr_smplx.npz"


def test_g1_smplx_arm_calibration_preserves_position_targets():
    soma_config = {
        "ik_map": {
            "LeftArm": {"t_weight": 1.5, "r_weight": 0.15},
            "RightArm": {"t_weight": 1.5, "r_weight": 0.15},
            "LeftForeArm": {"t_weight": 1.0, "r_weight": 1.0},
            "RightForeArm": {"t_weight": 1.0, "r_weight": 1.0},
            "LeftHand": {"r_weight": 1.2},
            "RightHand": {"r_weight": 1.2},
        }
    }
    original = copy.deepcopy(soma_config)

    g1_config = generate_retargeter_config(soma_config, "unitree_g1")
    dr02_config = generate_retargeter_config(soma_config, "dr02")
    checked_in = json.loads(
        (Path(__file__).parents[1] / "soma_retargeter/configs/unitree_g1/smplx_to_g1_retargeter_config.json")
        .read_text(encoding="utf-8")
    )
    scaler = json.loads(
        (Path(__file__).parents[1] / "soma_retargeter/configs/unitree_g1/smplx_to_scaler_config.json")
        .read_text(encoding="utf-8")
    )

    for side in ("left", "right"):
        for config in (g1_config, checked_in):
            assert config["ik_map"][f"{side}_shoulder"]["t_weight"] == 0.0
            assert config["ik_map"][f"{side}_shoulder"]["r_weight"] == 0.15
            assert config["ik_map"][f"{side}_elbow"]["t_weight"] == 6.0
            assert config["ik_map"][f"{side}_wrist"]["t_weight"] == 4.0
            assert config["ik_map"][f"{side}_wrist"]["r_weight"] == 0.01
            assert config["ik_map"][f"{side}_wrist"]["t_body"] == f"{side}_wrist_roll_link"
            assert config["ik_map"][f"{side}_wrist"]["t_offset"] == [0.084, 0.0, 0.0]
        for part in ("shoulder", "elbow", "wrist"):
            assert scaler["joint_scales"][f"{side}_{part}"] == 0.88
        assert g1_config["ik_map"][f"{side}_elbow"]["r_weight"] == 0.0
        assert dr02_config["ik_map"][f"{side}_elbow"]["r_weight"] == 1.0
    assert soma_config == original
    assert g1_config["use_local_wrist_rotation"] is True
    assert checked_in["use_local_wrist_rotation"] is True


@pytest.mark.skipif(not DANCE_SAMPLE.exists(), reason="local SMPL-X dance sample unavailable")
@pytest.mark.skipif(not wp.is_cuda_available(), reason="G1 GUI regression requires CUDA IK")
def test_g1_smplx_dance_first_frame_hands_reach_wrist_targets():
    with wp.ScopedDevice("cuda:0"):
        skeleton, animation = load_smplx_npz(str(DANCE_SAMPLE))
        short = AnimationBuffer(skeleton, 1, animation.sample_rate, animation.local_transforms[:1].copy())
        pipeline = NewtonPipeline(skeleton, "smplx", "unitree_g1")
        pipeline.add_input_motions([short], [wp.transform_identity()], True)
        output = pipeline.execute()[0]

        model = pipeline.ik_model
        wp.copy(model.joint_q, wp.array(np.asarray(output.data[0], dtype=np.float32), dtype=wp.float32))
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        body_q = state.body_q.numpy()
        body_names = [name.rsplit("/", 1)[-1] for name in model.body_label]

        for side in ("left", "right"):
            target = pipeline.input_targets[0][0, pipeline.mapped_joints.index(f"{side}_wrist"), :3]
            wrist = body_q[body_names.index(f"{side}_wrist_yaw_link"), :3]
            shoulder = body_q[body_names.index(f"{side}_shoulder_roll_link"), :3]
            assert np.linalg.norm(wrist - target) < 0.15, side
            assert np.linalg.norm(wrist - shoulder) > 0.25, side

            elbow_target = pipeline.input_targets[0][0, pipeline.mapped_joints.index(f"{side}_elbow"), :3]
            elbow = body_q[body_names.index(f"{side}_elbow_link"), :3]
            assert np.linalg.norm(elbow - elbow_target) < 0.07, side


@pytest.mark.skipif(not DANCE_SAMPLE.exists(), reason="local SMPL-X dance sample unavailable")
@pytest.mark.skipif(not wp.is_cuda_available(), reason="G1 GUI regression requires CUDA IK")
def test_g1_smplx_wrist_local_motion_avoids_right_angle_hook():
    with wp.ScopedDevice("cuda:0"):
        skeleton, animation = load_smplx_npz(str(DANCE_SAMPLE))
        frames = [0, 100, 500, 1000, 1500, 2500, 3500, 4200]
        short = AnimationBuffer(
            skeleton, len(frames), animation.sample_rate, animation.local_transforms[frames].copy()
        )
        pipeline = NewtonPipeline(skeleton, "smplx", "unitree_g1")
        pipeline.add_input_motions([short], [wp.transform_identity()], True)
        output = pipeline.execute()[0]

        joint_names = [name.rsplit("/", 1)[-1] for name in pipeline.ik_model.joint_label]
        joint_q_start = pipeline.ik_model.joint_q_start.numpy()
        for side in ("left", "right"):
            for part in ("roll", "pitch", "yaw"):
                coord = joint_q_start[joint_names.index(f"{side}_wrist_{part}_joint")]
                angles = [float(output.data[frame][coord]) for frame in range(len(frames))]
                assert max(abs(angle) for angle in angles) < np.deg2rad(70), (side, part)


@pytest.mark.skipif(not DANCE_SAMPLE.exists(), reason="local SMPL-X dance sample unavailable")
@pytest.mark.skipif(not wp.is_cuda_available(), reason="G1 IK regression requires CUDA")
def test_g1_smplx_right_elbow_follows_source_bend_without_limit_lock():
    with wp.ScopedDevice("cuda:0"):
        skeleton, animation = load_smplx_npz(str(DANCE_SAMPLE))
        short = AnimationBuffer(skeleton, 420, animation.sample_rate, animation.local_transforms[:420].copy())
        pipeline = NewtonPipeline(skeleton, "smplx", "unitree_g1")
        pipeline.add_input_motions([short], [wp.transform_identity()], True)
        output = pipeline.execute()[0]

        names = [name.rsplit("/", 1)[-1] for name in pipeline.ik_model.joint_label]
        joint = names.index("right_elbow_joint")
        coord = pipeline.ik_model.joint_q_start.numpy()[joint]
        elbow = np.array([float(frame[coord]) for frame in output.data[250:400]])
        assert np.count_nonzero(elbow > np.deg2rad(110)) < 15
