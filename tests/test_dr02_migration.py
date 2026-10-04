from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp

from app.csv_to_npz import convert_csv_to_npz
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.animation.skeleton import SkeletonInstance
from soma_retargeter.assets.lafan1 import load_lafan1_bvh
from soma_retargeter.assets.smplx import create_smplx_skeleton
from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.io.csv import save_csv
from soma_retargeter.io.utils import get_asset_file
from soma_retargeter.pipelines import utils
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer
from soma_retargeter.robotics.robot_registry import get_robot_asset_root
from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source
from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter


@pytest.mark.parametrize("source", ["soma", "smplx", "lafan1"])
def test_dr02_reference_effectors_match_robot_fk(source):
    # Catches stale scaler schemas, wrong source frames, and incorrect link mapping.
    if source == "soma":
        skeleton, animation = load_bvh(str(get_asset_file("soma", "soma_zero_frame0.bvh")))
        local = animation.get_local_transforms(0)
    elif source == "smplx":
        skeleton = create_smplx_skeleton()
        local = skeleton.reference_local_transforms.copy()
        local[0, 2] += 1.2867517  # Template's lowest toe is initially at -1.2867517 m.
    else:
        fixture = Path("/home/jvwei/datasets/lafan1/walk1_subject1.bvh")
        if not fixture.exists():
            pytest.skip("LAFAN1 calibration clip is not installed")
        skeleton, animation = load_lafan1_bvh(fixture)
        local = animation.get_local_transforms(0)

    with wp.ScopedDevice("cpu"):
        pipeline = SomaRetargetingPipeline(skeleton, source, "dr02")
        instance = SkeletonInstance(skeleton, [0, 0, 0], get_view_transform_for_source(source, "Mujoco"))
        instance.set_local_transforms(local)
        targets = pipeline.human_robot_scaler.compute_effectors_from_skeleton(instance, True)
        model = pipeline.ik_model
        state = model.state()
        newton.eval_fk(model, pipeline.human_robot_scaler.reference_joint_q,
                       wp.zeros(model.joint_dof_count), state)
        bodies = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(model.body_label)}
        config = utils.get_retargeter_config(source, "dr02")
        for name, entry in config["ik_match_table"].items():
            target = targets[pipeline.human_robot_scaler.effector_names().index(name)]
            robot = state.body_q.numpy()[bodies[entry["t_body"]]]
            np.testing.assert_allclose(target[:3], robot[:3], atol=2e-5)
            assert abs(np.dot(target[3:], robot[3:])) > 0.99999


def test_dr02_is_builtin_with_all_three_source_configs():
    assert "dr02" in utils.get_registered_targets()
    for source in ("soma", "smplx", "lafan1"):
        config = utils.get_retargeter_config(source, "dr02")
        assert config["ik_match_table"]
        assert "v02" not in config["human_robot_scaler_config"]
        assert (get_robot_asset_root("dr02") + "/" +
                config["human_robot_scaler_config"]).endswith(
                    f"configs/dr02/{source}_to_dr02_scaler_config.json")


def test_dr02_model_forward_axis_matches_retargeter_world():
    # DR02's head mesh faces +X; the retargeter world uses -Y as forward.
    with wp.ScopedDevice("cpu"):
        model = utils.create_robot_builder("dr02").finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, wp.zeros(model.joint_dof_count), state)
        body_names = [str(label).rsplit("/", 1)[-1] for label in model.body_label]
        base = state.body_q.numpy()[body_names.index("base_link")]
        forward = wp.quat_rotate(wp.quat(*base[3:7]), wp.vec3(1.0, 0.0, 0.0))
        np.testing.assert_allclose(np.asarray(forward), [0.0, -1.0, 0.0], atol=1e-5)


def test_dr02_generic_csv_exports_named_npz(tmp_path):
    # Catches exporting a builtin target without a package-specific CSV adapter.
    with wp.ScopedDevice("cpu"):
        builder = utils.create_robot_builder("dr02")
        model = builder.finalize()
        names = [str(label).rsplit("/", 1)[-1] for label, kind in zip(model.joint_label, model.joint_type.numpy())
                 if kind == newton.JointType.REVOLUTE]
        frames = np.tile(model.joint_q.numpy(), (3, 1))
        frames[1, 0] += 0.01
        frames[2, 0] += 0.02
        csv_path = tmp_path / "motion.csv"
        npz_path = tmp_path / "motion.npz"
        save_csv(csv_path, names, CSVAnimationBuffer.create_from_raw_data(frames, 30))
        convert_csv_to_npz(csv_path, npz_path, "dr02", 30, 50)
        with np.load(npz_path) as data:
            assert float(data["fps"]) == 50
            assert data["joint_pos"].shape == (4, 29)
            assert data["joint_names"].tolist() == names
            for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
                assert np.isfinite(data[key]).all()


@pytest.mark.parametrize("filename", ["walk1_subject1.bvh", "run1_subject2.bvh", "dance1_subject1.bvh"])
def test_dr02_lafan1_short_motion_retargets(filename):
    fixture = Path("/home/jvwei/datasets/lafan1") / filename
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")
    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        short = AnimationBuffer(skeleton, 12, animation.sample_rate,
                                animation.local_transforms[100:112].copy())
        pipeline = SomaRetargetingPipeline(skeleton, "lafan1", "dr02")
        pipeline.add_input_motions([short], [wp.transform_identity()], True)
        output = pipeline.execute()[0]
        frames = np.asarray(output.data)
        assert frames.shape == (12, 36)
        assert output.sample_rate == pytest.approx(30)
        assert np.isfinite(frames).all()
        assert np.all((frames[:, 2] > 0.05) & (frames[:, 2] < 1.5))
        lower = pipeline.ik_model.joint_limit_lower.numpy()[6:]
        upper = pipeline.ik_model.joint_limit_upper.numpy()[6:]
        assert np.all(frames[:, 7:] >= lower - 1e-5)
        assert np.all(frames[:, 7:] <= upper + 1e-5)


def test_dr02_headless_batch_uses_smplx_loader(tmp_path):
    from app.bvh_to_csv_converter import Viewer

    source = tmp_path / "input"
    source.mkdir()
    np.savez(source / "motion.npz", root_orient=np.zeros((3, 3)),
             pose_body=np.zeros((3, 63)), trans=np.tile([0.0, 1.2867517, 0.0], (3, 1)),
             mocap_frame_rate=30.0)
    viewer = Viewer.__new__(Viewer)
    viewer.config = {"import_folder": str(source), "export_folder": str(tmp_path / "output"),
                     "batch_size": 1, "retarget_source": "smplx", "retargeter": "Newton",
                     "retarget_target": "dr02"}
    viewer.converter = SpaceConverter(FacingDirectionType.MUJOCO)
    with wp.ScopedDevice("cpu"):
        viewer.batched_retargeting()
    rows = np.loadtxt(tmp_path / "output/motion.csv", delimiter=",", skiprows=1)
    assert rows.shape == (3, 36)
    assert np.isfinite(rows).all()


def test_dr02_stabilizer_reset_evaluates_supplied_coordinates():
    skeleton, _ = load_bvh(str(get_asset_file("soma", "soma_zero_frame0.bvh")))
    with wp.ScopedDevice("cpu"):
        pipeline = SomaRetargetingPipeline(skeleton, "soma", "dr02")
        stabilizer = pipeline.limb_stabilizer
        stabilizer.setup_num_envs(1)
        coordinates = stabilizer.joint_q.numpy()
        coordinates[0, 0] = 1.25
        stabilizer.reset_state(wp.array(coordinates, dtype=wp.float32))
        assert stabilizer.state.body_q.numpy()[stabilizer.pelvis_idx, 0] == pytest.approx(1.25)
