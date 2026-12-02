import json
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


@pytest.mark.parametrize("source", ["soma", "smplx"])
def test_dr02_reference_effectors_match_robot_fk(source):
    # Catches stale scaler schemas, wrong source frames, and incorrect link mapping.
    if source == "soma":
        skeleton, animation = load_bvh(str(get_asset_file("soma", "soma_zero_frame0.bvh")))
        local = animation.get_local_transforms(0)
    elif source == "smplx":
        skeleton = create_smplx_skeleton()
        local = skeleton.reference_local_transforms.copy()
        local[0, 2] += 1.2867517  # Template's lowest toe is initially at -1.2867517 m.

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


def test_dr02_lafan1_calibration_excludes_reference_world_translation():
    fixture = Path("/home/jvwei/datasets/lafan1/walk1_subject1.bvh")
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")
    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        pipeline = SomaRetargetingPipeline(skeleton, "lafan1", "dr02")
        scaler = pipeline.human_robot_scaler
        # No multi-meter origin or pose-dependent arm-position compensation.
        assert np.max(np.linalg.norm(scaler.mapped_joint_offsets.numpy()[:, :3], axis=1)) < 0.25
        instance = SkeletonInstance(skeleton, [0, 0, 0], wp.transform_identity())
        for frame in (0, 100, 200):
            instance.set_local_transforms(animation.get_local_transforms(frame))
            targets = scaler.compute_effectors_from_skeleton(instance, True)
            pelvis = targets[scaler.effector_names().index("Hips")]
            expected = animation.get_local_transforms(frame)[0, :2] * scaler.human_scale_ratio
            np.testing.assert_allclose(pelvis[:2], expected, atol=2e-5)
            human_pose = instance.compute_global_transforms()
            # LAFAN1 retains source root/torso placement; arm endpoints use
            # articulated morphology, so they need not equal raw source joints
            # or the robot's neutral pose used by SOMA/SMPL-X calibration.
            names = scaler.effector_names()
            chest = targets[names.index("Spine2")]
            chest_offset = scaler.mapped_joint_offsets.numpy()[names.index("Spine2"), :3]
            expected = human_pose[skeleton.joint_index("Spine2"), :3] * scaler.human_scale_ratio + np.asarray(wp.quat_rotate(wp.quat(*chest[3:]), wp.vec3(*chest_offset)))
            np.testing.assert_allclose(chest[:3], expected, atol=2e-5)
            for side in ("Left", "Right"):
                for parent, child in (("Arm", "ForeArm"), ("ForeArm", "Hand")):
                    ratio = scaler.mapped_segment_scales.numpy()[names.index(side + child)]
                    expected = (human_pose[skeleton.joint_index(side + child), :3] -
                                human_pose[skeleton.joint_index(side + parent), :3]) * ratio * scaler.human_scale_ratio
                    actual = targets[names.index(side + child), :3] - targets[names.index(side + parent), :3]
                    np.testing.assert_allclose(actual, expected, atol=2e-5)


def test_dr02_is_builtin_with_all_three_source_configs():
    assert "dr02" in utils.get_registered_targets()
    for source in ("soma", "smplx", "lafan1"):
        config = utils.get_retargeter_config(source, "dr02")
        assert config["ik_match_table"]
        assert "v02" not in config["human_robot_scaler_config"]
        assert (get_robot_asset_root("dr02") + "/" +
                config["human_robot_scaler_config"]).endswith(
                    f"configs/dr02/{source}_to_dr02_scaler_config.json")


def test_generated_lafan1_dr02_config_prioritizes_arm_positions(tmp_path):
    from scripts.generate_dr02_configs import generate

    reference = Path("/home/jvwei/datasets/lafan1/walk1_subject1.bvh")
    if not reference.exists():
        pytest.skip("LAFAN1 calibration clip is not installed")
    with wp.ScopedDevice("cpu"):
        generate(reference, tmp_path)
    config = json.loads((tmp_path / "lafan1_to_dr02_retargeter_config.json").read_text())
    scaler = json.loads((tmp_path / "lafan1_to_dr02_scaler_config.json").read_text())
    assert scaler["human_scale_ratio"] == 1.0
    for name, (translation, _rotation) in scaler["human_joint_offsets"].items():
        assert translation == ([0.0, 0.0, -0.0252] if name == "Spine2" else [0.0, 0.0, 0.0])
    for side in ("Left", "Right"):
        matches = config["ik_match_table"]
        assert matches[side + "Arm"]["r_weight"] == 0.1
        assert matches[side + "ForeArm"]["r_weight"] == 0.3
        assert matches[side + "Hand"]["r_weight"] == 0.1
        assert matches[side + "Hand"]["t_body"] == side.lower() + "_wrist_z_link"
        assert matches[side + "Arm"]["t_weight"] == 4.0
        assert matches[side + "ForeArm"]["t_weight"] == 4.0
        assert matches[side + "Hand"]["t_weight"] == 6.0
        scales = scaler["human_joint_segment_scales"]
        assert side + "Arm" not in scales
        np.testing.assert_allclose(
            scaler["human_joint_parent_anchors"][side + "Arm"],
            [-0.02, 0.22315 if side == "Left" else -0.22315, 0.235], atol=1e-6)
        assert scales[side + "ForeArm"] == pytest.approx(0.265 / 0.33, rel=1e-4)
        assert scales[side + "Hand"] == pytest.approx(0.1595 / 0.252, rel=1e-4)
        assert matches[side + "UpLeg"]["t_body"] == side.lower() + "_hip_y_link"
        assert scales[side + "UpLeg"] == 1.5
        assert scales[side + "Leg"] == pytest.approx(0.4194 / 0.435, rel=1e-4)
        assert scales[side + "Foot"] == pytest.approx(0.410 / 0.423722, rel=1e-4)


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
            assert "body_quat_xyzw" in data and "body_quat_w" not in data
            for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_xyzw", "body_lin_vel_w", "body_ang_vel_w"):
                assert np.isfinite(data[key]).all()
            expected_beyondmimic_quat = data["body_quat_xyzw"][..., [3, 0, 1, 2]].copy()

        beyondmimic_npz_path = tmp_path / "motion_beyondmimic.npz"
        convert_csv_to_npz(csv_path, beyondmimic_npz_path, "dr02", 30, 50,
                           out_beyondmimic=True)
        with np.load(beyondmimic_npz_path) as data:
            assert "body_quat_w" in data and "body_quat_xyzw" not in data
            np.testing.assert_allclose(data["body_quat_w"], expected_beyondmimic_quat, atol=1e-6)


@pytest.mark.parametrize("filename", ["walk1_subject1.bvh", "run1_subject2.bvh", "dance1_subject1.bvh", "dance2_subject1.bvh"])
def test_dr02_lafan1_short_motion_retargets(filename):
    fixture = Path("/home/jvwei/datasets/lafan1") / filename
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")
    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        start = 400 if filename == "dance2_subject1.bvh" else 100
        short = AnimationBuffer(skeleton, 12, animation.sample_rate,
                                animation.local_transforms[start:start + 12].copy())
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


def test_dr02_lafan1_elbow_bend_tracks_walk():
    fixture = Path("/home/jvwei/datasets/lafan1/walk1_subject1.bvh")
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")

    def bend(shoulder, elbow, wrist):
        upper, lower = elbow - shoulder, wrist - elbow
        cosine = np.dot(upper, lower) / np.linalg.norm(upper) / np.linalg.norm(lower)
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        start, count = 100, 40
        pipeline = SomaRetargetingPipeline(skeleton, "lafan1", "dr02")
        short = AnimationBuffer(skeleton, count, animation.sample_rate,
                                animation.local_transforms[start:start + count].copy())
        pipeline.add_input_motions([short], [wp.transform_identity()], True)
        frames = np.asarray(pipeline.execute()[0].data)
        model = pipeline.ik_model
        state = model.state()
        bodies = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(model.body_label)}
        source, result = {side: [] for side in ("Left", "Right")}, {side: [] for side in ("Left", "Right")}
        for i, q in enumerate(frames):
            human = np.asarray(skeleton.compute_global_transforms(
                animation.get_local_transforms(start + i), get_view_transform_for_source("lafan1", "Mujoco")))
            newton.eval_fk(model, wp.array(q, dtype=wp.float32), wp.zeros(model.joint_dof_count), state)
            robot = state.body_q.numpy()
            for side in source:
                source[side].append(bend(*[human[skeleton.joint_index(side + suffix), :3]
                                          for suffix in ("Arm", "ForeArm", "Hand")]))
                result[side].append(bend(*[robot[bodies[side.lower() + suffix], :3]
                                          for suffix in ("_shoulder_y_link", "_elbow_link", "_wrist_z_link")]))
        for side in source:
            assert np.mean(np.abs(np.asarray(source[side]) - result[side])) < 10.0
            assert np.corrcoef(source[side], result[side])[0, 1] > 0.85


def test_lafan1_shoulder_lift_preserves_arm_segments(tmp_path):
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    from soma_retargeter.io.utils import get_config_file

    fixture = Path("/home/jvwei/datasets/lafan1/walk1_subject1.bvh")
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")
    config = json.loads(get_config_file("dr02", "lafan1_to_dr02_scaler_config.json").read_text())
    config.pop("human_joint_world_offsets", None)
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(json.dumps(config))
    arm_names = [side + joint for side in ("Left", "Right") for joint in ("Arm", "ForeArm", "Hand")]
    config["human_joint_world_offsets"] = {name: [0.0, 0.0, 0.03] for name in arm_names}
    lifted_file = tmp_path / "lifted.json"
    lifted_file.write_text(json.dumps(config))
    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        short = AnimationBuffer(skeleton, 3, animation.sample_rate, animation.local_transforms[[0, 100, 200]].copy())
        baseline = HumanToRobotScaler(skeleton, baseline_file)
        lifted = HumanToRobotScaler(skeleton, lifted_file)
        transform = get_view_transform_for_source("lafan1", "Mujoco")
        before = baseline.compute_effectors_from_buffer(short, True, transform)
        after = lifted.compute_effectors_from_buffer(short, True, transform)
        instance = SkeletonInstance(skeleton, [0, 0, 0], transform)
        instance.set_local_transforms(animation.get_local_transforms(100))
        np.testing.assert_allclose(lifted.compute_effectors_from_skeleton(instance, True), after[1], atol=1e-6)
        np.testing.assert_allclose(before[:, :, 3:], after[:, :, 3:], atol=1e-6)
        for name in baseline.effector_names():
            index = baseline.effector_names().index(name)
            shift = [0.0, 0.0, 0.03] if name in arm_names else [0.0, 0.0, 0.0]
            np.testing.assert_allclose(after[:, index, :3] - before[:, index, :3],
                                       np.tile(shift, (3, 1)), atol=1e-6)


def test_lafan1_segment_offsets_preserve_bones_through_elbow_rotation(tmp_path):
    """Morphology offsets follow articulated arm and leg bones in bent frames."""
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    from soma_retargeter.io.utils import get_config_file

    fixture = Path("/home/jvwei/datasets/lafan1/dance2_subject1.bvh")
    if not fixture.exists():
        pytest.skip("local LAFAN1 motion is not installed")
    config = json.loads(get_config_file("dr02", "lafan1_to_dr02_scaler_config.json").read_text())
    config["human_joint_segment_scales"] = {
        side + joint: ratio for side in ("Left", "Right")
        for joint, ratio in (("ForeArm", 0.803), ("Hand", 0.633),
                             ("UpLeg", 1.5), ("Leg", 0.4194 / 0.435),
                             ("Foot", 0.41 / 0.423722))
    }
    for side in ("Left", "Right"):
        for joint in ("ForeArm", "Hand"):
            config["human_joint_offsets"][side + joint][0] = [0.0, 0.0, 0.0]
    path = tmp_path / "segments.json"
    path.write_text(json.dumps(config))
    frames = [0, 1417, 1427, 1538, 3682, 4046, 4994]
    with wp.ScopedDevice("cpu"):
        skeleton, animation = load_lafan1_bvh(fixture)
        short = AnimationBuffer(skeleton, len(frames), animation.sample_rate,
                                animation.local_transforms[frames].copy())
        scaler = HumanToRobotScaler(skeleton, path)
        effectors = scaler.compute_effectors_from_buffer(short, True)
        names = scaler.effector_names()
        for i, frame in enumerate(frames):
            human = np.asarray(skeleton.compute_global_transforms(animation.get_local_transforms(frame)))
            instance = SkeletonInstance(skeleton, [0, 0, 0], wp.transform_identity())
            instance.set_local_transforms(animation.get_local_transforms(frame))
            np.testing.assert_allclose(scaler.compute_effectors_from_skeleton(instance, True), effectors[i], atol=1e-6)
            for side in ("Left", "Right"):
                for parent, child, ratio in (("Arm", "ForeArm", 0.803), ("ForeArm", "Hand", 0.633),
                                             ("UpLeg", "Leg", 0.4194 / 0.435),
                                             ("Leg", "Foot", 0.41 / 0.423722)):
                    expected = (human[skeleton.joint_index(side + child), :3] -
                                human[skeleton.joint_index(side + parent), :3]) * ratio * config["human_scale_ratio"]
                    actual = effectors[i, names.index(side + child), :3] - effectors[i, names.index(side + parent), :3]
                    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_lafan1_parent_anchors_follow_chest_and_propagate_arm_segments(tmp_path):
    """Shoulder mounts use chest axes, with bone directions preserved downstream."""
    from scipy.spatial.transform import Rotation
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    from soma_retargeter.io.utils import get_config_file

    fixture = Path('/home/jvwei/datasets/lafan1/dance2_subject1.bvh')
    if not fixture.exists():
        pytest.skip('local LAFAN1 motion is not installed')
    config = json.loads(get_config_file('dr02', 'lafan1_to_dr02_scaler_config.json').read_text())
    config['human_joint_parent_anchors'] = {
        'LeftArm': [-0.02, 0.22315, 0.235],
        'RightArm': [-0.02, -0.22315, 0.235],
    }
    for side in ('Left', 'Right'):
        config['human_joint_segment_scales'].pop(side + 'Arm', None)
    path = tmp_path / 'anchors.json'
    path.write_text(json.dumps(config))
    frames = [1417, 1427, 1538, 3682, 4020, 4046, 4190, 4994]
    with wp.ScopedDevice('cpu'):
        skeleton, animation = load_lafan1_bvh(fixture)
        short = AnimationBuffer(skeleton, len(frames), animation.sample_rate,
                                animation.local_transforms[frames].copy())
        scaler = HumanToRobotScaler(skeleton, path)
        transform = wp.transform(wp.vec3(2., -1., 0.5), wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), 0.7))
        effectors = scaler.compute_effectors_from_buffer(short, True, transform)
        names = scaler.effector_names()
        for i, frame in enumerate(frames):
            human = np.asarray(skeleton.compute_global_transforms(animation.get_local_transforms(frame), transform))
            instance = SkeletonInstance(skeleton, [0, 0, 0], transform)
            instance.set_local_transforms(animation.get_local_transforms(frame))
            np.testing.assert_allclose(scaler.compute_effectors_from_skeleton(instance, True), effectors[i], atol=1e-6)
            chest = effectors[i, names.index('Spine2')]
            for side in ('Left', 'Right'):
                expected = chest[:3] + Rotation.from_quat(chest[3:]).apply(config['human_joint_parent_anchors'][side + 'Arm'])
                np.testing.assert_allclose(effectors[i, names.index(side + 'Arm'), :3], expected, atol=1e-6)
                for parent, child in (('Arm', 'ForeArm'), ('ForeArm', 'Hand')):
                    ratio = config['human_joint_segment_scales'][side + child]
                    expected = (human[skeleton.joint_index(side + child), :3] - human[skeleton.joint_index(side + parent), :3]) * ratio
                    actual = effectors[i, names.index(side + child), :3] - effectors[i, names.index(side + parent), :3]
                    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize('anchors,scales', [
    ({'UnknownJoint': [0., 0., 0.]}, {}),
    ({'Hips': [0., 0., 0.]}, {}),
    ({'LeftArm': [0., float('nan'), 0.]}, {}),
    ({'LeftArm': [0., 0.]}, {}),
    ({'LeftArm': [0., 0., 0.]}, {'LeftArm': 1.15}),
])
def test_parent_anchors_reject_invalid_configuration(tmp_path, anchors, scales):
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    from soma_retargeter.io.utils import get_config_file

    config = json.loads(get_config_file('dr02', 'lafan1_to_dr02_scaler_config.json').read_text())
    config['human_joint_parent_anchors'] = anchors
    config['human_joint_segment_scales'] = scales
    path = tmp_path / 'invalid_anchors.json'
    path.write_text(json.dumps(config))
    with wp.ScopedDevice('cpu'):
        skeleton, _ = load_lafan1_bvh('/home/jvwei/datasets/lafan1/walk1_subject1.bvh')
        with pytest.raises(ValueError):
            HumanToRobotScaler(skeleton, path)
