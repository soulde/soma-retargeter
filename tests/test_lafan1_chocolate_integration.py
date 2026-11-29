import os

import numpy as np
import newton
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from app.csv_to_npz import convert_csv_to_npz
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.assets import csv as csv_utils
from soma_retargeter.assets.lafan1 import load_lafan1_bvh
from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline


DATA_ROOT = "/home/jvwei/datasets/lafan1"
MOTIONS = (
    "walk1_subject1.bvh",
    "run1_subject2.bvh",
    "dance1_subject1.bvh",
)


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_ROOT, "dance1_subject1.bvh")),
    reason="LAFAN1 sample unavailable",
)
def test_dance_standing_frame_keeps_robot_upright_and_limbs_separate():
    skeleton, source = load_lafan1_bvh(
        os.path.join(DATA_ROOT, "dance1_subject1.bvh"))
    short = AnimationBuffer(
        skeleton, 3, source.sample_rate, source.local_transforms[:3].copy())
    pipeline = NewtonPipeline(skeleton, "lafan1", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    output = pipeline.execute()[0]
    qpos = np.asarray(output.data[0], dtype=np.float32)

    root_up = Rotation.from_quat(qpos[3:7]).apply([0, 0, 1])
    assert root_up[2] > 0.9

    model = pipeline.ik_model
    wp.copy(model.joint_q, wp.array(qpos, dtype=wp.float32))
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    body_names = [label.rsplit("/", 1)[-1] for label in model.body_label]
    position = lambda name: body_q[body_names.index(name), :3]
    assert position("torso_link")[2] > position("pelvis")[2] + 0.2
    assert position("left_ankle_roll_link")[0] > position("right_ankle_roll_link")[0] + 0.2
    assert position("left_wrist_link")[0] > position("right_wrist_link")[0] + 0.2
    for side in ("left", "right"):
        shoulder = position(f"{side}_shoulder_pitch_link")
        wrist = position(f"{side}_wrist_link")
        assert np.linalg.norm(wrist - shoulder) > 0.25


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_ROOT, "walk1_subject1.bvh")),
    reason="LAFAN1 sample unavailable",
)
def test_walk_arm_joints_do_not_flip_between_neighboring_frames():
    skeleton, source = load_lafan1_bvh(
        os.path.join(DATA_ROOT, "walk1_subject1.bvh"))
    short = AnimationBuffer(
        skeleton, 110, source.sample_rate, source.local_transforms[:110].copy())
    pipeline = NewtonPipeline(skeleton, "lafan1", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    qpos = np.stack(pipeline.execute()[0].data).astype(np.float32)
    arm_steps = np.abs(np.diff(qpos[:, 22:30], axis=0))
    assert np.max(arm_steps) < np.deg2rad(45.0)


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_ROOT, "dance1_subject2.bvh")),
    reason="LAFAN1 sample unavailable",
)
def test_dance_arm_joints_do_not_flip_between_neighboring_frames():
    skeleton, source = load_lafan1_bvh(
        os.path.join(DATA_ROOT, "dance1_subject2.bvh"))
    short = AnimationBuffer(
        skeleton, 600, source.sample_rate, source.local_transforms[:600].copy())
    pipeline = NewtonPipeline(skeleton, "lafan1", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    qpos = np.stack(pipeline.execute()[0].data).astype(np.float32)
    arm_steps = np.abs(np.diff(qpos[:, 22:30], axis=0))
    assert np.max(arm_steps) < np.deg2rad(45.0)


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_ROOT, "walk1_subject1.bvh")),
    reason="LAFAN1 sample unavailable",
)
def test_walk_robot_foot_soles_stay_above_ground():
    skeleton, source = load_lafan1_bvh(
        os.path.join(DATA_ROOT, "walk1_subject1.bvh"))
    short = AnimationBuffer(
        skeleton, 210, source.sample_rate, source.local_transforms[:210].copy())
    pipeline = NewtonPipeline(skeleton, "lafan1", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    qpos = np.stack(pipeline.execute()[0].data).astype(np.float32)
    model = pipeline.ik_model
    body_names = [label.rsplit("/", 1)[-1] for label in model.body_label]
    support_points = ([x, y, -0.059] for x in (-0.06, 0.10) for y in (-0.04, 0.04))
    support_points = list(support_points)
    for frame in (180, 200):
        wp.copy(model.joint_q, wp.array(qpos[frame], dtype=wp.float32))
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        body_q = state.body_q.numpy()
        for side in ("left", "right"):
            ankle = body_q[body_names.index(f"{side}_ankle_roll_link")]
            lowest = min(
                Rotation.from_quat(ankle[3:7]).apply(point)[2] + ankle[2]
                for point in support_points
            )
            assert lowest >= -0.002


@pytest.mark.parametrize("filename", MOTIONS)
def test_lafan1_chocolate_short_clip_retargets_and_exports(filename, tmp_path):
    path = os.path.join(DATA_ROOT, filename)
    if not os.path.exists(path):
        pytest.skip(f"missing local LAFAN1 fixture: {path}")

    skeleton, source = load_lafan1_bvh(path)
    start = min(100, max(0, source.num_frames - 12))
    frame_count = min(12, source.num_frames - start)
    short = AnimationBuffer(
        skeleton,
        frame_count,
        source.sample_rate,
        source.local_transforms[start:start + frame_count].copy(),
    )

    pipeline = NewtonPipeline(skeleton, "lafan1", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    assert np.max(np.std(pipeline.input_targets[0][:, :, :3], axis=0)) > 1e-4
    output = pipeline.execute()[0]
    qpos = np.stack(output.data).astype(np.float32)

    assert qpos.shape == (frame_count, 7 + 23)
    assert output.sample_rate == pytest.approx(source.sample_rate)
    assert np.isfinite(qpos).all()
    assert np.all((qpos[:, 2] > 0.3) & (qpos[:, 2] < 1.5))
    lower = pipeline.ik_model.joint_limit_lower.numpy()[6:]
    upper = pipeline.ik_model.joint_limit_upper.numpy()[6:]
    assert np.all(qpos[:, 7:] >= lower - 1e-5)
    assert np.all(qpos[:, 7:] <= upper + 1e-5)
    if wp.get_device().is_cuda:
        assert np.max(np.std(qpos[:, 7:], axis=0)) > 1e-4
    # The source legs must remain independently constrained rather than being
    # accidentally mirrored onto the same Chocolate coordinates.
    assert not np.allclose(qpos[:, 10:16], qpos[:, 16:22], atol=1e-5)

    csv_path = tmp_path / f"{filename[:-4]}.csv"
    npz_path = tmp_path / f"{filename[:-4]}.npz"
    csv_utils.save_csv(
        csv_path, output, csv_utils.get_csv_config_for_target("chocolate"))
    convert_csv_to_npz(
        csv_path, npz_path, "chocolate",
        input_fps=source.sample_rate, output_fps=50.0,
    )

    with np.load(npz_path) as exported:
        expected_frames = round((frame_count - 1) / source.sample_rate * 50.0) + 1
        assert float(exported["fps"]) == 50.0
        assert exported["joint_pos"].shape == (expected_frames, 23)
        for field in (
            "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w",
        ):
            assert np.isfinite(exported[field]).all()
