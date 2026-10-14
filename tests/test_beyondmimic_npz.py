import numpy as np

from soma_retargeter.assets.beyondmimic_npz import (
    finite_difference,
    resample_motion,
    save_npz,
)
from soma_retargeter.utils.frame_sampling import split_frame_phases


def test_resample_motion_preserves_endpoints_and_interpolates_dofs():
    frames = np.array(
        [[0, 0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1, 2]],
        dtype=np.float32,
    )
    sampled = resample_motion(frames, input_fps=1.0, output_fps=2.0)
    np.testing.assert_allclose(sampled[:, 0], [0, 0.5, 1.0])
    np.testing.assert_allclose(sampled[:, -1], [0, 1, 2])
    assert sampled.shape == (3, 8)


def test_resample_motion_interpolates_newton_xyzw_quaternions():
    quarter_turn_z_xyzw = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    frames = np.array(
        [[0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, *quarter_turn_z_xyzw, 0]],
        dtype=np.float32,
    )
    sampled = resample_motion(frames, input_fps=1.0, output_fps=2.0)
    half_angle = np.pi / 8
    np.testing.assert_allclose(
        sampled[1, 3:7], [0, 0, np.sin(half_angle), np.cos(half_angle)], atol=1e-6
    )


def test_finite_difference_uses_seconds():
    values = np.array([[0.0], [2.0], [4.0]], dtype=np.float32)
    np.testing.assert_allclose(finite_difference(values, fps=2.0)[:, 0], 4.0)


def test_save_npz_writes_legacy_quaternion_key_in_wxyz_order(tmp_path):
    xyzw = np.array([[[0.1, 0.2, 0.3, 0.9]]], dtype=np.float32)
    output = tmp_path / "motion.npz"
    save_npz(
        output, fps=30, joint_pos=np.zeros((1, 0)), joint_vel=np.zeros((1, 0)),
        body_pos_w=np.zeros((1, 1, 3)), body_quat_xyzw=xyzw,
        body_lin_vel_w=np.zeros((1, 1, 3)), body_ang_vel_w=np.zeros((1, 1, 3)),
        out_beyondmimic=True,
    )
    with np.load(output) as data:
        assert "body_quat_w" in data
        np.testing.assert_allclose(data["body_quat_w"], [[[0.9, 0.1, 0.2, 0.3]]])


def test_split_frame_phases_handles_non_divisible_frame_count():
    frames = np.arange(20, dtype=np.float32).reshape(10, 2)
    phases = split_frame_phases(frames, stride=4)
    assert [phase.shape[0] for phase in phases] == [3, 3, 2, 2]
    np.testing.assert_array_equal(phases[0][:, 0], [0, 8, 16])
    np.testing.assert_array_equal(phases[1][:, 0], [2, 10, 18])
