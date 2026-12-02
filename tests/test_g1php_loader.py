import numpy as np
import pytest

from soma_retargeter.assets.g1php import G1PHP_BODY_NAMES, load_g1php_npz


def test_load_g1php_world_poses_as_z_up_skeleton(tmp_path):
    frames = 3
    positions = np.zeros((frames, len(G1PHP_BODY_NAMES), 3), dtype=np.float32)
    positions[:, :, 2] = np.linspace(0.8, 1.4, len(G1PHP_BODY_NAMES))
    positions[:, :, 0] = np.arange(len(G1PHP_BODY_NAMES)) * 0.01
    positions[:, :, 1] = np.arange(len(G1PHP_BODY_NAMES)) * 0.02
    positions[:, 0, 0] += np.arange(frames) * 0.1
    quaternions_wxyz = np.zeros((frames, len(G1PHP_BODY_NAMES), 4), dtype=np.float32)
    quaternions_wxyz[..., 0] = 1.0

    path = tmp_path / "g1php.npz"
    np.savez(
        path,
        fps=np.float32(50.0),
        body_names=np.asarray(G1PHP_BODY_NAMES),
        body_pos_w=positions,
        body_quat_w=quaternions_wxyz,
    )

    skeleton, animation = load_g1php_npz(path)

    assert skeleton.joint_names == [
        "Hips", "Chest", "LeftArm", "LeftForeArm", "LeftHand",
        "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin",
        "LeftFoot", "RightLeg", "RightShin", "RightFoot",
    ]
    assert skeleton.num_joints == len(G1PHP_BODY_NAMES)
    assert list(skeleton.up_axis) == [0.0, 0.0, 1.0]
    assert animation.sample_rate == pytest.approx(50.0)
    for frame in range(frames):
        global_pose = np.asarray(animation.compute_global_transforms(frame))
        np.testing.assert_allclose(global_pose[:, :3], positions[frame], atol=1e-6)


def test_load_g1php_rejects_missing_body(tmp_path):
    body_names = np.asarray(G1PHP_BODY_NAMES[:-1])
    path = tmp_path / "missing_body.npz"
    np.savez(
        path,
        fps=np.float32(50.0),
        body_names=body_names,
        body_pos_w=np.zeros((1, len(body_names), 3), dtype=np.float32),
        body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (1, len(body_names), 1)),
    )

    with pytest.raises(ValueError, match="missing required G1 bodies"):
        load_g1php_npz(path)
