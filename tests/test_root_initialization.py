from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
import newton
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline


def pipeline(enabled=True):
    p = SomaRetargetingPipeline.__new__(SomaRetargetingPipeline)
    p.initialize_root_from_targets = enabled
    p.ik_model = SimpleNamespace(joint_type=wp.array([newton.JointType.FREE], dtype=wp.int32), joint_parent=wp.array([-1], dtype=wp.int32),
        joint_child=wp.array([0], dtype=wp.int32), joint_q_start=wp.array([0], dtype=wp.int32),
        joint_X_p=wp.array([[1, 0, 0, 0, 0, 0, 1]], dtype=wp.transform),
        joint_X_c=wp.array([[0, 2, 0, 0, 0, 0, 1]], dtype=wp.transform))
    p.mapped_body_link_pos_data = [(0, 1)]
    p.mapped_body_link_rot_data = [(0, 1)]
    p.input_targets = [np.array([[[4, 5, 6, 0, 0, 0, 1]]], dtype=np.float32),
                       np.array([[[7, 8, 9, 0, 0, 0, 1]]], dtype=np.float32)]
    return p


def test_root_alignment_is_per_motion_and_preserves_joint_guess():
    with wp.ScopedDevice('cpu'):
        p = pipeline()
        q = wp.array([[0,0,0,0,0,0,1,.3], [0,0,0,0,0,0,1,.7]], dtype=wp.float32)
        p._initialize_root_joint_q(q)
        np.testing.assert_allclose(q.numpy(), [[3,7,6,0,0,0,1,.3], [6,10,9,0,0,0,1,.7]])


def test_disabled_root_alignment_preserves_initial_guess():
    with wp.ScopedDevice('cpu'):
        p = pipeline(False)
        q = wp.array([[0,0,0,0,0,0,1,.3]], dtype=wp.float32)
        before = q.numpy().copy()
        p._initialize_root_joint_q(q)
        np.testing.assert_array_equal(q.numpy(), before)


def test_root_alignment_requires_matching_body_targets():
    with wp.ScopedDevice('cpu'):
        p = pipeline()
        p.mapped_body_link_rot_data = [(1,1)]
        q = wp.zeros((2,8), dtype=wp.float32)
        with pytest.raises(ValueError, match='root'):
            p._initialize_root_joint_q(q)


@pytest.mark.parametrize('quaternion', [[0,0,0,0], [float('nan'),0,0,1]])
def test_root_alignment_rejects_invalid_target_without_mutating_guess(quaternion):
    with wp.ScopedDevice('cpu'):
        p = pipeline()
        p.input_targets[0][0,0,3:] = quaternion
        q = wp.zeros((2,8), dtype=wp.float32)
        before = q.numpy().copy()
        with pytest.raises(ValueError, match='target pose'):
            p._initialize_root_joint_q(q)
        np.testing.assert_array_equal(q.numpy(), before)
