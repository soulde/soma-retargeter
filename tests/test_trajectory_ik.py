import newton
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from soma_retargeter.pipelines.robot_feasibility import ClosedChainProjector
from soma_retargeter.pipelines.trajectory_ik import (
    TrajectoryIKOptimizer,
    compute_temporal_metrics,
)


def _model():
    builder = newton.ModelBuilder()
    builder.add_mjcf("tests/fixtures/parallel_ball_closure.xml")
    return builder.finalize(device="cpu")


def test_temporal_refinement_reduces_scalar_jump_and_keeps_all_frames():
    source_model = _model()
    closed_model = _model()
    projector = ClosedChainProjector(source_model, closed_model, iterations=48)
    hinge = next(i for i, label in enumerate(source_model.joint_label) if label.endswith("/base_hinge"))
    q_index = int(source_model.joint_q_start.numpy()[hinge])
    seed = source_model.joint_q.numpy().copy()
    sequence = np.repeat(seed[None, :], 3, axis=0)
    sequence[:, q_index] = [0.0, 0.5, 0.0]
    times = np.array([0.0, 0.1, 0.2])

    before = compute_temporal_metrics(source_model, sequence, times)["max_scalar_speed"]
    result = TrajectoryIKOptimizer(
        projector, sweeps=2, velocity_weight=0.05, acceleration_weight=0.0001
    ).solve(None, None, sequence, times)
    after = result.temporal_metrics["max_scalar_speed"]

    assert result.joint_q.shape == sequence.shape
    assert result.closed_joint_q.shape[0] == len(sequence)
    assert result.sweep_count == 2
    assert np.max(after) < np.max(before)
    assert all(metric["projection_success"][0] for metric in result.frame_metrics)


def test_quaternion_sign_equivalence_has_zero_angular_velocity():
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 3, axis=0)
    ball_joint = next(i for i, kind in enumerate(model.joint_type.numpy())
                      if int(kind) == int(newton.JointType.BALL))
    start = int(model.joint_q_start.numpy()[ball_joint])
    q = Rotation.from_rotvec([0.3, -0.2, 0.1]).as_quat()
    sequence[:, start:start + 4] = [q, -q, q]

    metrics = compute_temporal_metrics(model, sequence, [0.0, 0.3, 1.0])

    np.testing.assert_allclose(metrics["ball_angular_velocity"][:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(metrics["ball_angular_acceleration"][:, 0], 0.0, atol=1e-12)


def test_nonuniform_sample_times_are_used_for_velocity_and_acceleration():
    model = _model()
    hinge = next(i for i, label in enumerate(model.joint_label) if label.endswith("/base_hinge"))
    q_index = int(model.joint_q_start.numpy()[hinge])
    sequence = np.repeat(model.joint_q.numpy()[None, :], 3, axis=0)
    sequence[:, q_index] = [0.0, 2.0, 3.0]

    metrics = compute_temporal_metrics(model, sequence, [0.0, 2.0, 3.0])
    scalar_idx = int(np.where(metrics["scalar_joint_indices"] == q_index)[0][0])

    np.testing.assert_allclose(metrics["scalar_velocity"][:, scalar_idx], [1.0, 1.0])
    np.testing.assert_allclose(metrics["scalar_acceleration"][:, scalar_idx], [0.0])


def test_temporal_metrics_reject_repeated_timestamps():
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 2, axis=0)

    with pytest.raises(ValueError, match="strictly increasing"):
        compute_temporal_metrics(model, sequence, [0.0, 0.0])
