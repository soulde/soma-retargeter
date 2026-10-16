import newton
import numpy as np
import pytest
import warp as wp

from soma_retargeter.pipelines.robot_feasibility import (
    ClosedChainProjector,
    IKObjectiveLoopClosure,
    evaluate_robot_feasibility,
)


def _model():
    builder = newton.ModelBuilder()
    builder.add_mjcf("tests/fixtures/parallel_ball_closure.xml")
    return builder.finalize(device="cpu")


def test_loop_closure_objective_discovers_named_connect_rows():
    model = _model()

    objective = IKObjectiveLoopClosure(model, weight=1.0)

    assert objective.loop_labels == ("left_closure", "right_closure")
    assert objective.residual_dim() == 6


def test_newton_objective_kernel_emits_the_measured_loop_residuals():
    model = _model()
    objective = IKObjectiveLoopClosure(model)
    objective.set_batch_layout(objective.residual_dim(), 0, 1)
    objective.bind_device("cpu")
    objective.init_buffers(model, newton.ik.IKJacobianType.ANALYTIC)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = wp.array(state.body_q.numpy()[None, ...], dtype=wp.transform, device="cpu")
    residuals = wp.zeros((1, objective.residual_dim()), dtype=wp.float32, device="cpu")
    problem_idx = wp.zeros(1, dtype=wp.int32, device="cpu")

    objective.compute_residuals(body_q, model.joint_q.reshape((1, -1)), model, residuals, 0, problem_idx)

    np.testing.assert_allclose(residuals.numpy()[0], 0.0, atol=1e-6)

    rod_joint = next(i for i, label in enumerate(model.joint_label) if label.endswith("/left_rod_ball"))
    dof_start = int(model.joint_qd_start.numpy()[rod_joint])
    body_origin = state.body_q.numpy()[int(model.joint_child.numpy()[rod_joint]), :3]
    spatial_np = np.zeros((1, model.joint_dof_count, 6), dtype=np.float32)
    omega = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    spatial_np[0, dof_start, :3] = -np.cross(omega, body_origin)
    spatial_np[0, dof_start, 3:] = omega
    spatial = wp.array(spatial_np, dtype=wp.spatial_vector, device="cpu")
    jacobian = wp.zeros((1, objective.residual_dim(), model.joint_dof_count), dtype=wp.float32, device="cpu")
    objective.compute_jacobian_analytic(
        body_q, model.joint_q.reshape((1, -1)), model, jacobian, spatial, 0
    )
    expected = objective.analytic_jacobian_numpy(state.body_q.numpy(), spatial_np)[0]
    np.testing.assert_allclose(jacobian.numpy()[0], expected, atol=1e-6)


def test_closed_rest_pose_has_zero_loop_residual_and_perturbation_is_reported():
    model = _model()
    q = model.joint_q.numpy().copy()[None, :]

    closed = evaluate_robot_feasibility(model, q)
    assert np.max(closed["loop_closure_error"]) < 1e-6

    left_index = next(i for i, label in enumerate(model.joint_label) if label.endswith("/left_rod_ball"))
    q_start = int(model.joint_q_start.numpy()[left_index])
    q[0, q_start:q_start + 4] = [np.sin(0.2), 0.0, 0.0, np.cos(0.2)]
    opened = evaluate_robot_feasibility(model, q)
    assert opened["loop_closure_error"][0] > 0.01
    assert opened["loop_residuals"].shape == (1, 2, 3)


def test_joint_limit_metrics_map_scalar_dofs_to_coordinates():
    builder = newton.ModelBuilder()
    builder.add_mjcf("tests/fixtures/parallel_ball_closure.xml")
    model = builder.finalize(device="cpu")
    q = model.joint_q.numpy().copy()[None, :]

    hinge = next(i for i, label in enumerate(model.joint_label) if label.endswith("/base_hinge"))
    q[0, int(model.joint_q_start.numpy()[hinge])] = 0.7
    metrics = evaluate_robot_feasibility(model, q, {"base_hinge": (-0.6, 0.6)})

    assert metrics["joint_limit_violation"][0] == pytest.approx(0.2, abs=1e-5)
    assert metrics["actuator_range_violation"][0] == pytest.approx(0.1, abs=1e-5)


def test_loop_point_jacobian_matches_finite_difference():
    model = _model()
    objective = IKObjectiveLoopClosure(model)
    state = model.state()
    zero_qd = wp.zeros(model.joint_dof_count, dtype=wp.float32, device="cpu")
    q0 = model.joint_q.numpy().copy()
    rod_joint = next(i for i, label in enumerate(model.joint_label) if label.endswith("/left_rod_ball"))
    coord_start = int(model.joint_q_start.numpy()[rod_joint])
    dof_start = int(model.joint_qd_start.numpy()[rod_joint])
    epsilon = 1e-3

    def fk(q):
        newton.eval_fk(model, wp.array(q, dtype=wp.float32, device="cpu"), zero_qd, state)
        return state.body_q.numpy().copy()

    body_q = fk(q0)
    body_origin = body_q[int(model.joint_child.numpy()[rod_joint]), :3]
    spatial = np.zeros((1, model.joint_dof_count, 6), dtype=np.float64)
    omega = np.array([1.0, 0.0, 0.0])
    spatial[0, dof_start, :3] = -np.cross(omega, body_origin)
    spatial[0, dof_start, 3:] = omega
    jacobian = objective.analytic_jacobian_numpy(body_q, spatial)[0, :, dof_start]

    q_plus, q_minus = q0.copy(), q0.copy()
    q_plus[coord_start:coord_start + 4] = [np.sin(epsilon / 2), 0, 0, np.cos(epsilon / 2)]
    q_minus[coord_start:coord_start + 4] = [-np.sin(epsilon / 2), 0, 0, np.cos(epsilon / 2)]
    residual_plus = objective.residuals_numpy(fk(q_plus))[0].reshape(-1)
    residual_minus = objective.residuals_numpy(fk(q_minus))[0].reshape(-1)
    numerical = (residual_plus - residual_minus) / (2 * epsilon)
    np.testing.assert_allclose(jacobian, numerical, atol=2e-4, rtol=2e-3)


def test_closed_chain_projection_keeps_source_layout_and_reduces_loop_gap():
    source_model = _model()
    closed_model = _model()
    projector = ClosedChainProjector(
        source_model, closed_model, loop_weight=100.0, coordinate_weight=1.0, iterations=32
    )
    source_q = source_model.joint_q.numpy().copy()
    seed = closed_model.joint_q.numpy().copy()
    left_rod = next(i for i, label in enumerate(closed_model.joint_label) if label.endswith("/left_rod_ball"))
    q_start = int(closed_model.joint_q_start.numpy()[left_rod])
    seed[q_start:q_start + 4] = [np.sin(0.25), 0.0, 0.0, np.cos(0.25)]
    before = evaluate_robot_feasibility(closed_model, seed)["loop_closure_error"][0]

    projected, closed_q, metrics = projector.project(source_q, seed)

    assert projected.shape == source_q.shape
    assert closed_q.shape == seed.shape
    assert metrics["loop_closure_error"][0] < before
