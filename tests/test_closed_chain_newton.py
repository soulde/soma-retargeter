import numpy as np
import pytest

from soma_retargeter.assets.closed_chain_newton import (
    infer_input_fps,
    iterate_constraint_steps,
    resolve_joint_coordinate_indices,
    validate_closed_chain_csv_joint_names,
    newton_q_to_mujoco_qpos_segment,
)


def test_constraint_steps_reapply_fixed_joint_targets_and_keep_solver_state():
    state = [0.0, 0.0, 0.0]
    events = []

    def set_targets():
        state[0:2] = [1.25, -0.5]
        events.append(("set", tuple(state)))

    def step():
        state[0] += 0.1  # A dynamics step would drift a prescribed coordinate.
        state[2] += 0.2  # The passive closure coordinate is solver-owned.
        events.append(("step", tuple(state)))

    def residual():
        return abs(state[2] - 0.6)

    result = iterate_constraint_steps(set_targets, step, residual, max_iterations=8, tolerance=1e-6)

    assert result.converged
    assert result.iterations == 3
    assert abs(result.residual) < 1e-12
    assert state[:2] == [1.35, -0.5]
    assert abs(state[2] - 0.6) < 1e-12
    assert [event[0] for event in events] == ["set", "step"] * 3


def test_constraint_steps_reports_nonconvergence_at_iteration_limit():
    passive = 0
    result = iterate_constraint_steps(
        lambda: None,
        lambda: None,
        lambda: 0.25 + passive,
        max_iterations=2,
        tolerance=1e-3,
    )

    assert not result.converged
    assert result.iterations == 2
    assert result.residual == 0.25


def test_csv_joint_order_is_mapped_by_name_to_newton_coordinates():
    labels = ["robot/root", "robot/left_knee_joint", "robot/left_hip_pitch_joint"]
    starts = np.array([0, 7, 8, 9])

    indices = resolve_joint_coordinate_indices(
        labels,
        starts,
        ["left_hip_pitch_joint", "left_knee_joint"],
    )

    np.testing.assert_array_equal(indices, [8, 7])


def test_csv_joint_order_rejects_coordinates_missing_from_model():
    with pytest.raises(ValueError, match="right_knee_joint"):
        resolve_joint_coordinate_indices(
            ["robot/root", "robot/left_knee_joint"],
            np.array([0, 7, 8]),
            ["right_knee_joint"],
        )


def test_closed_chain_csv_accepts_twelve_active_commands_not_passive_coordinates():
    names = [f"active_joint_{i}" for i in range(12)]
    validate_closed_chain_csv_joint_names(names)

    with pytest.raises(ValueError, match="Expected 12 active"):
        validate_closed_chain_csv_joint_names(names + ["passive_joint"])


@pytest.mark.parametrize(
    ("joint_type", "values", "expected"),
    [
        ("free", [1, 2, 3, 0.1, 0.2, 0.3, 0.9], [1, 2, 3, 0.9, 0.1, 0.2, 0.3]),
        ("ball", [0.1, 0.2, 0.3, 0.9], [0.9, 0.1, 0.2, 0.3]),
    ],
)
def test_newton_quaternions_are_reordered_for_mujoco_qpos(joint_type, values, expected):
    np.testing.assert_allclose(
        newton_q_to_mujoco_qpos_segment(np.asarray(values), joint_type), expected
    )


def test_input_fps_is_inferred_from_filename_or_uses_documented_default():
    assert infer_input_fps("walk_59.94hz.csv") == 59.94
    assert infer_input_fps("walk.csv") == 30.0
