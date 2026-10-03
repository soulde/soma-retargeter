import numpy as np
import pytest

import newton

from soma_retargeter.pipelines.robot_feasibility import evaluate_robot_feasibility


pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")


def test_mujoco_solver_replays_short_closed_chain_step():
    builder = newton.ModelBuilder()
    builder.add_mjcf("tests/fixtures/parallel_ball_closure.xml")
    model = builder.finalize(device="cpu")
    state_in = model.state()
    state_out = model.state()
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        disable_contacts=True,
        iterations=5,
    )

    solver.step(state_in, state_out, model.control(), model.contacts(), 1.0 / 240.0)

    q = state_out.joint_q.numpy().copy()
    assert np.isfinite(q).all()
    metrics = evaluate_robot_feasibility(model, q)
    assert metrics["loop_closure_error"][0] < 1e-4
