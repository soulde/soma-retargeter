from pathlib import Path

import mujoco
import numpy as np
import pytest

from soma_retargeter.pipelines.closed_chain_ik import ConstrainedKinematics


def test_mujoco_closed_chain_steps_keep_ball_joints_inside_angle_limits():
    from scipy.spatial.transform import Rotation

    from soma_retargeter.assets.closed_chain_newton import step_mujoco_closed_chain_frame
    xml = Path(__file__).parents[2] / "soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
    if not xml.exists():
        pytest.skip("parallel asset package is not available")
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    ball_names = ["left_ankle_rod_a_joint", "left_ankle_rod_b_joint",
                  "right_ankle_rod_a_joint", "right_ankle_rod_b_joint"]
    for name in ball_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        start = int(model.jnt_qposadr[joint_id])
        data.qpos[start:start + 4] = Rotation.from_rotvec([np.pi / 2, 0, 0]).as_quat()[[3, 0, 1, 2]]
    site_pairs = []
    for equality_id in range(model.neq):
        if model.eq_type[equality_id] == mujoco.mjtEq.mjEQ_CONNECT:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_id)
            site_pairs.append((
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_a_site"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_b_site"),
            ))
    root_id = int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
    fixed_qpos = list(range(int(model.jnt_qposadr[root_id]), int(model.jnt_qposadr[root_id]) + 7))
    fixed_dofs = list(range(int(model.jnt_dofadr[root_id]), int(model.jnt_dofadr[root_id]) + 6))
    active = [f"{side}_{name}_joint" for side in ["left", "right"] for name in
              ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_rocker_a", "ankle_rocker_b"]]
    for name in active:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        fixed_qpos.append(int(model.jnt_qposadr[jid]))
        fixed_dofs.append(int(model.jnt_dofadr[jid]))
    mj_model = model
    mj_model.opt.gravity[:] = 0
    mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    mj_model.opt.timestep = .001

    result = step_mujoco_closed_chain_frame(
        mj_model, data, np.asarray(fixed_qpos), np.asarray(fixed_dofs),
        data.qpos[np.asarray(fixed_qpos)].copy(), site_pairs,
        limited_ball_joints=[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ball_names],
        max_iterations=1000, tolerance=1e-4,
    )
    assert result.converged
    for name in ball_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        start = int(model.jnt_qposadr[joint_id])
        ball_angle = Rotation.from_quat(data.qpos[start:start + 4][[1, 2, 3, 0]]).magnitude()
        assert ball_angle <= model.jnt_range[joint_id, 1] + 1e-7


def mechanism(tmp_path, *, closed=True):
    path = tmp_path / "mechanism.xml"
    path.write_text('''<mujoco><compiler angle="radian"/><worldbody>
    <body name="motor"><joint name="motor" axis="0 0 1" range="-1 1"/>
      <geom type="sphere" size=".1"/><site name="drive" pos="1 0 0"/></body>
    <body name="foot"><joint name="passive" axis="0 0 1" range="-1 1"/>
      <geom type="sphere" size=".1"/><site name="follower" pos="1 0 0"/></body>
    </worldbody>''' + ('<equality><connect site1="drive" site2="follower"/></equality>' if closed else '') + '</mujoco>')
    return ConstrainedKinematics(mujoco.MjModel.from_xml_path(str(path)), ["motor"])


def test_motor_moves_passive_foot_and_projected_jacobian_matches_reclosed_difference(tmp_path):
    kin = mechanism(tmp_path)
    q = kin.model.qpos0.copy()
    q[0] = .3
    q = kin.close(q)
    assert q[0] == pytest.approx(.3)
    assert q[1] == pytest.approx(.3, abs=1e-7)
    kin.forward(q)
    point = np.array([.8, 0, 0])
    jac, _ = kin.body_jacobian(kin.model.body("foot").id, point)
    projection = kin.projection()
    np.testing.assert_allclose(kin.constraint_jacobian() @ projection, 0, atol=1e-8)
    expected = jac @ projection
    eps = 1e-5
    positions = []
    for sign in [-1, 1]:
        perturbed = q.copy()
        perturbed[0] += sign * eps
        kin.forward(kin.close(perturbed))
        positions.append(kin.body_point(kin.model.body("foot").id, point))
    np.testing.assert_allclose(expected[:, 0], (positions[1]-positions[0])/(2*eps), atol=1e-5)
    assert np.linalg.norm(expected) > .5


def test_serial_without_constraints_degenerates_to_selected_tree_columns(tmp_path):
    kin = mechanism(tmp_path, closed=False)
    q = kin.close(kin.model.qpos0.copy())
    kin.forward(q)
    jac, _ = kin.body_jacobian(kin.model.body("motor").id, np.array([1., 0, 0]))
    np.testing.assert_array_equal(kin.projection(), [[1.], [0.]])
    np.testing.assert_allclose(jac @ kin.projection(), jac[:, :1])


def test_limits_preserve_input_and_apply_live_scalar_and_ball_ranges():
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
      <worldbody><body><joint name="motor" range="-.5 .5"/>
      <geom size=".1"/><body><joint name="ball" type="ball" range="0 .4"/>
      <geom size=".1"/></body></body></worldbody></mujoco>''')
    kin = ConstrainedKinematics(model, ["motor"])
    for angle in [0., .2, .4, .9, 3.141592653589793]:
        for sign in [-1., 1.]:
            q = model.qpos0.copy()
            q[0] = .8
            q[1:] = sign * Rotation.from_rotvec([angle, 0., 0.]).as_quat()[[3, 0, 1, 2]]
            original = q.copy()
            result = kin.limit(q)
            np.testing.assert_array_equal(q, original)
            assert result[0] == .5
            rotation = Rotation.from_quat(result[1:][[1, 2, 3, 0]])
            np.testing.assert_allclose(rotation.as_rotvec(), [min(angle, .4), 0., 0.], atol=1e-14)
            if angle <= .4:
                np.testing.assert_array_equal(result[1:], q[1:])
    model.jnt_range[0] = [-.1, .1]
    model.jnt_range[1, 1] = .1
    result = kin.limit(q)
    assert result[0] == .1
    assert Rotation.from_quat(result[1:][[1, 2, 3, 0]]).magnitude() == pytest.approx(.1)


def test_infeasible_passive_limit_is_reported_instead_of_exporting_bad_closure(tmp_path):
    kin = mechanism(tmp_path)
    kin.model.jnt_range[1] = [-.1, .1]
    q = kin.model.qpos0.copy()
    q[0] = .5
    with pytest.raises(ValueError, match="closure"):
        kin.close(q)


def test_float32_motor_rounding_at_passive_limit_survives_frame_state_transfer(tmp_path):
    kin = mechanism(tmp_path)
    # A float64 solution on the passive limit becomes a slightly infeasible
    # prescribed motor coordinate after the Newton float32 state round-trip.
    kin.model.jnt_range[1] = [-1., .3]
    row = np.asarray([.3, .3], dtype=np.float32).astype(float)
    with pytest.raises(ValueError, match="closure"):
        kin.close(row)
    kin.tolerance = 1e-6
    closed = kin.close(row)
    assert closed[0] == row[0]
    assert closed[1] <= .3
    kin.forward(closed)
    assert np.max(np.abs(kin.constraint_error())) <= kin.tolerance


def test_real_parallel_rockers_affect_foot_with_ball_tangent_coordinates():
    xml = Path(__file__).parents[2] / "soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
    if not xml.exists():
        pytest.skip("parallel asset package is not available")
    active = [f"{side}_{name}_joint" for side in ["left", "right"] for name in
              ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_rocker_a", "ankle_rocker_b"]]
    kin = ConstrainedKinematics(mujoco.MjModel.from_xml_path(str(xml)), active)
    q = kin.close(kin.model.qpos0.copy())
    kin.forward(q)
    body = kin.model.body("left_ankle_roll_link").id
    point = np.array([.09, 0, -.028])
    jac, rot = kin.body_jacobian(body, point)
    projected = np.vstack([jac, rot]) @ kin.projection()
    motor_dof = kin.model.joint("left_ankle_rocker_b_joint").dofadr[0]
    column = kin.controlled.index(int(motor_dof))
    assert np.linalg.norm(projected[:, column]) > .1
    eps = 1e-5
    values=[]
    for sign in [-1, 1]:
        v = np.zeros(kin.model.nv); v[motor_dof] = sign*eps
        sample=q.copy(); mujoco.mj_integratePos(kin.model, sample, v, 1.)
        kin.forward(kin.close(sample))
        values.append(kin.body_point(body, point))
    np.testing.assert_allclose(projected[:3, column], (values[1]-values[0])/(2*eps), atol=3e-4)


def test_real_parallel_closed_chain_ball_rotation_limits_reach_retargeter():
    from scipy.spatial.transform import Rotation

    xml = Path(__file__).parents[2] / "soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
    if not xml.exists():
        pytest.skip("parallel asset package is not available")
    model = mujoco.MjModel.from_xml_path(str(xml))
    ball_names = [
        "left_ankle_rod_a_joint", "left_ankle_rod_b_joint",
        "right_ankle_rod_a_joint", "right_ankle_rod_b_joint",
    ]
    expected_limit = np.pi / 4.0
    for name in ball_names:
        joint = model.joint(name)
        assert model.jnt_limited[joint.id]
        np.testing.assert_allclose(model.jnt_range[joint.id], [0.0, expected_limit], atol=1e-12)

    active = [f"{side}_{name}_joint" for side in ["left", "right"] for name in
              ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_rocker_a", "ankle_rocker_b"]]
    kin = ConstrainedKinematics(model, active)
    assert set(kin.ball_joints) == {model.joint(name).id for name in ball_names}
    q = model.qpos0.copy()
    for name in ball_names:
        joint = model.joint(name)
        start = int(joint.qposadr[0])
        q[start:start + 4] = Rotation.from_rotvec([np.pi / 2.0, 0.0, 0.0]).as_quat()[[3, 0, 1, 2]]
    limited = kin.limit(q)
    for name in ball_names:
        start = int(model.joint(name).qposadr[0])
        rotation = Rotation.from_quat(limited[start:start + 4][[1, 2, 3, 0]])
        assert rotation.magnitude() == pytest.approx(expected_limit)


def test_adapter_pose_jacobian_and_optimizer_use_constrained_motor_response(monkeypatch):
    import newton
    import warp as wp
    from scipy.spatial.transform import Rotation
    from soma_retargeter.pipelines.closed_chain_ik import ProjectedIKSolver

    xml = Path(__file__).parents[2] / "soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
    if not xml.exists():
        pytest.skip("parallel asset package is not available")
    active = [f"{side}_{name}_joint" for side in ["left", "right"] for name in
              ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_rocker_a", "ankle_rocker_b"]]
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder(); builder.add_mjcf(str(xml))
        model = builder.finalize(device="cpu")
        body = [name.rsplit("/", 1)[-1] for name in model.body_label].index("left_ankle_roll_link")
        pos = newton.ik.IKObjectivePosition(body, wp.vec3(.09, 0, -.028),
                wp.array([[0., 0., 0.]], dtype=wp.vec3), weight=1.)
        rot = newton.ik.IKObjectiveRotation(body, wp.quat_identity(),
                wp.array([[0., 0., 0., 1.]], dtype=wp.vec4), weight=1.)
        solver = ProjectedIKSolver(model, 1, model, [pos], [rot], None, xml,
                                   {"active_joint_names": active, "tolerance_m": 1e-8})
        q = solver.kin.close(solver._to_mujoco(solver.joint_q.numpy()[0]))
        p = [np.array([.1, .05, -.5])]
        r = [Rotation.from_rotvec([.1, -.2, .3]).as_quat()]
        error, jac = solver.residual_jacobian(q, p, r)
        # Line-search evaluation must preserve the exact residual while doing
        # no projection/SVD or body-Jacobian calculations.
        def forbidden(*args, **kwargs):
            raise AssertionError("residual-only evaluation computed a Jacobian")
        with monkeypatch.context() as patch:
            patch.setattr(solver.kin, "projection", forbidden)
            patch.setattr(solver.kin, "body_jacobian", forbidden)
            np.testing.assert_allclose(solver.residual(q, p, r), error, atol=1e-12)
        solver.kin.forward(q)
        projection = solver.kin.projection()
        for column in range(len(solver.kin.controlled)):
            errors = []
            for sign in [-1, 1]:
                sample = q.copy()
                mujoco.mj_integratePos(solver.kin.model, sample, projection[:, column], sign*1e-5)
                sample = solver.kin.close(sample)
                errors.append(solver.residual_jacobian(sample, p, r)[0])
            np.testing.assert_allclose(jac[:, column], (errors[1]-errors[0])/2e-5, atol=3e-4)

        # A reachable goal generated by a motor perturbation must reduce error
        # through independent coordinates, with closed output and unit balls.
        goal = q.copy()
        goal[solver.kin.model.joint("left_ankle_rocker_b_joint").qposadr[0]] = .05
        goal = solver.kin.close(goal)
        solver.kin.forward(goal)
        foot = solver.kin.model.body("left_ankle_roll_link").id
        goal_p = solver.kin.body_point(foot, np.array([.09, 0, -.028]))
        goal_r = Rotation.from_matrix(solver.kin.data.xmat[foot].reshape(3, 3)).as_quat()
        pos.set_target_positions(wp.array([goal_p], dtype=wp.vec3))
        rot.set_target_rotations(wp.array([goal_r], dtype=wp.vec4))
        initial, _ = solver.residual_jacobian(q, [goal_p], [goal_r])
        solver.solve(model.state(), 25)
        result = solver._to_mujoco(solver.joint_q.numpy()[0])
        final, _ = solver.residual_jacobian(result, [goal_p], [goal_r])
        assert np.linalg.norm(final) < np.linalg.norm(initial)*.05
        assert np.max(np.abs(solver.kin.constraint_error())) < 2e-7
        motors = [int(solver.kin.model.joint(name).qposadr[0]) for name in active]
        assert np.linalg.norm(result[motors]-q[motors]) > 1e-3

        # Output is float32, but a zero-iteration warm start must preserve
        # the previous feasible float64 solution, not re-import its rounding.
        solver.solve(model.state(), 0)
        precise = solver.kin.data.qpos.copy()
        solver.solve(model.state(), 0)
        np.testing.assert_array_equal(solver.kin.data.qpos, precise)

        # Explicit external joint edits still invalidate the warm start.
        changed = solver.joint_q.numpy()
        src, _, _ = next(item for item in solver.mapping if item[1] == motors[0])
        changed[0, src] += .001
        wp.copy(solver.joint_q, wp.array(changed, dtype=wp.float32))
        solver.solve(model.state(), 0)
        assert solver.kin.data.qpos[motors[0]] == float(changed[0, src])


@pytest.mark.parametrize("motion,start,frames", [
    ("turn_walk_270_R_003__A237.bvh", 520, 8),
    ("walk_forward_normal_004__A417.bvh", 0, 1000),
])
def test_short_bvh_pipeline_exports_closed_named_state_without_dynamics(motion, start, frames):
    import warp as wp
    from soma_retargeter.io.bvh import load_bvh
    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.robotics.robot_registry import register_robots_path
    from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
    from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source

    package = Path(__file__).parents[2] / "soma-parallel"
    source_path = Path("/home/jvwei/datasets/soma_uniform/walk") / motion
    if not package.exists() or not source_path.exists():
        pytest.skip("local parallel assets/BVH fixture unavailable")
    with wp.ScopedDevice("cpu"):
        register_robots_path(str(package))
        skeleton, source = load_bvh(str(source_path))
        short = AnimationBuffer(skeleton, frames, source.sample_rate, source.local_transforms[start:start+frames].copy())
        pipeline = SomaRetargetingPipeline(skeleton, "soma", "parallel_closed_chain_16dof")
        pipeline.add_input_motions([short], [get_view_transform_for_source("soma", "Mujoco")], True)
        output = pipeline.execute()[0]
        rows = np.asarray(output.data)
        assert rows.shape == (frames, pipeline.ik_model.joint_coord_count)
        assert np.isfinite(rows).all()
        assert not pipeline.post_processing_enabled
        xml = package / "soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
        kin = ConstrainedKinematics(mujoco.MjModel.from_xml_path(str(xml)),
                                   pipeline.closed_chain_ik_config["active_joint_names"])
        names = [name.rsplit("/", 1)[-1] for name in pipeline.ik_model.joint_label]
        starts = pipeline.ik_model.joint_q_start.numpy()
        for row in rows:
            q = kin.model.qpos0.copy()
            for jid in range(kin.model.njnt):
                name = mujoco.mj_id2name(kin.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                index = names.index(name)
                segment = row[starts[index]:starts[index+1]]
                if len(segment) == 7:
                    segment = segment[[0, 1, 2, 6, 3, 4, 5]]
                elif len(segment) == 4:
                    segment = segment[[3, 0, 1, 2]]
                    assert np.linalg.norm(segment) == pytest.approx(1., abs=1e-6)
                dst = kin.model.jnt_qposadr[jid]
                q[dst:dst+len(segment)] = segment
            kin.forward(q)
            assert np.max(np.abs(kin.constraint_error())) <= pipeline.closed_chain_ik_config["tolerance_m"] + 1e-7
            np.testing.assert_allclose(kin.limit(q), q, atol=1e-6)
        assert np.max(np.std(rows[:, 7:], axis=0)) > 1e-4
