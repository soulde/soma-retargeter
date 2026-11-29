from pathlib import Path

import mujoco
import numpy as np
import pytest

from soma_retargeter.pipelines.closed_chain_ik import ConstrainedKinematics


def test_closed_chain_scaler_offsets_reach_targets_without_moving_root_or_rotations():
    import warp as wp
    from soma_retargeter.io.bvh import load_bvh
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    from soma_retargeter.robotics.robot_registry import register_robots_path
    from soma_retargeter.pipelines import utils
    from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source

    package = Path(__file__).parents[2] / "soma-parallel"
    if not package.exists():
        pytest.skip("local parallel asset package unavailable")
    with wp.ScopedDevice("cpu"):
        register_robots_path(str(package))
        skeleton, motion = load_bvh(str(Path(__file__).parents[1] / "soma_retargeter/assets/soma/soma_zero_frame0.bvh"))
        original = HumanToRobotScaler(skeleton, package / "soma_parallel/configs/parallel/soma_to_parallel_scaler_config.json")
        config = utils.get_retargeter_config("soma", "parallel_closed_chain_16dof")
        selected = HumanToRobotScaler(skeleton, package / "soma_parallel/configs" / config["human_robot_scaler_config"])
        original.human_scale_ratio = selected.human_scale_ratio
        transform = get_view_transform_for_source("soma", "Mujoco")
        before = original.compute_effectors_from_buffer(motion, True, transform)
        after = selected.compute_effectors_from_buffer(motion, True, transform)
        expected = np.zeros_like(before)
        for name, shift in [("LeftLeg", .04511049225389838), ("RightLeg", .04511049225389838),
                            ("LeftShin", .0024773298027264967), ("RightShin", .0024773298027264967),
                            ("LeftFoot", -.05660048463051632), ("RightFoot", -.05660048463051632),
                            ("LeftToeBase", -.06183889995319086), ("RightToeBase", -.06183889995319086)]:
            expected[:, selected.mapped_joints.index(name), 2] = shift
        from scipy.spatial.transform import Rotation
        for name in ["LeftFoot", "RightFoot"]:
            index = selected.mapped_joints.index(name)
            expected[:, index, :3] += Rotation.from_quat(before[:, index, 3:7]).apply([.04, 0., 0.])
        np.testing.assert_allclose(after-before, expected, atol=1e-7)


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


def test_bound_aware_step_coordinates_motors_at_passive_limit():
    # The passive angle equals a+b. At its upper limit, increasing a must
    # decrease b, rather than generating a step that closure must reject.
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
      <worldbody><body><joint name="a" axis="0 0 1" range="-1 1"/><geom size=".1"/>
      <body><joint name="b" axis="0 0 1" range="-1 1"/><geom size=".1"/>
      <site name="drive" pos="1 0 0"/></body></body>
      <body><joint name="p" axis="0 0 1" range="-.1 .1"/><geom size=".1"/>
      <site name="follower" pos="1 0 0"/></body></worldbody>
      <equality><connect site1="drive" site2="follower"/></equality></mujoco>''')
    kin = ConstrainedKinematics(model, ["a", "b"])
    q = kin.close(np.array([.2, -.1, .1]))
    kin.forward(q)
    projection = kin.projection()
    step = kin.bounded_step(q, np.eye(2), np.array([-.15, 0.]), projection)
    np.testing.assert_allclose(step, [.075, -.075], atol=1e-7)
    candidate = q.copy()
    mujoco.mj_integratePos(model, candidate, projection @ step, 1.)
    candidate = kin.close(candidate)
    assert candidate[0] > q[0] + .07
    assert candidate[2] <= .1 + 1e-9


def test_bound_aware_step_preserves_interior_lm_direction(tmp_path):
    kin = mechanism(tmp_path)
    q = kin.close(kin.model.qpos0.copy())
    kin.forward(q)
    step = kin.bounded_step(q, np.array([[2.]]), np.array([-.2]), kin.projection())
    np.testing.assert_allclose(step, [.1], atol=1e-12)


def test_projected_step_repairs_tolerated_closure_error_at_passive_limit(tmp_path):
    kin = mechanism(tmp_path)
    kin.tolerance = 1e-6
    kin.model.jnt_range[1] = [-.1, .1]
    q = kin.close(np.array([.1000008, .1]))
    kin.forward(q)
    projection = kin.projection()
    # The accepted warm state has nonzero connect error. Merely demanding
    # dp=da leaves no room for curvature at the passive limit. The affine
    # correction requires a tiny INWARD motor move, even for an outward goal.
    correction = kin.closure_correction
    step = kin.bounded_step(q, np.eye(1), np.array([-.1]), projection, correction)
    assert step[0] < -7e-7
    candidate = q.copy()
    mujoco.mj_integratePos(kin.model, candidate, correction+projection @ step, 1.)
    candidate = kin.close(candidate)
    np.testing.assert_allclose(kin.limit(candidate), candidate, atol=1e-10)
    assert np.max(np.abs(kin.constraint_error())) < 1e-9


def test_bound_aware_step_respects_ball_cone_boundary():
    from scipy.spatial.transform import Rotation
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
      <worldbody><body><joint name="motor" range="-1 1"/><geom size=".1"/>
      <body><joint name="ball" type="ball" range="0 .4"/><geom size=".1"/>
      </body></body></worldbody></mujoco>''')
    kin = ConstrainedKinematics(model, ["motor"])
    q = model.qpos0.copy()
    q[1:] = Rotation.from_rotvec([.4, 0., 0.]).as_quat()[[3, 0, 1, 2]]
    projection = np.array([[1.], [1.], [0.], [0.]])
    outward = kin.bounded_step(q, np.eye(1), np.array([-.1]), projection)
    inward = kin.bounded_step(q, np.eye(1), np.array([.1]), projection)
    assert outward[0] <= 1e-9
    np.testing.assert_allclose(inward, [-.1], atol=1e-12)


@pytest.mark.parametrize("start_body,end_body,joint,minimum_response", [
    ("left_knee_link", "left_ankle_roll_link", "left_knee_joint", .25),
    ("left_hip_roll_link", "left_knee_link", "left_hip_yaw_joint", .01),
])
def test_shin_direction_point_responds_to_knee_and_matches_finite_difference(start_body, end_body, joint, minimum_response):
    import newton
    import warp as wp
    from soma_retargeter.pipelines.closed_chain_ik import ProjectedIKSolver
    xml = Path(__file__).parents[2] / "soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml"
    if not xml.exists():
        pytest.skip("parallel asset package unavailable")
    active = [f"{side}_{name}_joint" for side in ["left", "right"] for name in
              ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_rocker_a", "ankle_rocker_b"]]
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder(); builder.add_mjcf(str(xml))
        model = builder.finalize(device="cpu")
        labels = [n.rsplit("/", 1)[-1] for n in model.body_label]
        positions = [newton.ik.IKObjectivePosition(labels.index(name), wp.vec3(),
            wp.array([[0., 0., 0.]], dtype=wp.vec3), weight=0.)
            for name in [start_body, end_body]]
        solver = ProjectedIKSolver(model, 1, model, positions, [], None, xml,
            {"active_joint_names": active, "tolerance_m": 1e-8,
             "direction_targets": [{"start_body": start_body,
                 "end_body": end_body, "fraction": .5, "weight": 2.}]})
        q = solver.kin.close(solver._to_mujoco(solver.joint_q.numpy()[0]))
        solver.kin.forward(q)
        targets = solver.kin.data.xpos[solver.position_bodies].copy()
        error, jac = solver.residual_jacobian(q, targets, [])
        assert len(error) == 9
        np.testing.assert_allclose(error, 0., atol=1e-7)
        # A direction objective must not duplicate knee-center translation.
        shifted = targets + np.array([.02, -.03, .04])
        np.testing.assert_allclose(solver.residual(q, shifted, [])[-3:], 0., atol=1e-7)
        projection = solver.kin.projection()
        column = solver.kin.controlled.index(int(solver.kin.model.joint(joint).dofadr[0]))
        assert np.linalg.norm(jac[-3:, column]) > minimum_response
        samples = []
        for sign in [-1, 1]:
            sample = q.copy()
            mujoco.mj_integratePos(solver.kin.model, sample, projection[:, column], sign*1e-5)
            samples.append(solver.residual(solver.kin.close(sample), targets, []))
        np.testing.assert_allclose(jac[:, column], (samples[1]-samples[0])/2e-5, atol=3e-4)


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
    ("walk_sideway_left_loop_004__A026.bvh", 0, 600),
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
        if motion == "walk_forward_normal_004__A417.bvh" and start == 0 and frames > 916:
            knee = np.rad2deg(rows[:, starts[names.index("left_knee_joint")]])
            # The support knee at 7.633s previously stayed on the -4.985deg
            # extension stop despite a visibly bent human target.
            assert 3. < knee[916] < 25.
            assert np.max(np.abs(np.diff(knee))) < 6.
        if motion == "walk_sideway_left_loop_004__A026.bvh" and start == 0:
            knee = np.rad2deg(rows[:, starts[names.index("right_knee_joint")]])
            # Shin-only tracking previously stalled at a passive limit and
            # jumped about 25 degrees around frame 372.
            assert np.max(np.abs(np.diff(knee))) < 8.


def test_passive_ankle_limit_does_not_stall_then_jump_in_walk():
    import warp as wp
    from soma_retargeter.io.bvh import load_bvh
    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.robotics.robot_registry import register_robots_path
    from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
    from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source

    package = Path(__file__).parents[2] / "soma-parallel"
    source_path = Path("/home/jvwei/datasets/soma_uniform/walk/walk_forward_normal_004__A417.bvh")
    if not package.exists() or not source_path.exists():
        pytest.skip("local parallel assets/BVH fixture unavailable")
    with wp.ScopedDevice("cpu"):
        register_robots_path(str(package))
        skeleton, source = load_bvh(str(source_path))
        clip = AnimationBuffer(skeleton, 35, source.sample_rate, source.local_transforms[910:945].copy())
        pipeline = SomaRetargetingPipeline(skeleton, "soma", "parallel_closed_chain_16dof")
        pipeline.add_input_motions([clip], [get_view_transform_for_source("soma", "Mujoco")], True)
        rows = np.asarray(pipeline.execute()[0].data)
        names = [name.rsplit("/", 1)[-1] for name in pipeline.ik_model.joint_label]
        starts = pipeline.ik_model.joint_q_start.numpy()
        hip = np.rad2deg(rows[:, starts[names.index("right_hip_pitch_joint")]])
        # Previously 926->927 jumped 21.63 degrees after closure rejections.
        assert np.max(np.abs(np.diff(hip))) < 6.
