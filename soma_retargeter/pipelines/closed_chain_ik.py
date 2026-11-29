"""Position-level closed-chain IK with tangent-space constraint projection.

MuJoCo supplies analytic tree Jacobians, not dynamics. Only the independent
coordinates are optimized; passive coordinates are solved before each cost
evaluation. No previous-frame penalty is used.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def _pinv(matrix, damping):
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    gains = s / (s*s + damping*damping)
    return (vt.T * gains) @ u.T


class ConstrainedKinematics:
    def __init__(self, model, active_joint_names, *, tolerance=1e-8,
                 closure_iterations=80, damping=1e-8):
        self.model = model
        self.data = mujoco.MjData(model)
        self.tolerance = float(tolerance)
        self.closure_iterations = int(closure_iterations)
        self.damping = float(damping)
        if (not np.isfinite(self.tolerance) or not np.isfinite(self.damping)
                or self.tolerance <= 0 or self.closure_iterations < 1 or self.damping <= 0):
            raise ValueError("closure settings must be positive")
        if len(set(active_joint_names)) != len(active_joint_names):
            raise ValueError("active_joint_names must be unique")
        self.controlled = []
        for jid in range(model.njnt):
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                self.controlled.extend(range(int(model.jnt_dofadr[jid]), int(model.jnt_dofadr[jid])+6))
        for name in active_joint_names:
            joint = model.joint(name)
            if joint.type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                raise ValueError(f"active joint {name} must be scalar")
            self.controlled.append(int(joint.dofadr[0]))
        self.passive = [i for i in range(model.nv) if i not in self.controlled]
        self.site_pairs = []
        for i in range(model.neq):
            if not model.eq_active0[i]:
                continue
            if model.eq_type[i] != mujoco.mjtEq.mjEQ_CONNECT or model.eq_objtype[i] != mujoco.mjtObj.mjOBJ_SITE:
                raise ValueError("projected IK currently requires site-based connect equalities")
            self.site_pairs.append((int(model.eq_obj1id[i]), int(model.eq_obj2id[i])))
        if self.site_pairs and not self.passive:
            raise ValueError("closed-chain IK requires passive coordinates")
        scalar = np.isin(model.jnt_type, [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE])
        self.scalar_joints = np.flatnonzero(model.jnt_limited & scalar)
        self.scalar_qpos = model.jnt_qposadr[self.scalar_joints].copy()
        self.ball_joints = np.flatnonzero(model.jnt_limited & (model.jnt_type == mujoco.mjtJoint.mjJNT_BALL))
        self.ball_qpos = model.jnt_qposadr[self.ball_joints, None] + np.arange(4)

    def forward(self, qpos):
        if not np.isfinite(qpos).all():
            raise ValueError("non-finite joint state")
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def constraint_error(self):
        return np.concatenate([self.data.site_xpos[a]-self.data.site_xpos[b]
                               for a, b in self.site_pairs]) if self.site_pairs else np.zeros(0)

    def constraint_jacobian(self):
        rows = []
        for a, b in self.site_pairs:
            ja, jb = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, ja, None, a)
            mujoco.mj_jacSite(self.model, self.data, jb, None, b)
            rows.append(ja-jb)
        return np.vstack(rows) if rows else np.zeros((0, self.model.nv))

    def limit(self, qpos):
        result = qpos.copy()
        if len(self.scalar_joints):
            bounds = self.model.jnt_range[self.scalar_joints]
            result[self.scalar_qpos] = np.clip(result[self.scalar_qpos], bounds[:, 0], bounds[:, 1])
        if len(self.ball_joints):
            quaternion = result[self.ball_qpos]
            vector = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_rotvec()
            angle = np.linalg.norm(vector, axis=1)
            upper = self.model.jnt_range[self.ball_joints, 1]
            outside = angle > upper
            if np.any(outside):
                limited = Rotation.from_rotvec(vector[outside]*(upper[outside]/angle[outside])[:, None]).as_quat()
                result[self.ball_qpos[outside]] = limited[:, [3, 0, 1, 2]]
        return result

    def close(self, qpos):
        """Solve only passive coordinates, preserving prescribed motor/root state."""
        q = np.asarray(qpos, dtype=float).copy()
        limited = self.limit(q)
        if not np.allclose(limited, q, atol=1e-6, rtol=0):
            raise ValueError("closure input violates scalar joint limits")
        q = limited
        for _ in range(self.closure_iterations):
            self.forward(q)
            error = self.constraint_error()
            if not len(error) or np.max(np.abs(error)) <= self.tolerance:
                return q
            jac = self.constraint_jacobian()[:, self.passive]
            step = -_pinv(jac, self.damping) @ error
            if np.linalg.norm(step) > .3:
                step *= .3/np.linalg.norm(step)
            tangent = np.zeros(self.model.nv)
            tangent[self.passive] = step
            accepted = False
            for scale in (1., .5, .25, .125, .0625, .03125):
                candidate = q.copy()
                mujoco.mj_integratePos(self.model, candidate, tangent, scale)
                candidate = self.limit(candidate)
                self.forward(candidate)
                if np.linalg.norm(self.constraint_error()) < np.linalg.norm(error):
                    q, accepted = candidate, True
                    break
            if not accepted:
                break
        self.forward(q)
        raise ValueError(f"closure did not converge: residual={np.max(np.abs(self.constraint_error())):.6g}m")

    def projection(self):
        """Return T mapping independent tangent increments to the full tangent."""
        result = np.zeros((self.model.nv, len(self.controlled)))
        self.closure_correction = np.zeros(self.model.nv)
        result[self.controlled, np.arange(len(self.controlled))] = 1.
        if self.site_pairs:
            c = self.constraint_jacobian()
            inverse = _pinv(c[:, self.passive], self.damping)
            result[self.passive] = -inverse @ c[:, self.controlled]
            self.closure_correction[self.passive] = -inverse @ self.constraint_error()
        return result

    def bounded_step(self, q, hessian, gradient, projection, correction=None):
        """LM step subject to linearized limits of active AND passive joints.

        Scalar bounds act on the full projected tangent. Ball cone boundaries
        use the angle gradient; nonlinear closure/limit checks remain in the
        line search. Interior problems keep the inexpensive original solve.
        """
        step = -np.linalg.solve(hessian, gradient)
        correction = np.zeros(self.model.nv) if correction is None else correction
        rows, upper = [], []
        if len(self.scalar_joints):
            matrix = projection[self.model.jnt_dofadr[self.scalar_joints]]
            bounds = self.model.jnt_range[self.scalar_joints]
            values = q[self.scalar_qpos]
            rows.extend([matrix, -matrix])
            bias = correction[self.model.jnt_dofadr[self.scalar_joints]]
            upper.extend([np.maximum(bounds[:, 1]-values, 0.)-bias,
                          np.maximum(values-bounds[:, 0], 0.)+bias])
        if len(self.ball_joints):
            vectors = Rotation.from_quat(q[self.ball_qpos][:, [1, 2, 3, 0]]).as_rotvec()
            for joint, vector in zip(self.ball_joints, vectors):
                angle = np.linalg.norm(vector)
                if angle > 1e-12:
                    dof = int(self.model.jnt_dofadr[joint])
                    rows.append((vector/angle @ projection[dof:dof+3])[None, :])
                    bias = vector/angle @ correction[dof:dof+3]
                    upper.append(np.array([max(self.model.jnt_range[joint, 1]-angle, 0.)-bias]))
        if not rows:
            return step
        matrix, bound = np.vstack(rows), np.concatenate(upper)
        useful = np.linalg.norm(matrix, axis=1) > 1e-12
        matrix, bound = matrix[useful], bound[useful]
        if np.all(matrix @ step <= bound + 1e-12):
            return step
        # An affine closure repair can require an inward motor increment even
        # at zero tracking gradient. SLSQP handles the resulting linear bounds.
        normalization = max(float(np.max(np.diag(hessian))), 1.)
        h, g = hessian/normalization, gradient/normalization
        result = minimize(lambda x: .5*x @ h @ x + g @ x,
                          np.zeros_like(step), jac=lambda x: h @ x + g,
                          constraints={"type": "ineq", "fun": lambda x: bound-matrix @ x,
                                       "jac": lambda x: -matrix},
                          method="SLSQP", options={"ftol": 1e-12, "maxiter": 100})
        if (not np.isfinite(result.x).all()
                or np.any(matrix @ result.x > bound + 1e-8)):
            return np.zeros_like(step)
        return result.x

    def body_point(self, body, local_point):
        return self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ local_point

    def body_jacobian(self, body, local_point):
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jp, jr, self.body_point(body, local_point), body)
        return jp, jr


def _log_left_inverse(vector):
    x, y, z = vector
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.linalg.norm(vector)
    coefficient = 1/12 if angle < 1e-5 else (1-.5*angle/np.tan(.5*angle))/(angle*angle)
    return np.eye(3) - .5*skew + coefficient*(skew@skew)


class ProjectedIKSolver:
    """Adapter for BasePass. Target buffers and output retain Newton's layout.

    Analytic MuJoCo evaluation runs on CPU; target preparation and Newton state
    may be on CUDA. This adapter cannot be captured in a CUDA graph.
    """
    supports_cuda_graph = False

    def __init__(self, ik_model, num_envs, model, position_objectives,
                 rotation_objectives, reference_joint_q, xml_path, config):
        import warp as wp

        spec = mujoco.MjSpec.from_file(str(xml_path))
        mj_model = spec.compile()
        if not np.any(mj_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            spec.body("pelvis").add_freejoint(name="root")
            mj_model = spec.compile()
        self.kin = ConstrainedKinematics(
            mj_model, config["active_joint_names"],
            # Newton's public state is float32. At joint-limit boundaries its
            # round-trip can change otherwise feasible motor coordinates by
            # a few nanometers of connect error. Keep strict float64 closure
            # available in ConstrainedKinematics, but use a realistic adapter
            # tolerance for repeated frame-state transfers.
            tolerance=config.get("tolerance_m", 1e-6),
            closure_iterations=config.get("closure_iterations", 80),
            damping=config.get("projection_damping", 1e-8),
        )
        self.model = model
        self.ik_model = ik_model
        self.num_envs = num_envs
        self.position_objectives = position_objectives
        self.rotation_objectives = rotation_objectives
        objectives = [*position_objectives, *rotation_objectives]
        for index, objective in enumerate(objectives):
            objective.set_batch_layout(3*len(objectives), 3*index, num_envs)
            objective.bind_device(model.device)
        self.joint_q = wp.empty((num_envs, ik_model.joint_coord_count), dtype=wp.float32, device=model.device)
        if reference_joint_q is None:
            wp.copy(self.joint_q, model.joint_q)
        else:
            for env in range(num_envs):
                wp.copy(self.joint_q[env], reference_joint_q)
        self.mapping = []
        starts = ik_model.joint_q_start.numpy()
        for i, label in enumerate(ik_model.joint_label):
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, label.rsplit("/", 1)[-1])
            if jid >= 0:
                kind = mj_model.jnt_type[jid]
                width = 7 if kind == mujoco.mjtJoint.mjJNT_FREE else 4 if kind == mujoco.mjtJoint.mjJNT_BALL else 1
                if starts[i+1]-starts[i] != width:
                    raise ValueError(f"Newton/MuJoCo joint width mismatch: {label}")
                self.mapping.append((int(starts[i]), int(mj_model.jnt_qposadr[jid]), width))
        if len(self.mapping) != mj_model.njnt:
            raise ValueError("Newton and MuJoCo named joints do not match")
        self.body_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, label.rsplit("/", 1)[-1])
                         for label in ik_model.body_label]
        if any(self.body_ids[obj.link_index] < 0 for obj in [*position_objectives, *rotation_objectives]):
            raise ValueError("IK effector body is missing from MuJoCo")
        self.position_bodies = np.asarray([self.body_ids[obj.link_index] for obj in position_objectives], dtype=int)
        self.position_offsets = np.asarray([obj.link_offset for obj in position_objectives], dtype=float).reshape(-1, 3)
        self.position_weights = np.asarray([obj.weight for obj in position_objectives])
        self.rotation_bodies = np.asarray([self.body_ids[obj.link_index] for obj in rotation_objectives], dtype=int)
        self.rotation_offsets = Rotation.from_quat(
            np.asarray([obj.link_offset_rotation for obj in rotation_objectives])).as_matrix() if rotation_objectives else np.zeros((0, 3, 3))
        self.rotation_weights = np.asarray([obj.weight for obj in rotation_objectives])
        self.direction_targets = []
        self.kin.forward(mj_model.qpos0)
        for entry in config.get("direction_targets", []):
            start = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, entry["start_body"])
            end = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, entry["end_body"])
            fraction, weight = float(entry.get("fraction", .5)), float(entry["weight"])
            if (start < 0 or end < 0 or start not in self.position_bodies
                    or end not in self.position_bodies or not 0 < fraction <= 1
                    or not np.isfinite(weight) or weight < 0):
                raise ValueError("direction targets require mapped bodies, fraction in (0,1], and nonnegative weight")
            start_index = list(self.position_bodies).index(start)
            end_index = list(self.position_bodies).index(end)
            start_point = self.kin.body_point(start, self.position_offsets[start_index])
            end_point = self.kin.body_point(end, self.position_offsets[end_index])
            vector = fraction*(end_point-start_point)
            length = float(np.linalg.norm(vector))
            if length < 1e-10:
                raise ValueError("direction reference endpoints coincide")
            self.direction_targets.append((start_index, end_index, fraction, length, weight))
        self.cost_relative_tolerance = float(config.get("cost_relative_tolerance", 1e-6))
        self.cost_patience = int(config.get("cost_patience", 3))
        if not np.isfinite(self.cost_relative_tolerance) or self.cost_relative_tolerance < 0 or self.cost_patience < 1:
            raise ValueError("cost tolerance must be finite/nonnegative and patience positive")
        self.last_iterations = []
        self.last_residual = 0.
        # Public Newton buffers are float32. Keep feasible solver states in
        # float64, and only reuse them while the public row is unchanged.
        self._warm_q = [None] * num_envs
        self._warm_rows = [None] * num_envs

    def _to_mujoco(self, row):
        q = self.kin.model.qpos0.copy()
        for src, dst, width in self.mapping:
            segment = row[src:src+width]
            if width == 7:
                segment = segment[[0, 1, 2, 6, 3, 4, 5]]
            elif width == 4:
                segment = segment[[3, 0, 1, 2]]
            q[dst:dst+width] = segment
        return q

    def _from_mujoco(self, q, row):
        row = row.copy()
        for dst, src, width in self.mapping:
            segment = q[src:src+width]
            if width == 7:
                segment = segment[[0, 1, 2, 4, 5, 6, 3]]
            elif width == 4:
                segment = segment[[1, 2, 3, 0]]
            row[dst:dst+width] = segment
        return row

    def residual_jacobian(self, q, position_targets, rotation_targets):
        rotations = Rotation.from_quat(rotation_targets).as_matrix() if len(rotation_targets) else np.zeros((0, 3, 3))
        residual, jacobian, _ = self._evaluate(q, position_targets, rotations, with_jacobian=True)
        return residual, jacobian

    def residual(self, q, position_targets, rotation_targets):
        """Evaluate only tracking error, without projection or Jacobian work."""
        rotations = Rotation.from_quat(rotation_targets).as_matrix() if len(rotation_targets) else np.zeros((0, 3, 3))
        return self._evaluate(q, position_targets, rotations, with_jacobian=False)[0]

    def _evaluate(self, q, position_targets, target_rotations, *, with_jacobian):
        kin = self.kin
        kin.forward(q)
        matrices = kin.data.xmat.reshape(-1, 3, 3)
        points = kin.data.xpos[self.position_bodies] + np.einsum(
            "nij,nj->ni", matrices[self.position_bodies], self.position_offsets)
        position_targets = np.asarray(position_targets).reshape(-1, 3)
        position_error = (points-position_targets)*self.position_weights[:, None]
        direction_errors = []
        for start_index, end_index, fraction, length, weight in self.direction_targets:
            direction = position_targets[end_index]-position_targets[start_index]
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                raise ValueError("direction target endpoints coincide")
            goal = length*direction/norm
            # Virtual segment point relative to its start joint. Using both
            # endpoints also handles intermediate joints in a hip-to-knee
            # segment instead of incorrectly attaching it to the hip body.
            actual = fraction*(points[end_index]-points[start_index])
            direction_errors.append((actual-goal)*weight)
        rotation_error = Rotation.from_matrix(
            target_rotations.transpose(0, 2, 1) @ matrices[self.rotation_bodies] @ self.rotation_offsets
        ).as_rotvec() if len(self.rotation_bodies) else np.zeros((0, 3))
        residual = np.concatenate([position_error.ravel(), np.asarray(direction_errors).ravel(),
                                   (rotation_error*self.rotation_weights[:, None]).ravel()])
        if not with_jacobian:
            return residual, None, None
        projection = kin.projection()
        jacobians, angular, point_jacobians = [], {}, []
        for body, offset, weight in zip(self.position_bodies, self.position_offsets, self.position_weights):
            jp, jr = kin.body_jacobian(int(body), offset)
            angular[body] = jr
            point_jacobians.append(jp @ projection)
            jacobians.append(point_jacobians[-1]*weight)
        for start_index, end_index, fraction, _, weight in self.direction_targets:
            jacobians.append((point_jacobians[end_index]-point_jacobians[start_index])*fraction*weight)
        for body, error, goal, weight in zip(self.rotation_bodies, rotation_error, target_rotations, self.rotation_weights):
            if body not in angular:
                _, angular[body] = kin.body_jacobian(int(body), np.zeros(3))
            jacobians.append(_log_left_inverse(error) @ goal.T @ angular[body] @ projection * weight)
        return residual, np.vstack(jacobians), projection

    def solve(self, state, iterations):
        import warp as wp
        import newton

        positions = [obj.target_positions.numpy() for obj in self.position_objectives]
        rotations = [obj.target_rotations.numpy() for obj in self.rotation_objectives]
        rows = self.joint_q.numpy()
        self.last_iterations = []
        for env, row in enumerate(rows):
            unchanged = self._warm_rows[env] is not None and np.array_equal(row, self._warm_rows[env])
            initial = self._warm_q[env] if unchanged else self._to_mujoco(row)
            q = self.kin.close(initial)
            p = np.asarray([t[env] for t in positions])
            r = Rotation.from_quat([t[env] for t in rotations]).as_matrix() if rotations else np.zeros((0, 3, 3))
            damping = .01
            stagnant = 0
            used = 0
            for used in range(1, iterations+1):
                error, jac, projection = self._evaluate(q, p, r, with_jacobian=True)
                cost = float(error@error)
                correction = self.kin.closure_correction
                step = self.kin.bounded_step(
                    q, jac.T@jac + damping*np.eye(jac.shape[1]), jac.T@error, projection, correction)
                if np.linalg.norm(step) < 1e-7 and np.linalg.norm(correction) < 1e-7:
                    break
                tangent = correction + projection @ step
                if np.linalg.norm(step) > .2:
                    tangent *= .2/np.linalg.norm(step)
                if np.linalg.norm(tangent) > .3:
                    tangent *= .3/np.linalg.norm(tangent)
                accepted = False
                for scale in (1., .5, .25, .125, .0625):
                    candidate = q.copy()
                    mujoco.mj_integratePos(self.kin.model, candidate, tangent, scale)
                    candidate = self.kin.limit(candidate)
                    try:
                        candidate = self.kin.close(candidate)
                    except ValueError:
                        continue
                    next_error, _, _ = self._evaluate(candidate, p, r, with_jacobian=False)
                    next_cost = float(next_error@next_error)
                    if next_cost < cost:
                        q, accepted = candidate, True
                        stagnant = stagnant+1 if cost-next_cost <= self.cost_relative_tolerance*max(cost, 1e-12) else 0
                        damping = max(damping*.5, 1e-6)
                        break
                if not accepted:
                    damping = min(damping*10, 1e6)
                elif self.cost_relative_tolerance > 0 and stagnant >= self.cost_patience:
                    break
            self.last_iterations.append(used)
            rows[env] = self._from_mujoco(q, row)
            self._warm_q[env] = q.copy()
            self._warm_rows[env] = rows[env].copy()
            self.kin.forward(q)
            closure_error = self.kin.constraint_error()
            self.last_residual = max(self.last_residual, float(np.max(np.abs(closure_error))) if len(closure_error) else 0.)
        wp.copy(self.joint_q, wp.array(rows, dtype=wp.float32, device=self.joint_q.device))
        wp.copy(self.model.joint_q, self.joint_q.flatten())
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
