# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed-chain IK residuals and post-solve robot feasibility metrics."""

from __future__ import annotations

import numpy as np
import warp as wp
import newton
import newton.ik as ik
from pathlib import Path
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


@wp.kernel
def _loop_residual_kernel(
    body_q: wp.array2d(dtype=wp.transform),
    parent_body: wp.array1d(dtype=wp.int32),
    child_body: wp.array1d(dtype=wp.int32),
    parent_anchor: wp.array1d(dtype=wp.vec3),
    child_anchor: wp.array1d(dtype=wp.vec3),
    weight: float,
    start_idx: int,
    residuals: wp.array2d(dtype=wp.float32),
):
    problem, loop_idx = wp.tid()
    parent_tf = body_q[problem, parent_body[loop_idx]]
    child_tf = body_q[problem, child_body[loop_idx]]
    parent_point = wp.transform_point(parent_tf, parent_anchor[loop_idx])
    child_point = wp.transform_point(child_tf, child_anchor[loop_idx])
    error = (parent_point - child_point) * weight
    residuals[problem, start_idx + 3 * loop_idx + 0] = error[0]
    residuals[problem, start_idx + 3 * loop_idx + 1] = error[1]
    residuals[problem, start_idx + 3 * loop_idx + 2] = error[2]


@wp.kernel
def _loop_jacobian_kernel(
    body_q: wp.array2d(dtype=wp.transform),
    joint_S_s: wp.array2d(dtype=wp.spatial_vector),
    parent_body: wp.array1d(dtype=wp.int32),
    child_body: wp.array1d(dtype=wp.int32),
    parent_anchor: wp.array1d(dtype=wp.vec3),
    child_anchor: wp.array1d(dtype=wp.vec3),
    parent_affects: wp.array2d(dtype=wp.uint8),
    child_affects: wp.array2d(dtype=wp.uint8),
    weight: float,
    start_idx: int,
    jacobian: wp.array3d(dtype=wp.float32),
):
    problem, loop_idx, dof_idx = wp.tid()
    parent_velocity = wp.vec3(0.0, 0.0, 0.0)
    child_velocity = wp.vec3(0.0, 0.0, 0.0)
    motion = joint_S_s[problem, dof_idx]
    linear = wp.vec3(motion[0], motion[1], motion[2])
    angular = wp.vec3(motion[3], motion[4], motion[5])
    if parent_affects[loop_idx, dof_idx] != 0:
        point = wp.transform_point(body_q[problem, parent_body[loop_idx]], parent_anchor[loop_idx])
        parent_velocity = linear + wp.cross(angular, point)
    if child_affects[loop_idx, dof_idx] != 0:
        point = wp.transform_point(body_q[problem, child_body[loop_idx]], child_anchor[loop_idx])
        child_velocity = linear + wp.cross(angular, point)
    derivative = (parent_velocity - child_velocity) * weight
    row = start_idx + 3 * loop_idx
    jacobian[problem, row + 0, dof_idx] = derivative[0]
    jacobian[problem, row + 1, dof_idx] = derivative[1]
    jacobian[problem, row + 2, dof_idx] = derivative[2]


def get_enabled_connect_joints(model):
    """Match Newton's imported connect equalities to their loop-joint records."""
    mujoco = getattr(model, "mujoco", None)
    labels = getattr(mujoco, "equality_constraint_label", None)
    if labels is None:
        return []
    enabled = np.asarray(mujoco.equality_constraint_enabled.numpy(), dtype=bool)
    types = np.asarray(mujoco.equality_constraint_type.numpy(), dtype=np.int32)
    # Newton's MJCF enum currently stores CONNECT as zero; matching the equality
    # label to a loop joint is an additional guard against other equality types.
    joint_labels = list(model.joint_label)
    result = []
    for equality_idx, label in enumerate(labels):
        if not enabled[equality_idx] or types[equality_idx] != 0:
            continue
        try:
            joint_idx = joint_labels.index(label)
        except ValueError as exc:
            raise ValueError(f"Enabled connect constraint {label!r} has no imported loop joint") from exc
        if int(model.joint_type.numpy()[joint_idx]) != int(newton.JointType.BALL):
            raise ValueError(f"Connect constraint {label!r} maps to a non-ball loop joint")
        result.append((label, joint_idx))
    return result


def _point_velocity(spatial, point):
    """Compute the world point velocity from a world spatial motion column."""
    linear = spatial[:3]
    angular = spatial[3:]
    return linear + np.cross(angular, point)


def _rotate_xyzw(quaternion, vector):
    qv = np.asarray(quaternion[:3], dtype=np.float64)
    qw = float(quaternion[3])
    return vector + 2.0 * np.cross(qv, np.cross(qv, vector) + qw * vector)


class IKObjectiveLoopClosure(ik.IKObjective):
    """Penalize separation of imported MJCF site-connect loop anchors.

    Newton imports connect equalities as loop ball joints. Their parent/child
    anchor frames and tree-body transforms provide the exact site-point residual.
    The pseudo coordinates on a loop joint are intentionally excluded from the
    derivative mask because they do not move either body during tree FK.
    """

    def __init__(self, model, loop_joint_indices=None, weight: float = 1.0):
        super().__init__()
        imported = get_enabled_connect_joints(model)
        if loop_joint_indices is None:
            selected = imported
        else:
            requested = set(int(i) for i in loop_joint_indices)
            selected = [pair for pair in imported if pair[1] in requested]
        if not selected:
            raise ValueError("IKObjectiveLoopClosure requires at least one enabled imported connect loop")
        self.loop_labels = tuple(label.rsplit("/", 1)[-1] for label, _ in selected)
        self.loop_joint_indices = tuple(joint_idx for _, joint_idx in selected)
        self.weight = float(weight)
        self._loop_count = len(selected)
        self._parent_body_np = np.asarray(model.joint_parent.numpy(), dtype=np.int32)[list(self.loop_joint_indices)]
        self._child_body_np = np.asarray(model.joint_child.numpy(), dtype=np.int32)[list(self.loop_joint_indices)]
        self._parent_anchor_np = np.asarray(model.joint_X_p.numpy(), dtype=np.float32)[list(self.loop_joint_indices), :3]
        self._child_anchor_np = np.asarray(model.joint_X_c.numpy(), dtype=np.float32)[list(self.loop_joint_indices), :3]
        self._parent_affects_np, self._child_affects_np = self._build_affect_masks(model)

    def _build_affect_masks(self, model):
        loop_set = set(self.loop_joint_indices)
        joint_parent = np.asarray(model.joint_parent.numpy(), dtype=np.int32)
        joint_child = np.asarray(model.joint_child.numpy(), dtype=np.int32)
        qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        dof_dims = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
        body_to_joint = np.full(model.body_count, -1, dtype=np.int32)
        for joint_idx, child in enumerate(joint_child):
            if child >= 0 and joint_idx not in loop_set:
                body_to_joint[child] = joint_idx

        masks = []
        for body in np.concatenate((self._parent_body_np, self._child_body_np)):
            mask = np.zeros(model.joint_dof_count, dtype=np.uint8)
            visited = set()
            while body >= 0:
                joint_idx = int(body_to_joint[body])
                if joint_idx < 0 or joint_idx in visited:
                    break
                visited.add(joint_idx)
                start = int(qd_start[joint_idx])
                count = int(np.sum(dof_dims[joint_idx]))
                mask[start:start + count] = 1
                body = int(joint_parent[joint_idx])
            masks.append(mask)
        return np.stack(masks[:self._loop_count]), np.stack(masks[self._loop_count:])

    def residual_dim(self):
        return 3 * self._loop_count

    def bind_device(self, device):
        super().bind_device(device)

    def init_buffers(self, model, jacobian_mode):
        self._require_batch_layout()
        self.parent_body = wp.array(self._parent_body_np, dtype=wp.int32, device=self.device)
        self.child_body = wp.array(self._child_body_np, dtype=wp.int32, device=self.device)
        self.parent_anchor = wp.array(self._parent_anchor_np, dtype=wp.vec3, device=self.device)
        self.child_anchor = wp.array(self._child_anchor_np, dtype=wp.vec3, device=self.device)
        self.parent_affects = wp.array(self._parent_affects_np, dtype=wp.uint8, device=self.device)
        self.child_affects = wp.array(self._child_affects_np, dtype=wp.uint8, device=self.device)

    def compute_residuals(self, body_q, joint_q, model, residuals, start_idx, problem_idx):
        wp.launch(
            _loop_residual_kernel,
            dim=(body_q.shape[0], self._loop_count),
            inputs=[body_q, self.parent_body, self.child_body, self.parent_anchor, self.child_anchor,
                    self.weight, start_idx],
            outputs=[residuals],
            device=self.device,
        )

    def supports_analytic(self):
        return True

    def compute_jacobian_analytic(self, body_q, joint_q, model, jacobian, joint_S_s, start_idx):
        wp.launch(
            _loop_jacobian_kernel,
            dim=(body_q.shape[0], self._loop_count, model.joint_dof_count),
            inputs=[body_q, joint_S_s, self.parent_body, self.child_body,
                    self.parent_anchor, self.child_anchor, self.parent_affects,
                    self.child_affects, self.weight, start_idx],
            outputs=[jacobian],
            device=self.device,
        )

    def compute_jacobian_autodiff(self, tape, model, jacobian, start_idx, dq_dof):
        raise NotImplementedError("Loop-closure objective uses Newton's analytic spatial Jacobian")

    def residuals_numpy(self, body_q):
        """Return unweighted closure vectors for body transforms [batch, body, 7]."""
        transforms = np.asarray(body_q, dtype=np.float64)
        if transforms.ndim == 2:
            transforms = transforms[None, ...]
        output = np.empty((transforms.shape[0], self._loop_count, 3), dtype=np.float64)
        for frame_idx, frame in enumerate(transforms):
            for loop_idx, (parent, child) in enumerate(zip(self._parent_body_np, self._child_body_np)):
                parent_tf, child_tf = frame[parent], frame[child]
                parent_point = parent_tf[:3] + _rotate_xyzw(parent_tf[3:7], self._parent_anchor_np[loop_idx])
                child_point = child_tf[:3] + _rotate_xyzw(child_tf[3:7], self._child_anchor_np[loop_idx])
                output[frame_idx, loop_idx] = parent_point - child_point
        return output

    def analytic_jacobian_numpy(self, body_q, joint_S_s):
        """Evaluate the same point Jacobian as the Warp kernel for derivative checks."""
        transforms = np.asarray(body_q, dtype=np.float64)
        if transforms.ndim == 2:
            transforms = transforms[None, ...]
        spatial = np.asarray(joint_S_s, dtype=np.float64)
        if spatial.ndim == 2:
            spatial = spatial[None, ...]
        result = np.zeros((transforms.shape[0], self.residual_dim(), spatial.shape[1]), dtype=np.float64)
        for frame_idx, frame in enumerate(transforms):
            for loop_idx, (parent, child) in enumerate(zip(self._parent_body_np, self._child_body_np)):
                p_tf, c_tf = frame[parent], frame[child]
                p = p_tf[:3] + _rotate_xyzw(p_tf[3:7], self._parent_anchor_np[loop_idx])
                c = c_tf[:3] + _rotate_xyzw(c_tf[3:7], self._child_anchor_np[loop_idx])
                for dof_idx, motion in enumerate(spatial[frame_idx]):
                    vp = _point_velocity(motion, p) if self._parent_affects_np[loop_idx, dof_idx] else 0.0
                    vc = _point_velocity(motion, c) if self._child_affects_np[loop_idx, dof_idx] else 0.0
                    result[frame_idx, 3 * loop_idx:3 * loop_idx + 3, dof_idx] = vp - vc
        return result


def match_scalar_joint_coordinates(source_model, target_model):
    """Return name-matched scalar coordinate and target-DOF index arrays."""
    scalar_types = {
        int(newton.JointType.REVOLUTE),
        int(newton.JointType.PRISMATIC),
        int(newton.JointType.DISTANCE),
    }

    def scalar_joints(model):
        labels = list(model.joint_label)
        kinds = np.asarray(model.joint_type.numpy(), dtype=np.int32)
        q_start = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
        qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        result = {}
        for i, kind in enumerate(kinds):
            if kind not in scalar_types:
                continue
            name = labels[i].rsplit("/", 1)[-1]
            if name in result:
                raise ValueError(f"Joint name {name!r} is ambiguous in model")
            result[name] = (int(q_start[i]), int(qd_start[i]))
        return result

    source = scalar_joints(source_model)
    target = scalar_joints(target_model)
    names = [name for name in source if name in target]
    if not names:
        raise ValueError("Closed-chain model shares no scalar joint names with the retarget model")
    return (
        np.asarray([source[name][0] for name in names], dtype=np.int32),
        np.asarray([target[name][0] for name in names], dtype=np.int32),
        np.asarray([target[name][1] for name in names], dtype=np.int32),
        tuple(names),
    )


class ClosedChainProjector:
    """Project a virtual-model pose into a closed physical MJCF model.

    Newton 1.3 imports loop joints and evaluates FK, but its IK optimizer is not
    safe for looped models. This projector therefore uses SLSQP equality
    constraints over the imported connect-anchor residuals and Newton FK.
    """

    def __init__(self, source_model, closed_model, loop_weight=100.0, coordinate_weight=1.0,
                 joint_limit_weight=10.0, iterations=48, actuator_coordinate_limits=None,
                 ftol=1e-7):
        self.source_model = source_model
        self.closed_model = closed_model
        self.source_indices, self.closed_indices, self.closed_dofs, self.matched_joint_names = (
            match_scalar_joint_coordinates(source_model, closed_model)
        )
        self.iterations = max(1, int(iterations))
        self.loop_objective = IKObjectiveLoopClosure(closed_model, weight=loop_weight)
        self.coordinate_weight = float(coordinate_weight)
        self.nullspace_weight = float(joint_limit_weight)
        self.actuator_coordinate_limits = dict(actuator_coordinate_limits or {})
        self._last_closed_q = None
        self.root_source_start, self.root_closed_start = self._free_root_starts()
        self.q_start = np.asarray(closed_model.joint_q_start.numpy(), dtype=np.int32)
        self.qd_start = np.asarray(closed_model.joint_qd_start.numpy(), dtype=np.int32)
        self.joint_types = np.asarray(closed_model.joint_type.numpy(), dtype=np.int32)
        self.joint_labels = list(closed_model.joint_label)
        self.variable_scalar = []
        self.variable_ball = []
        scalar_types = {int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC),
                        int(newton.JointType.DISTANCE)}
        for joint_idx, kind in enumerate(self.joint_types):
            if kind in scalar_types:
                self.variable_scalar.append((int(self.q_start[joint_idx]), int(self.qd_start[joint_idx])))
            elif kind == int(newton.JointType.BALL):
                self.variable_ball.append((int(self.q_start[joint_idx]), joint_idx))
        self.scalar_q_indices = np.asarray([q for q, _ in self.variable_scalar], dtype=np.int32)
        self.scalar_dof_indices = np.asarray([d for _, d in self.variable_scalar], dtype=np.int32)
        lower = np.asarray(closed_model.joint_limit_lower.numpy(), dtype=np.float64)
        upper = np.asarray(closed_model.joint_limit_upper.numpy(), dtype=np.float64)
        self.bounds = [(float(lower[d]), float(upper[d])) for d in self.scalar_dof_indices]
        for requested_label, coordinate_bounds in self.actuator_coordinate_limits.items():
            matches = [int(self.q_start[i]) for i, label in enumerate(self.joint_labels)
                       if self.joint_types[i] in scalar_types and
                       (label == requested_label or label.endswith("/" + requested_label))]
            if len(matches) != 1:
                raise ValueError(f"Actuator coordinate {requested_label!r} does not identify one scalar joint")
            q_idx = matches[0]
            var_idx = int(np.where(self.scalar_q_indices == q_idx)[0][0])
            lo, hi = map(float, coordinate_bounds)
            if lo > hi:
                raise ValueError(f"Invalid coordinate range for {requested_label!r}: {coordinate_bounds}")
            model_lo, model_hi = self.bounds[var_idx]
            lo, hi = max(lo, model_lo), min(hi, model_hi)
            if lo > hi:
                raise ValueError(f"Coordinate ranges for {requested_label!r} do not overlap")
            self.bounds[var_idx] = (lo, hi)
        self.ftol = float(ftol)
        self._state = closed_model.state()
        self._zero_qd = wp.zeros(closed_model.joint_dof_count, dtype=wp.float32,
                                 device=closed_model.joint_q.device)

    def _pack(self, q):
        values = [np.asarray(q[self.scalar_q_indices], dtype=np.float64)]
        for q_start, _ in self.variable_ball:
            values.append(Rotation.from_quat(q[q_start:q_start + 4]).as_rotvec())
        return np.concatenate(values) if values else np.empty(0, dtype=np.float64)

    def _unpack(self, values, seed):
        q = np.asarray(seed, dtype=np.float32).copy()
        scalar_count = len(self.scalar_q_indices)
        q[self.scalar_q_indices] = values[:scalar_count]
        cursor = scalar_count
        for q_start, _ in self.variable_ball:
            q[q_start:q_start + 4] = Rotation.from_rotvec(values[cursor:cursor + 3]).as_quat().astype(np.float32)
            cursor += 3
        return q

    def _closure(self, values, seed):
        q = self._unpack(values, seed)
        newton.eval_fk(self.closed_model, wp.array(q, dtype=wp.float32,
                        device=self.closed_model.joint_q.device), self._zero_qd, self._state)
        return self.loop_objective.residuals_numpy(self._state.body_q.numpy().copy())[0].reshape(-1)

    def _free_root_starts(self):
        def first_free(model):
            kinds = np.asarray(model.joint_type.numpy(), dtype=np.int32)
            starts = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
            for idx, kind in enumerate(kinds):
                if kind == int(newton.JointType.FREE):
                    return int(starts[idx])
            return None
        return first_free(self.source_model), first_free(self.closed_model)

    def project(self, source_q, closed_seed=None, temporal_neighbors=None,
                interval_before=None, interval_after=None, velocity_weight=0.0,
                acceleration_weight=0.0):
        source_q = np.asarray(source_q, dtype=np.float32)
        if source_q.shape != (self.source_model.joint_coord_count,):
            raise ValueError(f"source_q must have shape ({self.source_model.joint_coord_count},)")
        if closed_seed is None:
            closed_seed = self._last_closed_q
        if closed_seed is None:
            closed_seed = self.closed_model.joint_q.numpy().copy()
        else:
            closed_seed = np.asarray(closed_seed, dtype=np.float32).copy()
        if closed_seed.shape != (self.closed_model.joint_coord_count,):
            raise ValueError(f"closed_seed must have shape ({self.closed_model.joint_coord_count},)")

        if self.root_source_start is not None and self.root_closed_start is not None:
            closed_seed[self.root_closed_start:self.root_closed_start + 7] = source_q[
                self.root_source_start:self.root_source_start + 7
            ]
        closed_seed[self.closed_indices] = source_q[self.source_indices]

        seed_values = self._pack(closed_seed)
        scalar_count = len(self.scalar_q_indices)
        bounds = list(self.bounds) + [(-np.pi, np.pi)] * (len(seed_values) - scalar_count)
        target_values = source_q[self.source_indices].astype(np.float64)

        def objective(values):
            q = self._unpack(values, closed_seed)
            tracked = q[self.closed_indices].astype(np.float64) - target_values
            displacement = values - seed_values
            cost = (self.coordinate_weight * np.dot(tracked, tracked) +
                    self.nullspace_weight * np.dot(displacement, displacement))
            neighbors = temporal_neighbors or {}
            previous = neighbors.get("previous")
            following = neighbors.get("next")
            if velocity_weight > 0.0:
                for neighbor, interval in ((previous, interval_before), (following, interval_after)):
                    if neighbor is not None and interval is not None and interval > 0.0:
                        neighbor = np.asarray(neighbor, dtype=np.float64)
                        delta = (q[self.scalar_q_indices] - neighbor[self.scalar_q_indices]) / interval
                        cost += velocity_weight * float(np.dot(delta, delta))
                        for q_start, _ in self.variable_ball:
                            rot = Rotation.from_quat(q[q_start:q_start + 4])
                            other = Rotation.from_quat(neighbor[q_start:q_start + 4])
                            angular_velocity = (other.inv() * rot).as_rotvec() / interval
                            cost += velocity_weight * float(np.dot(angular_velocity, angular_velocity))
            if acceleration_weight > 0.0 and previous is not None and following is not None:
                previous = np.asarray(previous, dtype=np.float64)
                following = np.asarray(following, dtype=np.float64)
                before = float(interval_before)
                after = float(interval_after)
                if before > 0.0 and after > 0.0:
                    v_before = (q[self.scalar_q_indices] - previous[self.scalar_q_indices]) / before
                    v_after = (following[self.scalar_q_indices] - q[self.scalar_q_indices]) / after
                    accel = 2.0 * (v_after - v_before) / (before + after)
                    cost += acceleration_weight * float(np.dot(accel, accel))
                    for q_start, _ in self.variable_ball:
                        current_rot = Rotation.from_quat(q[q_start:q_start + 4])
                        previous_rot = Rotation.from_quat(previous[q_start:q_start + 4])
                        following_rot = Rotation.from_quat(following[q_start:q_start + 4])
                        omega_before = (previous_rot.inv() * current_rot).as_rotvec() / before
                        omega_after = (current_rot.inv() * following_rot).as_rotvec() / after
                        angular_accel = 2.0 * (omega_after - omega_before) / (before + after)
                        cost += acceleration_weight * float(np.dot(angular_accel, angular_accel))
            return cost

        result = minimize(
            objective, seed_values, method="SLSQP", bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda x: self._closure(x, closed_seed)}],
            # Newton FK stores coordinates/transforms as float32. SLSQP's
            # default finite-difference step is too small to survive that
            # quantization, so choose an explicit resolvable perturbation.
            options={"maxiter": self.iterations, "ftol": self.ftol, "eps": 1e-4, "disp": False},
        )
        candidate = result.x if np.all(np.isfinite(result.x)) else seed_values
        closed_q = self._unpack(candidate, closed_seed)
        self._last_closed_q = closed_q.copy()

        projected_source_q = source_q.copy()
        projected_source_q[self.source_indices] = closed_q[self.closed_indices]
        metrics = evaluate_robot_feasibility(
            self.closed_model, closed_q, self.actuator_coordinate_limits
        )
        solver_success = bool(result.success)
        feasible = (
            np.isfinite(closed_q).all()
            and metrics["loop_closure_error"][0] <= 1e-5
            and metrics["joint_limit_violation"][0] <= 1e-6
            and metrics["actuator_range_violation"][0] <= 1e-6
        )
        metrics["projection_success"] = np.asarray([feasible])
        metrics["solver_success"] = np.asarray([solver_success])
        metrics["projection_status"] = np.asarray([int(result.status)], dtype=np.int32)
        metrics["projection_message"] = str(result.message)
        metrics["projection_iterations"] = np.asarray([int(result.nit)], dtype=np.int32)
        return projected_source_q, closed_q, metrics


def load_closed_chain_model(source_model, target_name, asset_root, retarget_config):
    """Load a closed-chain model configured explicitly or supplied by parallel."""
    configured_path = (retarget_config or {}).get("closed_chain_mjcf_path")
    if configured_path:
        path = Path(configured_path)
        if not path.is_absolute():
            path = Path(asset_root) / path
    elif target_name == "parallel":
        path = Path(asset_root) / "parallel/mjcf_close/xpang_urdf_aligned.xml"
    else:
        return None
    if not path.is_file():
        if configured_path:
            raise FileNotFoundError(f"Configured closed-chain MJCF does not exist: {path}")
        return None
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(path))
    # Projection is a CPU constrained optimization; keep this auxiliary model
    # off the GPU used by the upstream batched retargeting pass.
    closed_model = builder.finalize(device="cpu")
    if not get_enabled_connect_joints(closed_model):
        raise ValueError(f"Closed-chain MJCF has no enabled connect constraints: {path}")
    return closed_model


def evaluate_robot_feasibility(model, joint_q, actuator_coordinate_limits=None):
    """Measure scalar range violations and loop gaps for one or more poses."""
    q_values = joint_q.numpy() if hasattr(joint_q, "numpy") else np.asarray(joint_q)
    q_values = np.asarray(q_values, dtype=np.float32)
    if q_values.ndim == 1:
        q_values = q_values[None, :]
    if q_values.ndim != 2 or q_values.shape[1] != model.joint_coord_count:
        raise ValueError(f"joint_q must have shape (frames, {model.joint_coord_count})")

    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
    q_start = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    kinds = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    scalar_types = {
        int(newton.JointType.REVOLUTE),
        int(newton.JointType.PRISMATIC),
        int(newton.JointType.DISTANCE),
    }
    joint_violation = np.zeros(len(q_values), dtype=np.float32)
    for joint_idx, kind in enumerate(kinds):
        if kind not in scalar_types:
            continue
        dof_idx, coord_idx = int(qd_start[joint_idx]), int(q_start[joint_idx])
        lo, hi = float(lower[dof_idx]), float(upper[dof_idx])
        if np.isfinite(lo) and np.isfinite(hi):
            joint_violation = np.maximum(
                joint_violation, np.maximum(lo - q_values[:, coord_idx], q_values[:, coord_idx] - hi)
            )
    joint_violation = np.maximum(joint_violation, 0.0)

    actuator_violation = np.zeros(len(q_values), dtype=np.float32)
    names = list(model.joint_label)
    scalar_coords = [
        (names[i], int(q_start[i])) for i, kind in enumerate(kinds) if kind in scalar_types
    ]
    for requested_label, bounds in (actuator_coordinate_limits or {}).items():
        matching = [coord for label, coord in scalar_coords
                    if label == requested_label or label.endswith("/" + requested_label)]
        if len(matching) != 1:
            raise ValueError(f"Actuator coordinate {requested_label!r} does not identify one scalar joint")
        lo, hi = map(float, bounds)
        if lo > hi:
            raise ValueError(f"Invalid coordinate range for {requested_label!r}: {bounds}")
        values = q_values[:, matching[0]]
        actuator_violation = np.maximum(
            actuator_violation, np.maximum(np.maximum(lo - values, values - hi), 0.0)
        )

    loops = get_enabled_connect_joints(model)
    if loops:
        objective = IKObjectiveLoopClosure(model, weight=1.0)
        state = model.state()
        zero_qd = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.joint_q.device)
        residual_rows = []
        for frame in q_values:
            q_wp = wp.array(frame, dtype=wp.float32, device=model.joint_q.device)
            newton.eval_fk(model, q_wp, zero_qd, state)
            residual_rows.append(objective.residuals_numpy(state.body_q.numpy().copy())[0])
        loop_residuals = np.asarray(residual_rows, dtype=np.float32)
        loop_error = np.max(np.linalg.norm(loop_residuals, axis=-1), axis=-1)
    else:
        loop_residuals = np.zeros((len(q_values), 0, 3), dtype=np.float32)
        loop_error = np.zeros(len(q_values), dtype=np.float32)
    return {
        "joint_limit_violation": joint_violation,
        "actuator_range_violation": actuator_violation,
        "loop_closure_error": loop_error,
        "loop_residuals": loop_residuals,
        "loop_labels": tuple(label.rsplit("/", 1)[-1] for label, _ in loops),
    }
