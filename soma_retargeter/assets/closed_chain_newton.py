"""Newton stepping helpers for exporting closed-chain robot motions."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ConstraintStepResult:
    iterations: int
    residual: float
    converged: bool


def infer_input_fps(csv_path: str | Path) -> float:
    """Infer an ``_<fps>hz`` filename marker, defaulting to 30 Hz."""
    match = re.search(r"_(\d+(?:\.\d+)?)hz$", Path(csv_path).stem, flags=re.IGNORECASE)
    return float(match.group(1)) if match else 30.0


def resolve_joint_coordinate_indices(
    joint_labels: list[str], joint_q_start: np.ndarray, requested_names: list[str]
) -> np.ndarray:
    """Map CSV joint names to Newton q-coordinate starts, independent of order."""
    starts = np.asarray(joint_q_start, dtype=np.int64)
    if starts.shape != (len(joint_labels) + 1,):
        raise ValueError("joint_q_start must contain one start offset per joint plus the terminal offset")
    by_name = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(joint_labels)}
    indices = []
    for name in requested_names:
        if name not in by_name:
            raise ValueError(f"CSV joint {name!r} is missing from the Newton model")
        indices.append(int(starts[by_name[name]]))
    if len(set(requested_names)) != len(requested_names):
        raise ValueError("CSV joint names must be unique")
    return np.asarray(indices, dtype=np.int64)


def validate_closed_chain_csv_joint_names(joint_names: list[str]) -> None:
    """Validate the 12 actively commanded coordinates required by this target."""
    if len(joint_names) != 12:
        raise ValueError(
            f"Expected 12 active scalar joints in closed-chain CSV, got {len(joint_names)}"
        )
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("Closed-chain CSV joint names must be unique")


def newton_q_to_mujoco_qpos_segment(values: np.ndarray, joint_type: str) -> np.ndarray:
    """Convert Newton xyzw quaternions to MuJoCo qpos wxyz ordering."""
    values = np.asarray(values)
    if joint_type == "free":
        if values.shape != (7,):
            raise ValueError("A free-joint segment must contain 3 translation and 4 quaternion values")
        return values[[0, 1, 2, 6, 3, 4, 5]]
    if joint_type == "ball":
        if values.shape != (4,):
            raise ValueError("A ball-joint segment must contain 4 quaternion values")
        return values[[3, 0, 1, 2]]
    return values.copy()


def iterate_constraint_steps(
    set_fixed_coordinates: Callable[[], None],
    step: Callable[[], None],
    position_residual: Callable[[], float],
    *,
    max_iterations: int,
    tolerance: float,
) -> ConstraintStepResult:
    """Reapply prescribed coordinates and step Newton until closure converges.

    Coordinates not written by ``set_fixed_coordinates`` remain solver-owned,
    so passive ball-joint state carries forward between iterations.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    residual = float("inf")
    for iteration in range(1, max_iterations + 1):
        set_fixed_coordinates()
        step()
        residual = float(position_residual())
        if residual <= tolerance:
            return ConstraintStepResult(iteration, residual, True)
    return ConstraintStepResult(max_iterations, residual, False)


def step_mujoco_closed_chain_frame(
    model,
    data,
    fixed_qpos_indices: np.ndarray,
    fixed_dof_indices: np.ndarray,
    target_qpos: np.ndarray,
    site_pairs: list[tuple[int, int]],
    limited_ball_joints: list[int] | None = None,
    *,
    max_iterations: int,
    tolerance: float,
) -> ConstraintStepResult:
    """Step a MuJoCo closed chain while prescribing root and active coordinates."""
    import mujoco
    from scipy.spatial.transform import Rotation

    fixed_qpos_indices = np.asarray(fixed_qpos_indices, dtype=np.int64)
    fixed_dof_indices = np.asarray(fixed_dof_indices, dtype=np.int64)
    target_qpos = np.asarray(target_qpos, dtype=np.float64)
    if fixed_qpos_indices.shape != target_qpos.shape:
        raise ValueError("fixed_qpos_indices and target_qpos must have matching shapes")
    if max_iterations < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("max_iterations and tolerance must be positive")
    if not site_pairs:
        raise ValueError("At least one closed-chain site pair is required")
    limited_ball_joints = list(limited_ball_joints or [])

    def project_ball_limits() -> None:
        for joint_id in limited_ball_joints:
            if not model.jnt_limited[joint_id]:
                continue
            start = int(model.jnt_qposadr[joint_id])
            q0 = model.qpos0[start:start + 4]
            q = data.qpos[start:start + 4]
            reference = Rotation.from_quat(q0[[1, 2, 3, 0]])
            current = Rotation.from_quat(q[[1, 2, 3, 0]])
            relative = reference.inv() * current
            angle = float(relative.magnitude())
            lower, upper = model.jnt_range[joint_id]
            if angle > upper:
                projected = reference * Rotation.from_rotvec(relative.as_rotvec() * (upper / angle))
                xyzw = projected.as_quat()
                data.qpos[start:start + 4] = xyzw[[3, 0, 1, 2]]
            elif angle < lower:
                # Ball-joint ranges are normally [0, upper]; a positive lower
                # bound has no unique nearest orientation at the identity.
                raise ValueError(f"Ball joint {joint_id} has unsupported positive lower limit {lower}")

    best_state: tuple[np.ndarray, np.ndarray] | None = None
    best_residual = float("inf")

    def set_fixed_coordinates() -> None:
        data.qpos[fixed_qpos_indices] = target_qpos
        data.qvel[fixed_dof_indices] = 0.0

    def position_residual() -> float:
        nonlocal best_state, best_residual
        set_fixed_coordinates()
        project_ball_limits()
        mujoco.mj_forward(model, data)
        residual = max(
            float(np.linalg.norm(data.site_xpos[a] - data.site_xpos[b]))
            for a, b in site_pairs
        )
        if residual < best_residual:
            best_residual = residual
            best_state = (data.qpos.copy(), data.qvel.copy())
        return residual

    def step() -> None:
        set_fixed_coordinates()
        mujoco.mj_step(model, data)
        project_ball_limits()

    initial_residual = position_residual()
    if initial_residual <= tolerance:
        result = ConstraintStepResult(0, initial_residual, True)
    else:
        result = iterate_constraint_steps(
            set_fixed_coordinates,
            step,
            position_residual,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
    if best_state is not None:
        data.qpos[:] = best_state[0]
        data.qvel[:] = best_state[1]
        set_fixed_coordinates()
        mujoco.mj_forward(model, data)
    return ConstraintStepResult(result.iterations, best_residual, best_residual <= tolerance)


def convert_closed_chain_csv_to_npz(
    csv_path: str | Path,
    npz_path: str | Path,
    robot_type: str,
    *,
    input_fps: float,
    output_fps: float,
    max_constraint_iterations: int = 100,
    constraint_tolerance_m: float = 1e-4,
) -> None:
    """Simulate closed-chain closure with fixed CSV coordinates and export AMP state."""
    import mujoco
    import newton
    import warp as wp
    from scipy.spatial.transform import Rotation

    from soma_retargeter.assets.beyondmimic_npz import (
        finite_difference,
        quaternion_angular_velocity,
        resample_motion,
    )
    from soma_retargeter.io.csv import load_csv
    from soma_retargeter.pipelines import utils as pipeline_utils

    with open(csv_path, newline="", encoding="utf-8") as stream:
        csv_header = next(csv.reader(stream))
    if len(csv_header) < 8:
        raise ValueError("Closed-chain CSV must contain root pose and joint columns")
    csv_joint_names = [name.removesuffix("_dof") for name in csv_header[7:]]
    validate_closed_chain_csv_joint_names(csv_joint_names)
    if not np.isfinite(input_fps) or input_fps <= 0 or not np.isfinite(output_fps) or output_fps <= 0:
        raise ValueError("Input and output frame rates must be positive finite values")

    frames = np.asarray(load_csv(str(csv_path), fps=input_fps).data, dtype=np.float32)
    frames = resample_motion(frames, input_fps, output_fps)
    xml_path = pipeline_utils.get_target_asset_path(robot_type)["xml_path"]
    builder = newton.ModelBuilder()
    builder.add_mjcf(xml_path, enable_self_collisions=False)
    model = builder.finalize(device="cpu")
    labels = list(model.joint_label)
    q_starts = model.joint_q_start.numpy()
    joint_ids = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(labels)}
    for name in csv_joint_names:
        if int(model.joint_type.numpy()[joint_ids[name]]) != int(newton.JointType.REVOLUTE):
            raise ValueError(f"CSV coordinate {name!r} is not a scalar revolute joint")

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.gravity[:] = 0.0
    mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    mj_model.opt.timestep = 1.0 / 1000.0
    mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mj_joint_ids = {
        mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid): jid
        for jid in range(mj_model.njnt)
    }
    free_joint_ids = np.flatnonzero(mj_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free_joint_ids) != 1:
        raise ValueError(f"Expected one floating root joint, found {len(free_joint_ids)}")
    root_joint_id = int(free_joint_ids[0])
    root_qpos_start = int(mj_model.jnt_qposadr[root_joint_id])
    root_dof_start = int(mj_model.jnt_dofadr[root_joint_id])
    active_mj_joint_ids = [mj_joint_ids[name] for name in csv_joint_names]
    if any(mj_model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE for jid in active_mj_joint_ids):
        raise ValueError("Closed-chain CSV coordinates must map to MuJoCo hinge joints")
    active_qpos = np.asarray([mj_model.jnt_qposadr[jid] for jid in active_mj_joint_ids], dtype=np.int64)
    active_dofs = np.asarray([mj_model.jnt_dofadr[jid] for jid in active_mj_joint_ids], dtype=np.int64)
    fixed_qpos_indices = np.concatenate((np.arange(root_qpos_start, root_qpos_start + 7), active_qpos))
    fixed_dof_indices = np.concatenate((np.arange(root_dof_start, root_dof_start + 6), active_dofs))

    site_pairs = []
    for equality_id in range(mj_model.neq):
        if mj_model.eq_type[equality_id] == mujoco.mjtEq.mjEQ_CONNECT:
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_id)
            site_a = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_a_site")
            site_b = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_b_site")
            if site_a < 0 or site_b < 0:
                raise ValueError(f"Equality {name!r} is missing its named endpoint sites")
            site_pairs.append((site_a, site_b))
    if not site_pairs:
        raise ValueError("Closed-chain MJCF has no connect equalities to validate")
    limited_ball_joint_ids = [
        jid for jid in range(mj_model.njnt)
        if mj_model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_BALL and mj_model.jnt_limited[jid]
    ]

    frame_q = np.empty((len(frames), model.joint_coord_count), dtype=np.float32)
    residuals = np.empty(len(frames), dtype=np.float32)
    converged = np.zeros(len(frames), dtype=bool)
    initial_newton_q = model.joint_q.numpy().copy()
    previous_target_qpos = None
    for frame_index, frame in enumerate(frames):
        # Each resampled frame is a static constraint solve, not a physical
        # trajectory integration. Clear passive momentum and warm-start
        # accelerations so numerical error cannot accumulate across frames.
        mj_data.qvel[:] = 0.0
        mj_data.qacc_warmstart[:] = 0.0
        target_qpos = np.concatenate((
            frame[:7][[0, 1, 2, 6, 3, 4, 5]],
            frame[7:],
        ))
        # Ramp prescribed motion in small increments. A direct per-frame jump
        # can inject huge accelerations into the passive rods near a limit.
        if previous_target_qpos is None:
            targets = [target_qpos]
        else:
            max_joint_delta = float(np.max(np.abs(target_qpos[7:] - previous_target_qpos[7:])))
            root_rotation_delta = float((
                Rotation.from_quat(previous_target_qpos[3:7][[1, 2, 3, 0]]).inv()
                * Rotation.from_quat(target_qpos[3:7][[1, 2, 3, 0]])
            ).magnitude())
            subdivisions = max(
                1,
                int(np.ceil(max(max_joint_delta / 0.05, root_rotation_delta / np.deg2rad(5.0)))),
            )
            targets = []
            q0 = previous_target_qpos[3:7].copy()
            q1 = target_qpos[3:7].copy()
            if np.dot(q0, q1) < 0:
                q1 *= -1
            for substep in range(1, subdivisions + 1):
                alpha = substep / subdivisions
                intermediate = previous_target_qpos + alpha * (target_qpos - previous_target_qpos)
                q = (1 - alpha) * q0 + alpha * q1
                intermediate[3:7] = q / np.linalg.norm(q)
                targets.append(intermediate)
        result = None
        for prescribed in targets:
            result = step_mujoco_closed_chain_frame(
                mj_model,
                mj_data,
                fixed_qpos_indices,
                fixed_dof_indices,
                prescribed,
                site_pairs,
                limited_ball_joints=limited_ball_joint_ids,
                max_iterations=max_constraint_iterations,
                tolerance=constraint_tolerance_m,
            )
            if not result.converged:
                break
        previous_target_qpos = target_qpos
        assert result is not None
        if not result.converged:
            raise RuntimeError(
                f"Closed-chain resampling failed with native MuJoCo limits at frame {frame_index}; "
                f"residual {result.residual:.6g} m (tolerance {constraint_tolerance_m:.6g} m)"
            )

        newton_q = initial_newton_q.copy()
        for model_joint_id, label in enumerate(labels):
            name = label.rsplit("/", 1)[-1]
            mj_joint_id = mj_joint_ids.get(name)
            if mj_joint_id is None:
                continue
            newton_start = int(q_starts[model_joint_id])
            newton_width = int(q_starts[model_joint_id + 1] - newton_start)
            mj_start = int(mj_model.jnt_qposadr[mj_joint_id])
            mj_type = mj_model.jnt_type[mj_joint_id]
            mj_width = 7 if mj_type == mujoco.mjtJoint.mjJNT_FREE else (
                4 if mj_type == mujoco.mjtJoint.mjJNT_BALL else 1
            )
            if newton_width != mj_width:
                continue
            qpos_segment = mj_data.qpos[mj_start:mj_start + mj_width]
            if mj_type == mujoco.mjtJoint.mjJNT_FREE:
                newton_q[newton_start:newton_start + 7] = qpos_segment[[0, 1, 2, 4, 5, 6, 3]]
            elif mj_type == mujoco.mjtJoint.mjJNT_BALL:
                newton_q[newton_start:newton_start + 4] = qpos_segment[[1, 2, 3, 0]]
            else:
                newton_q[newton_start] = qpos_segment[0]
        frame_q[frame_index] = newton_q
        residuals[frame_index] = result.residual
        converged[frame_index] = result.converged
        if frame_index % 100 == 0 or frame_index == len(frames) - 1:
            print(
                f"[MuJoCo closed-chain] frame={frame_index}/{len(frames)} "
                f"iterations={result.iterations} residual={residuals[frame_index]:.6g}m "
                f"converged={converged[frame_index]}",
                flush=True,
            )

    body_names_all = [label.rsplit("/", 1)[-1] for label in model.body_label]
    body_ids = [i for i, name in enumerate(body_names_all) if name != "world"]
    body_names = [body_names_all[i] for i in body_ids]
    body_pos, body_quat = [], []
    state_a = model.state()
    for q_frame in frame_q:
        newton.eval_fk(
            model,
            wp.array(q_frame, dtype=wp.float32, device=model.device),
            wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device),
            state_a,
        )
        body_q = state_a.body_q.numpy()[body_ids]
        body_pos.append(body_q[:, :3].copy())
        body_quat.append(body_q[:, 3:7].copy())
    body_pos = np.asarray(body_pos, dtype=np.float32)
    body_quat_xyzw = np.asarray(body_quat, dtype=np.float32)
    body_quat_wxyz = body_quat_xyzw[..., [3, 0, 1, 2]]

    # Full named state excludes the floating root and the four equality-only
    # connector joints; it includes all 16 scalar joints and four physical rods.
    rsi_names, rsi_types, pos_offsets, vel_offsets = [], [], [0], [0]
    rsi_pos_frames, rsi_vel_frames = [], []
    for i, label in enumerate(labels):
        name = label.rsplit("/", 1)[-1]
        if not name.endswith("_joint") or name == "root":
            continue
        kind = int(model.joint_type.numpy()[i])
        if kind not in (int(newton.JointType.REVOLUTE), int(newton.JointType.BALL)):
            continue
        q_start, q_stop = int(q_starts[i]), int(q_starts[i + 1])
        positions = frame_q[:, q_start:q_stop].copy()
        if kind == int(newton.JointType.BALL):
            positions = positions[:, [3, 0, 1, 2]]
            joint_type, pos_width, vel_width = "ball", 4, 3
        else:
            joint_type, pos_width, vel_width = "hinge", 1, 1
        rsi_names.append(name)
        rsi_types.append(joint_type)
        pos_offsets.append(pos_offsets[-1] + pos_width)
        vel_offsets.append(vel_offsets[-1] + vel_width)
        rsi_pos_frames.append(positions)
        if joint_type == "hinge":
            rsi_vel_frames.append(finite_difference(positions, output_fps))
        else:
            # Ball angular rates are measured from the simulated quaternion path.
            rsi_vel_frames.append(quaternion_angular_velocity(frame_q[:, q_start:q_stop], output_fps))
    rsi_joint_pos = np.concatenate(rsi_pos_frames, axis=1).astype(np.float32)
    rsi_joint_vel = np.concatenate(rsi_vel_frames, axis=1).astype(np.float32)

    amp_names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
    ]
    amp_indices = resolve_joint_coordinate_indices(labels, q_starts, amp_names)
    amp_pos = frame_q[:, amp_indices]
    amp_vel = finite_difference(amp_pos, output_fps)
    valid_frames = converged & np.isfinite(residuals)
    transition_valid = valid_frames[:-1] & valid_frames[1:]
    body_lin_vel = finite_difference(body_pos, output_fps)
    body_ang_vel = np.stack(
        [quaternion_angular_velocity(body_quat_xyzw[:, i], output_fps) for i in range(len(body_names))],
        axis=1,
    )
    Path(npz_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        schema_version=np.asarray("named-joints-v1"),
        quaternion_order=np.asarray("wxyz"),
        fps=np.float32(output_fps),
        joint_pos=amp_pos,
        joint_vel=amp_vel,
        joint_names=np.asarray(amp_names),
        joint_types=np.asarray(["hinge"] * len(amp_names)),
        joint_pos_offsets=np.arange(len(amp_names) + 1, dtype=np.int64),
        joint_vel_offsets=np.arange(len(amp_names) + 1, dtype=np.int64),
        rsi_joint_names=np.asarray(rsi_names),
        rsi_joint_types=np.asarray(rsi_types),
        rsi_joint_pos_offsets=np.asarray(pos_offsets, dtype=np.int64),
        rsi_joint_vel_offsets=np.asarray(vel_offsets, dtype=np.int64),
        rsi_joint_pos=rsi_joint_pos,
        rsi_joint_vel=rsi_joint_vel,
        body_names=np.asarray(body_names),
        body_pos_w=body_pos,
        body_quat_w=body_quat_wxyz,
        body_lin_vel_w=body_lin_vel,
        body_ang_vel_w=body_ang_vel,
        closed_chain_position_residual_m=residuals,
        closed_chain_converged=valid_frames,
        closed_chain_transition_valid=transition_valid,
        closed_chain_tolerance_m=np.float32(constraint_tolerance_m),
    )
