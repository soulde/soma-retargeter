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
    model.gravity = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=model.device)
    labels = list(model.joint_label)
    q_starts = model.joint_q_start.numpy()
    qd_starts = model.joint_qd_start.numpy()
    joint_ids = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(labels)}
    coordinate_starts = resolve_joint_coordinate_indices(labels, q_starts, csv_joint_names)
    for name in csv_joint_names:
        if int(model.joint_type.numpy()[joint_ids[name]]) != int(newton.JointType.REVOLUTE):
            raise ValueError(f"CSV coordinate {name!r} is not a scalar revolute joint")
    velocity_starts = np.asarray(
        [int(qd_starts[joint_ids[name]]) for name in csv_joint_names], dtype=np.int64
    )

    # Preserve warm-started passive coordinates but prescribe root and all CSV
    # revolute coordinates exactly before every Newton step (no PD actuators).
    target_coordinates = np.concatenate((np.arange(7, dtype=np.int64), coordinate_starts))
    solver = newton.solvers.SolverMuJoCo(
        model, use_mujoco_cpu=True, iterations=100, integrator="implicitfast"
    )
    state_a, state_b = model.state(), model.state()
    control = model.control()
    base_qd = np.arange(6, dtype=np.int64)
    target_velocities = np.concatenate((base_qd, velocity_starts))
    source_targets = np.concatenate((frames[:, :7], frames[:, 7:]), axis=1)
    if source_targets.shape[1] != len(target_coordinates):
        raise ValueError("CSV joint values do not match the resolved Newton coordinates")

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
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

    def residual_from_state(state) -> float:
        joint_q = state.joint_q.numpy()
        mj_data.qpos[:] = mj_model.qpos0
        mj_joint_ids = {
            mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid): jid
            for jid in range(mj_model.njnt)
        }
        for model_joint_id, label in enumerate(labels):
            name = label.rsplit("/", 1)[-1]
            if name not in mj_joint_ids:
                continue
            mj_joint_id = mj_joint_ids[name]
            q_start = int(q_starts[model_joint_id])
            q_width = int(q_starts[model_joint_id + 1] - q_start)
            mj_start = int(mj_model.jnt_qposadr[mj_joint_id])
            mj_type = mj_model.jnt_type[mj_joint_id]
            mj_width = 7 if mj_type == mujoco.mjtJoint.mjJNT_FREE else (
                4 if mj_type == mujoco.mjtJoint.mjJNT_BALL else 1
            )
            if q_width == mj_width:
                if mj_type == mujoco.mjtJoint.mjJNT_FREE:
                    joint_kind = "free"
                elif mj_type == mujoco.mjtJoint.mjJNT_BALL:
                    joint_kind = "ball"
                else:
                    joint_kind = "scalar"
                mj_data.qpos[mj_start : mj_start + mj_width] = newton_q_to_mujoco_qpos_segment(
                    joint_q[q_start : q_start + q_width], joint_kind
                )
        mujoco.mj_forward(mj_model, mj_data)
        return max(
            float(np.linalg.norm(mj_data.site_xpos[a] - mj_data.site_xpos[b]))
            for a, b in site_pairs
        )

    frame_q = np.empty((len(frames), model.joint_coord_count), dtype=np.float32)
    residuals = np.empty(len(frames), dtype=np.float32)
    converged = np.zeros(len(frames), dtype=bool)
    for frame_index, target in enumerate(source_targets):
        best_state: tuple[np.ndarray, np.ndarray] | None = None
        best_residual = float("inf")

        def set_fixed_coordinates() -> None:
            joint_q = state_a.joint_q.numpy().copy()
            joint_q[target_coordinates] = target
            wp.copy(state_a.joint_q, wp.array(joint_q, dtype=wp.float32, device=model.device))
            joint_qd = state_a.joint_qd.numpy().copy()
            joint_qd[target_velocities] = 0.0
            wp.copy(state_a.joint_qd, wp.array(joint_qd, dtype=wp.float32, device=model.device))

        def step() -> None:
            nonlocal state_a, state_b
            solver.step(state_a, state_b, control, None, 1.0 / 1000.0)
            state_a, state_b = state_b, state_a

        def measure_fixed_state_residual() -> float:
            nonlocal best_state, best_residual
            # Measure after restoring the prescribed coordinates. This prevents
            # free-joint drift from being mistaken for a valid closure solution.
            set_fixed_coordinates()
            residual = residual_from_state(state_a)
            if residual < best_residual:
                best_residual = residual
                best_state = (
                    state_a.joint_q.numpy().copy(),
                    state_a.joint_qd.numpy().copy(),
                )
            return residual

        set_fixed_coordinates()
        initial_residual = measure_fixed_state_residual()
        if initial_residual <= constraint_tolerance_m:
            result = ConstraintStepResult(0, initial_residual, True)
        else:
            result = iterate_constraint_steps(
                set_fixed_coordinates,
                step,
                measure_fixed_state_residual,
                max_iterations=max_constraint_iterations,
                tolerance=constraint_tolerance_m,
            )
        # Keep the best closed state found, rather than exporting a later step
        # that may have drifted farther from the closure constraints.
        if best_state is not None:
            wp.copy(state_a.joint_q, wp.array(best_state[0], dtype=wp.float32, device=model.device))
            wp.copy(state_a.joint_qd, wp.array(best_state[1], dtype=wp.float32, device=model.device))
        frame_q[frame_index] = state_a.joint_q.numpy()
        residuals[frame_index] = best_residual
        converged[frame_index] = residuals[frame_index] <= constraint_tolerance_m
        if frame_index % 100 == 0 or frame_index == len(frames) - 1:
            print(
                f"[Newton closed-chain] frame={frame_index}/{len(frames)} "
                f"iterations={result.iterations} residual={residuals[frame_index]:.6g}m "
                f"converged={converged[frame_index]}",
                flush=True,
            )

    body_names_all = [label.rsplit("/", 1)[-1] for label in model.body_label]
    body_ids = [i for i, name in enumerate(body_names_all) if name != "world"]
    body_names = [body_names_all[i] for i in body_ids]
    body_pos, body_quat = [], []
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
