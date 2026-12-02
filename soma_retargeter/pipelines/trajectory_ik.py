# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-sequence temporal refinement over closed-chain feasible frame poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import newton
from scipy.spatial.transform import Rotation


@dataclass
class TrajectorySolveResult:
    """Full-length sequence and diagnostics returned by the trajectory pass."""

    joint_q: np.ndarray
    closed_joint_q: np.ndarray
    frame_metrics: list[dict]
    temporal_metrics: dict[str, np.ndarray]
    sweep_count: int


def compute_temporal_metrics(model, joint_q, sample_times):
    """Compute scalar and ball-joint velocities/accelerations using actual times."""
    values = np.asarray(joint_q, dtype=np.float64)
    times = np.asarray(sample_times, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != model.joint_coord_count:
        raise ValueError(f"joint_q must have shape (frames, {model.joint_coord_count})")
    if times.shape != (len(values),) or not np.all(np.isfinite(times)):
        raise ValueError("sample_times must be a finite timestamp for every frame")
    if len(times) > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("sample_times must be strictly increasing")

    kinds = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    starts = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
    scalar_types = {int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC),
                    int(newton.JointType.DISTANCE)}
    scalar_indices = [int(starts[i]) for i, kind in enumerate(kinds) if kind in scalar_types]
    ball_starts = [int(starts[i]) for i, kind in enumerate(kinds)
                   if kind == int(newton.JointType.BALL)]
    dt = np.diff(times)
    scalar_velocity = (np.diff(values[:, scalar_indices], axis=0) / dt[:, None]
                       if len(values) > 1 and scalar_indices else np.zeros((max(0, len(values) - 1), 0)))
    scalar_acceleration = np.zeros((max(0, len(values) - 2), len(scalar_indices)), dtype=np.float64)
    for i in range(1, len(values) - 1):
        before, after = dt[i - 1], dt[i]
        v_before = (values[i, scalar_indices] - values[i - 1, scalar_indices]) / before
        v_after = (values[i + 1, scalar_indices] - values[i, scalar_indices]) / after
        scalar_acceleration[i - 1] = 2.0 * (v_after - v_before) / (before + after)

    ball_velocity = np.zeros((max(0, len(values) - 1), len(ball_starts), 3), dtype=np.float64)
    for i, interval in enumerate(dt):
        for j, start in enumerate(ball_starts):
            previous = Rotation.from_quat(values[i, start:start + 4])
            current = Rotation.from_quat(values[i + 1, start:start + 4])
            ball_velocity[i, j] = (previous.inv() * current).as_rotvec() / interval
    ball_acceleration = np.zeros((max(0, len(values) - 2), len(ball_starts), 3), dtype=np.float64)
    for i in range(1, len(values) - 1):
        before, after = dt[i - 1], dt[i]
        for j, start in enumerate(ball_starts):
            previous = Rotation.from_quat(values[i - 1, start:start + 4])
            current = Rotation.from_quat(values[i, start:start + 4])
            following = Rotation.from_quat(values[i + 1, start:start + 4])
            v_before = (previous.inv() * current).as_rotvec() / before
            v_after = (current.inv() * following).as_rotvec() / after
            ball_acceleration[i - 1, j] = 2.0 * (v_after - v_before) / (before + after)

    return {
        "sample_times": times.copy(),
        "scalar_joint_indices": np.asarray(scalar_indices, dtype=np.int32),
        "scalar_velocity": scalar_velocity,
        "scalar_acceleration": scalar_acceleration,
        "ball_joint_q_starts": np.asarray(ball_starts, dtype=np.int32),
        "ball_angular_velocity": ball_velocity,
        "ball_angular_acceleration": ball_acceleration,
        "max_scalar_speed": np.max(np.abs(scalar_velocity), axis=1) if scalar_velocity.shape[1] else np.zeros(len(scalar_velocity)),
        "max_scalar_acceleration": np.max(np.abs(scalar_acceleration), axis=1) if scalar_acceleration.shape[1] else np.zeros(len(scalar_acceleration)),
    }


class TrajectoryIKOptimizer:
    """Coordinate-descent trajectory solve using equality-projected frame IK.

    Each updated frame is solved against the original framewise retarget target
    and its current neighbors. Every accepted update goes through the same
    closed-chain equality projection, so temporal smoothing cannot bypass the
    physical model constraints. Input frame ordering and sample times are kept.
    """

    def __init__(self, projector, sweeps=2, velocity_weight=0.05,
                 acceleration_weight=0.0001):
        self.projector = projector
        self.sweeps = max(0, int(sweeps))
        self.velocity_weight = max(0.0, float(velocity_weight))
        self.acceleration_weight = max(0.0, float(acceleration_weight))

    def solve(self, position_targets, rotation_targets, initial_joint_q, sample_times):
        """Refine a complete sequence; target arguments are reserved for API parity.

        The `initial_joint_q` is the upstream framewise solution, which already
        encodes position and rotation target tracking. This implementation
        minimizes deviation from those complete frame poses while enforcing
        temporal and physical feasibility terms in the projector.
        """
        del position_targets, rotation_targets
        initial = np.asarray(initial_joint_q, dtype=np.float32)
        times = np.asarray(sample_times, dtype=np.float64)
        if initial.ndim != 2 or initial.shape[1] != self.projector.source_model.joint_coord_count:
            raise ValueError("initial_joint_q must be a full source-model trajectory")
        if times.shape != (len(initial),) or (len(times) > 1 and np.any(np.diff(times) <= 0.0)):
            raise ValueError("sample_times must be strictly increasing and match trajectory length")

        source_reference = initial.copy()
        source_values = initial.copy()
        nominal_interval = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        closed_values = []
        frame_metrics = []
        previous = None
        for source_q in source_values:
            projected, closed_q, metrics = self.projector.project(source_q, previous)
            source_values[len(closed_values)] = projected
            closed_values.append(closed_q)
            frame_metrics.append(metrics)
            previous = closed_q
        closed_values = np.asarray(closed_values, dtype=np.float32)

        for sweep in range(self.sweeps):
            order = range(len(source_values)) if sweep % 2 == 0 else range(len(source_values) - 1, -1, -1)
            for frame_idx in order:
                neighbors = {}
                before = after = None
                if frame_idx > 0:
                    neighbors["previous"] = closed_values[frame_idx - 1]
                    before = (times[frame_idx] - times[frame_idx - 1]) / nominal_interval
                if frame_idx + 1 < len(source_values):
                    neighbors["next"] = closed_values[frame_idx + 1]
                    after = (times[frame_idx + 1] - times[frame_idx]) / nominal_interval
                projected, closed_q, metrics = self.projector.project(
                    source_reference[frame_idx],
                    closed_values[frame_idx],
                    temporal_neighbors=neighbors,
                    interval_before=before,
                    interval_after=after,
                    velocity_weight=self.velocity_weight,
                    acceleration_weight=self.acceleration_weight,
                )
                source_values[frame_idx] = projected
                closed_values[frame_idx] = closed_q
                frame_metrics[frame_idx] = metrics

        temporal = compute_temporal_metrics(self.projector.closed_model, closed_values, times)
        return TrajectorySolveResult(source_values, closed_values, frame_metrics, temporal, self.sweeps)
