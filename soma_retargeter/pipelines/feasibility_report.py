# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-length robot-feasibility metrics and contiguous failure intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from soma_retargeter.pipelines.robot_feasibility import evaluate_robot_feasibility
from soma_retargeter.pipelines.trajectory_ik import compute_temporal_metrics


_DEFAULT_THRESHOLDS = {
    "joint_limit_violation": 0.0,
    "actuator_range_violation": 0.0,
    "loop_closure_error": 1e-5,
    "max_scalar_speed": None,
    "max_scalar_acceleration": None,
    "max_angular_speed": None,
    "max_angular_acceleration": None,
}


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _intervals(failures, sample_times):
    intervals = []
    start = None
    for index in range(len(failures) + 1):
        active = index < len(failures) and bool(failures[index])
        if active and start is None:
            start = index
        if not active and start is not None:
            end = index - 1
            reasons = sorted({reason for frame in failures[start:index] for reason in frame})
            intervals.append({
                "start_frame": start,
                "end_frame": end,
                "start_time": float(sample_times[start]),
                "end_time": float(sample_times[end]),
                "reasons": reasons,
            })
            start = None
    return intervals


def build_feasibility_report(model, joint_q, sample_times, *, actuator_coordinate_limits=None,
                             closed_model=None, closed_joint_q=None, thresholds=None,
                             temporal_metrics=None, projected_joint_delta=None,
                             additional_metrics=None):
    """Create JSON-ready metrics without changing or filtering the motion samples."""
    q = np.asarray(joint_q, dtype=np.float32)
    times = np.asarray(sample_times, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != model.joint_coord_count:
        raise ValueError(f"joint_q must have shape (frames, {model.joint_coord_count})")
    if times.shape != (len(q),) or not np.all(np.isfinite(times)):
        raise ValueError("sample_times must be finite and match the frame count")
    if len(times) > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("sample_times must be strictly increasing")
    limits = dict(_DEFAULT_THRESHOLDS)
    limits.update(thresholds or {})
    frame_count = len(q)
    numeric_valid = np.isfinite(q).all(axis=1)

    def evaluate_finite(eval_model, values, actuator_limits):
        if eval_model is None or values is None:
            return None
        values = np.asarray(values, dtype=np.float32)
        result = {
            "joint_limit_violation": np.full(frame_count, np.nan, dtype=np.float32),
            "actuator_range_violation": np.full(frame_count, np.nan, dtype=np.float32),
            "loop_closure_error": np.full(frame_count, np.nan, dtype=np.float32),
            "loop_residuals": np.full((frame_count, 0, 3), np.nan, dtype=np.float32),
            "loop_labels": (),
        }
        valid = numeric_valid & np.isfinite(values).all(axis=1)
        if np.any(valid):
            measured = evaluate_robot_feasibility(eval_model, values[valid], actuator_limits)
            for name in ("joint_limit_violation", "actuator_range_violation", "loop_closure_error"):
                result[name][valid] = measured[name]
            result["loop_residuals"] = np.full(
                (frame_count,) + measured["loop_residuals"].shape[1:], np.nan, dtype=np.float32
            )
            result["loop_residuals"][valid] = measured["loop_residuals"]
            result["loop_labels"] = measured["loop_labels"]
        return result

    source_metrics = evaluate_finite(
        model, q, actuator_coordinate_limits if closed_model is None else None
    )
    physical_metrics = evaluate_finite(closed_model, closed_joint_q, actuator_coordinate_limits)
    feasibility = physical_metrics if physical_metrics is not None else source_metrics
    if temporal_metrics is None and np.all(numeric_valid):
        temporal_metrics = compute_temporal_metrics(model, q, times)
    temporal_metrics = temporal_metrics or {}
    extra_metrics = {}
    for name, values in (additional_metrics or {}).items():
        values = np.asarray(values)
        if values.shape[0] != frame_count:
            raise ValueError(f"Additional metric {name!r} must have one value per frame")
        extra_metrics[name] = values
    failures = [[] for _ in range(frame_count)]
    for i in range(frame_count):
        if not numeric_valid[i]:
            failures[i].append("non_finite_output")
        if feasibility is not None:
            for key in ("joint_limit_violation", "actuator_range_violation", "loop_closure_error"):
                tolerance = limits.get(key)
                value = feasibility[key][i]
                if tolerance is not None and np.isfinite(value) and value > float(tolerance):
                    failures[i].append(key)

    temporal_frame_metrics = {
        "max_scalar_speed": np.zeros(frame_count, dtype=np.float64),
        "max_scalar_acceleration": np.zeros(frame_count, dtype=np.float64),
        "max_angular_speed": np.zeros(frame_count, dtype=np.float64),
        "max_angular_acceleration": np.zeros(frame_count, dtype=np.float64),
    }
    if temporal_metrics:
        speed = np.asarray(temporal_metrics.get("max_scalar_speed", []), dtype=np.float64)
        angular_velocity = np.asarray(temporal_metrics.get("ball_angular_velocity", np.zeros((0, 0, 3))))
        angular_speed = np.max(np.abs(angular_velocity), axis=(1, 2)) if angular_velocity.size else np.zeros(0)
        for edge_idx in range(min(len(speed), max(0, frame_count - 1))):
            temporal_frame_metrics["max_scalar_speed"][edge_idx + 1] = speed[edge_idx]
        for edge_idx in range(min(len(angular_speed), max(0, frame_count - 1))):
            temporal_frame_metrics["max_angular_speed"][edge_idx + 1] = angular_speed[edge_idx]
        acceleration = np.asarray(temporal_metrics.get("max_scalar_acceleration", []), dtype=np.float64)
        angular_acceleration_values = np.asarray(temporal_metrics.get("ball_angular_acceleration", np.zeros((0, 0, 3))))
        angular_acceleration = np.max(np.abs(angular_acceleration_values), axis=(1, 2)) if angular_acceleration_values.size else np.zeros(0)
        for center_idx in range(min(len(acceleration), max(0, frame_count - 2))):
            temporal_frame_metrics["max_scalar_acceleration"][center_idx + 1] = acceleration[center_idx]
        for center_idx in range(min(len(angular_acceleration), max(0, frame_count - 2))):
            temporal_frame_metrics["max_angular_acceleration"][center_idx + 1] = angular_acceleration[center_idx]
        for key, values in temporal_frame_metrics.items():
            tolerance = limits.get(key)
            if tolerance is not None:
                for idx, value in enumerate(values):
                    if value > float(tolerance):
                        failures[idx].append(key)
    for key, values in extra_metrics.items():
        tolerance = limits.get(key)
        if tolerance is not None:
            for idx, value in enumerate(values):
                if np.isfinite(value) and value > float(tolerance):
                    failures[idx].append(key)

    frame_records = []
    for i in range(frame_count):
        row = {
            "frame": i,
            "time": float(times[i]),
            "numeric_valid": bool(numeric_valid[i]),
            "failure_reasons": sorted(set(failures[i])),
        }
        if source_metrics is not None:
            for key in ("joint_limit_violation", "actuator_range_violation", "loop_closure_error"):
                row[f"source_{key}"] = source_metrics[key][i]
        if physical_metrics is not None:
            for key in ("joint_limit_violation", "actuator_range_violation", "loop_closure_error"):
                row[f"physical_{key}"] = physical_metrics[key][i]
        for key, values in temporal_frame_metrics.items():
            row[key] = values[i]
        if projected_joint_delta is not None:
            row["projected_joint_delta"] = np.asarray(projected_joint_delta)[i]
        for key, values in extra_metrics.items():
            row[key] = values[i]
        frame_records.append(row)

    return _json_value({
        "schema_version": 1,
        "frame_count": frame_count,
        "sample_times": times,
        "thresholds": limits,
        "loop_labels": feasibility["loop_labels"] if feasibility is not None else (),
        "frames": frame_records,
        "failure_intervals": _intervals(failures, times),
        "source_metrics": source_metrics,
        "physical_metrics": physical_metrics,
        "temporal_metrics": temporal_metrics,
        "additional_metrics": extra_metrics,
    })


def write_feasibility_report(path, report):
    """Write a stable, strict-JSON feasibility sidecar."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_value(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
