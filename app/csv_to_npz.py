#!/usr/bin/env python3
"""Convert retargeted CSV motion to an xyzw NPZ or legacy BeyondMimic wxyz NPZ."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import newton
import warp as wp

from soma_retargeter.io.csv import get_csv_profile_for_target, load_csv
from soma_retargeter.assets.beyondmimic_npz import (
    finite_difference, quaternion_angular_velocity, resample_motion, save_npz,
)
from soma_retargeter.assets.closed_chain_newton import infer_input_fps
from soma_retargeter.pipelines import utils as pipeline_utils
from soma_retargeter.pipelines.feasibility_report import (
    build_feasibility_report,
    write_feasibility_report,
)
from soma_retargeter.pipelines.robot_feasibility import (
    ClosedChainProjector,
    load_closed_chain_model,
)
from soma_retargeter.robotics.robot_registry import get_robot_asset_root


def convert_csv_to_npz(csv_path: str | Path, npz_path: str | Path, robot_type: str,
                       input_fps: float | None = None, output_fps: float | None = None,
                       out_beyondmimic: bool = False,
                       closure_iterations: int = 100,
                       closure_tolerance_m: float = 1e-4,
                       feasibility_config: dict | None = None) -> None:
    """Export motion tensors and, when applicable, a feasibility sidecar.

    Quaternion arrays use xyzw by default. Set ``out_beyondmimic`` to retain
    the legacy BeyondMimic ``body_quat_w`` field in wxyz order.
    """
    input_fps = infer_input_fps(csv_path) if input_fps is None else input_fps
    output_fps = input_fps if output_fps is None else output_fps
    if robot_type == "parallel_closed_chain_16dof":
        if out_beyondmimic:
            raise ValueError("Closed-chain AMP export uses the named-joints wxyz schema, not BeyondMimic")
        from soma_retargeter.assets.closed_chain_newton import convert_closed_chain_csv_to_npz

        convert_closed_chain_csv_to_npz(
            csv_path,
            npz_path,
            robot_type,
            input_fps=input_fps,
            output_fps=output_fps,
            max_constraint_iterations=closure_iterations,
            constraint_tolerance_m=closure_tolerance_m,
        )
        return

    csv_profile = get_csv_profile_for_target(robot_type)
    buffer = load_csv(str(csv_path), fps=input_fps, csv_profile=csv_profile)
    frames = np.asarray(buffer.data, dtype=np.float32)
    frames = resample_motion(frames, input_fps, output_fps)

    builder = pipeline_utils.create_robot_builder(robot_type)
    model = builder.finalize()
    if frames.shape[1] != model.joint_coord_count:
        raise ValueError(f"CSV has {frames.shape[1] - 7} joints, but model expects {model.joint_coord_count - 7}")

    body_pos, body_quat = [], []
    state = model.state()
    zero_qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    for frame in frames:
        q = wp.array(frame, dtype=wp.float32)
        newton.eval_fk(model, q, wp.array(zero_qd, dtype=wp.float32), state)
        body_q = state.body_q.numpy().copy()
        body_pos.append(body_q[:, :3])
        body_quat.append(body_q[:, 3:7])

    body_pos = np.asarray(body_pos, dtype=np.float32)
    body_quat_xyzw = np.asarray(body_quat, dtype=np.float32)
    joint_pos = frames[:, 7:]
    joint_vel = finite_difference(joint_pos, output_fps)
    body_lin_vel = finite_difference(body_pos, output_fps)
    body_ang_vel = np.stack(
        [quaternion_angular_velocity(body_quat_xyzw[:, i], output_fps)
         for i in range(body_quat_xyzw.shape[1])], axis=1)
    body_names = [str(label).rsplit("/", 1)[-1] for label in builder.body_label]
    # CSV headers describe the exported DoF order; Newton also contains fixed
    # joints (for example toe/wrist links), so builder.joint_label is not a
    # one-to-one list of the 29 coordinates in joint_pos.
    if csv_profile is not None:
        joint_names = csv_profile["joint_orders"]["retargeting_csv"]
    else:
        with open(csv_path, newline="", encoding="utf-8") as stream:
            csv_header = next(csv.reader(stream))
        joint_names = [str(name).removesuffix("_dof") for name in csv_header[7:]]
    save_npz(npz_path, fps=output_fps, joint_pos=joint_pos, joint_vel=joint_vel,
             body_pos_w=body_pos, body_quat_xyzw=body_quat_xyzw,
             body_lin_vel_w=body_lin_vel, body_ang_vel_w=body_ang_vel,
             joint_names=joint_names, body_names=body_names,
             out_beyondmimic=out_beyondmimic)

    physical_model = load_closed_chain_model(
        model, robot_type, get_robot_asset_root(robot_type), {}
    )
    physical_q = None
    projected_delta = None
    if physical_model is not None and len(frames):
        projector = ClosedChainProjector(
            model,
            physical_model,
            coordinate_weight=(feasibility_config or {}).get("projection_coordinate_weight", 1.0),
            joint_limit_weight=(feasibility_config or {}).get("projection_nullspace_weight", 0.1),
            iterations=(feasibility_config or {}).get("projection_iterations", 48),
            actuator_coordinate_limits=(feasibility_config or {}).get("actuator_coordinate_limits", {}),
            ftol=(feasibility_config or {}).get("projection_ftol", 1e-7),
        )
        physical_q = []
        projected_delta = []
        closed_seed = None
        for frame in frames:
            projected_frame, closed_frame, _ = projector.project(frame, closed_seed)
            projected_delta.append(float(np.linalg.norm(projected_frame - frame)))
            physical_q.append(closed_frame)
            closed_seed = closed_frame
        physical_q = np.asarray(physical_q, dtype=np.float32)
        projected_delta = np.asarray(projected_delta, dtype=np.float32)

    sample_times = np.arange(len(frames), dtype=np.float64) / float(output_fps)
    thresholds = (feasibility_config or {}).get("thresholds", {})
    report = build_feasibility_report(
        model,
        frames,
        sample_times,
        actuator_coordinate_limits=(feasibility_config or {}).get("actuator_coordinate_limits", {}),
        closed_model=physical_model,
        closed_joint_q=physical_q,
        thresholds=thresholds,
        projected_joint_delta=projected_delta,
        additional_metrics=(feasibility_config or {}).get("additional_metrics"),
    )
    report["robot"] = robot_type
    report["source_csv"] = str(Path(csv_path))
    report["motion_npz"] = str(Path(npz_path))
    report["fps"] = float(output_fps)
    write_feasibility_report(Path(npz_path).with_suffix(".feasibility.json"), report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--robot", required=True, choices=pipeline_utils.get_registered_targets())
    parser.add_argument("--input-fps", type=float,
                        help="Input FPS; inferred from a trailing _<fps>hz filename marker when omitted")
    parser.add_argument("--output-fps", type=float)
    parser.add_argument(
        "--out-beyondmimic", action="store_true",
        help="Write BeyondMimic's body_quat_w field in wxyz order (default: body_quat_xyzw).",
    )
    parser.add_argument("--closure-iterations", type=int, default=100,
                        help="Maximum Newton constraint steps per closed-chain output frame")
    parser.add_argument("--closure-tolerance-m", type=float, default=1e-4,
                        help="Closed-chain site-position residual threshold for a valid frame")
    parser.add_argument("--feasibility-config", type=Path,
                        help="Optional JSON file with feasibility thresholds and actuator coordinate limits")
    args = parser.parse_args()
    config = json.loads(args.feasibility_config.read_text()) if args.feasibility_config else None
    convert_csv_to_npz(args.csv, args.npz, args.robot, args.input_fps, args.output_fps,
                       out_beyondmimic=args.out_beyondmimic,
                       closure_iterations=args.closure_iterations,
                       closure_tolerance_m=args.closure_tolerance_m,
                       feasibility_config=config)


if __name__ == "__main__":
    main()
