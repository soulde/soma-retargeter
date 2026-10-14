#!/usr/bin/env python3
"""Convert retargeted CSV motion to an xyzw NPZ or legacy BeyondMimic wxyz NPZ."""

from __future__ import annotations

import argparse
import csv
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


def convert_csv_to_npz(csv_path: str | Path, npz_path: str | Path, robot_type: str,
                       input_fps: float | None = None, output_fps: float | None = None,
                       out_beyondmimic: bool = False,
                       closure_iterations: int = 100,
                       closure_tolerance_m: float = 1e-4) -> None:
    """Load a retargeted CSV, evaluate Newton FK, and save motion tensors.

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
    args = parser.parse_args()
    convert_csv_to_npz(args.csv, args.npz, args.robot, args.input_fps, args.output_fps,
                       out_beyondmimic=args.out_beyondmimic,
                       closure_iterations=args.closure_iterations,
                       closure_tolerance_m=args.closure_tolerance_m)


if __name__ == "__main__":
    main()
