"""Compare CPU projected IK speed and tracking on the same short real clip."""

import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import time
import types

import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.pipelines import closed_chain_ik, utils
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.robot_registry import register_robots_path
from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source


def evaluate(skeleton, short, config, solver_class):
    original = closed_chain_ik.ProjectedIKSolver
    closed_chain_ik.ProjectedIKSolver = solver_class
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pipeline = SomaRetargetingPipeline(skeleton, "soma", "parallel_closed_chain_16dof", config)
            pipeline.add_input_motions([short], [get_view_transform_for_source("soma", "Mujoco")], True)
            start = time.perf_counter()
            rows = np.asarray(pipeline.execute()[0].data)
            elapsed = time.perf_counter()-start
    finally:
        closed_chain_ik.ProjectedIKSolver = original
    model = pipeline.ik_model
    state = model.state()
    zero = wp.zeros(model.joint_dof_count, dtype=wp.float32)
    errors, angles, closure, foot_points, foot_rotations = [], [], [], [], []
    kin = closed_chain_ik.ConstrainedKinematics(
        mujoco.MjModel.from_xml_path(str(utils.get_target_asset_path("parallel_closed_chain_16dof")["xml_path"])),
        config["closed_chain_ik"]["active_joint_names"])
    starts = model.joint_q_start.numpy()
    names = [name.rsplit("/", 1)[-1] for name in model.joint_label]
    mapping = [(names.index(mujoco.mj_id2name(kin.model, mujoco.mjtObj.mjOBJ_JOINT, j)),
                int(kin.model.jnt_qposadr[j])) for j in range(kin.model.njnt)]
    skip = config["num_initialization_frames"] + config["num_stabilization_frames"]
    for frame, row in enumerate(rows):
        newton.eval_fk(model, wp.array(row, dtype=wp.float32), zero, state)
        bodies = state.body_q.numpy()
        for index, name in enumerate(pipeline.mapped_joints):
            if name not in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):
                continue
            body, _, local = pipeline.mapped_body_link_pos_data[index]
            rotation = Rotation.from_quat(bodies[body, 3:])
            point = bodies[body, :3] + rotation.apply(local)
            target = pipeline.input_targets[0][frame+skip, index]
            errors.append(np.linalg.norm(point-target[:3]))
            foot_points.append(point)
            rot_body, _, offset = pipeline.mapped_body_link_rot_data[index]
            current = Rotation.from_quat(bodies[rot_body, 3:])*Rotation.from_quat(offset)
            angles.append((Rotation.from_quat(target[3:]).inv()*current).magnitude())
            foot_rotations.append(current.as_quat())
        q = kin.model.qpos0.copy()
        for j, dst in mapping:
            segment = row[starts[j]:starts[j+1]]
            if len(segment) == 7:
                segment = segment[[0, 1, 2, 6, 3, 4, 5]]
            elif len(segment) == 4:
                segment = segment[[3, 0, 1, 2]]
            q[dst:dst+len(segment)] = segment
        kin.forward(q)
        closure.append(np.max(np.abs(kin.constraint_error())))
    return {
        "seconds": elapsed, "frames": len(rows),
        "processed_frames_per_second": (len(rows)+skip)/elapsed,
        "foot_position_rmse_m": float(np.sqrt(np.mean(np.square(errors)))),
        "foot_orientation_rmse_rad": float(np.sqrt(np.mean(np.square(angles)))),
        "max_closure_m": float(max(closure)),
    }, np.asarray(foot_points), Rotation.from_quat(foot_rotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, default=Path("/home/jvwei/datasets/soma_uniform/walk/turn_walk_270_R_003__A237.bvh"))
    parser.add_argument("--start", type=int, default=520)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--baseline-commit", default="20d4ad6")
    args = parser.parse_args()
    wp.set_device("cpu")
    with contextlib.redirect_stdout(io.StringIO()):
        register_robots_path(str(Path(__file__).resolve().parents[2]/"soma-parallel"))
        skeleton, source = load_bvh(str(args.motion))
        config = utils.get_retargeter_config("soma", "parallel_closed_chain_16dof")
    if args.start < 0 or args.frames < 1 or args.start+args.frames > source.num_frames:
        parser.error("requested clip is outside the source motion")
    short = AnimationBuffer(skeleton, args.frames, source.sample_rate,
                            source.local_transforms[args.start:args.start+args.frames].copy())
    legacy = types.ModuleType("legacy_projected_ik")
    code = subprocess.check_output(["git", "show", f"{args.baseline_commit}:soma_retargeter/pipelines/closed_chain_ik.py"], text=True)
    exec(compile(code, "legacy_projected_ik", "exec"), legacy.__dict__)
    reference = None
    for label, solver, iterations in [
        ("baseline_48", legacy.ProjectedIKSolver, 48),
        ("optimized_48", closed_chain_ik.ProjectedIKSolver, 48),
    ]:
        selected = copy.deepcopy(config)
        selected["ik_iterations"] = iterations
        result, points, rotations = evaluate(skeleton, short, selected, solver)
        if reference is None:
            reference = (points, rotations)
        result["max_foot_position_difference_m"] = float(np.max(np.linalg.norm(points-reference[0], axis=1)))
        result["max_foot_rotation_difference_rad"] = float(np.max((reference[1].inv()*rotations).magnitude()))
        print(json.dumps({"mode": label, "motion": args.motion.name, "start": args.start, **result}), flush=True)


if __name__ == "__main__":
    main()
