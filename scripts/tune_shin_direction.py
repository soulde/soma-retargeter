"""In-memory comparison of closed-chain shin direction weights; no exports."""
import argparse
import copy
import contextlib
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import warp as wp

from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.pipelines import utils
from soma_retargeter.pipelines.closed_chain_ik import ProjectedIKSolver
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.robot_registry import register_robots_path
from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', nargs='+', type=float, default=[12.])
    parser.add_argument('--frames', type=int, default=940)
    parser.add_argument('--sample', type=int, default=916)
    parser.add_argument('--motion', default='/home/jvwei/datasets/soma_uniform/walk/walk_forward_normal_004__A417.bvh')
    parser.add_argument('--ankle-x', nargs='+', type=float, default=[0.],
                        help='Additional ankle translation in its mapped local frame (m).')
    parser.add_argument('--ankle-z', nargs='+', type=float, default=[0.],
                        help='Additional world-Z ankle offset (m).')
    parser.add_argument('--thigh-weight', nargs='+', type=float, default=[12.])
    args = parser.parse_args()
    wp.set_device('cpu')
    register_robots_path(str(Path(__file__).resolve().parents[2] / 'soma-parallel'))
    skeleton, source = load_bvh(args.motion)
    frames = min(args.frames, source.num_frames)
    if frames < 2 or not 0 <= args.sample < frames:
        parser.error('sample must lie within a clip containing at least two frames')
    clip = AnimationBuffer(skeleton, frames, source.sample_rate, source.local_transforms[:frames].copy())
    config = utils.get_retargeter_config('soma', 'parallel_closed_chain_16dof')
    original = ProjectedIKSolver.solve
    for weight, ankle_x, ankle_z, thigh_weight in product(args.weights, args.ankle_x, args.ankle_z, args.thigh_weight):
        selected = copy.deepcopy(config)
        selected['closed_chain_ik']['direction_targets'] = [
            {'start_body': side+'_knee_link', 'end_body': side+'_ankle_roll_link',
             'fraction': .5, 'weight': weight} for side in ['left', 'right']]
        if thigh_weight:
            selected['closed_chain_ik']['direction_targets'].extend([
                {'start_body': side+'_hip_roll_link', 'end_body': side+'_knee_link',
                 'fraction': .5, 'weight': thigh_weight} for side in ['left', 'right']])
        measured, count = {}, 0

        def solve(solver, state, iterations):
            nonlocal count
            original(solver, state, iterations)
            if count == 15+args.sample:
                model, data, q = solver.kin.model, solver.kin.data, solver._warm_q[0]
                goals = np.array([obj.target_positions.numpy()[0] for obj in solver.position_objectives])
                for side in ['left', 'right']:
                    knee, ankle = [model.body(side+suffix).id for suffix in ['_knee_link', '_ankle_roll_link']]
                    ki, ai = [list(solver.position_bodies).index(body) for body in [knee, ankle]]
                    measured[side] = {
                        'knee_deg': float(np.rad2deg(q[int(model.joint(side+'_knee_joint').qposadr[0])])),
                        'knee_error_cm': float(np.linalg.norm(data.xpos[knee]-goals[ki])*100),
                        'ankle_error_cm': float(np.linalg.norm(data.xpos[ankle]-goals[ai])*100)}
            measured['closure_m'] = solver.last_residual
            count += 1

        ProjectedIKSolver.solve = solve
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                pipeline = SomaRetargetingPipeline(skeleton, 'soma', 'parallel_closed_chain_16dof', selected)
                scaler = pipeline.human_robot_scaler
                local, world = scaler.mapped_joint_offsets.numpy(), scaler.mapped_joint_world_offsets.numpy()
                for name in ['LeftFoot', 'RightFoot']:
                    index = scaler.mapped_joints.index(name)
                    local[index, 0] += ankle_x
                    world[index, 2] += ankle_z
                scaler.mapped_joint_offsets = wp.array(local, dtype=wp.transform)
                scaler.mapped_joint_world_offsets = wp.array(world, dtype=wp.vec3)
                pipeline.add_input_motions([clip], [get_view_transform_for_source('soma', 'Mujoco')], True)
                rows = np.asarray(pipeline.execute()[0].data)
        finally:
            ProjectedIKSolver.solve = original
        labels = [label.rsplit('/', 1)[-1] for label in pipeline.ik_model.joint_label]
        starts = pipeline.ik_model.joint_q_start.numpy()
        for side in ['left', 'right']:
            knee = np.rad2deg(rows[:, starts[labels.index(side+'_knee_joint')]])
            measured.setdefault(side, {})['max_delta_deg'] = float(np.max(np.abs(np.diff(knee))))
            measured[side]['max_delta_frame'] = int(np.argmax(np.abs(np.diff(knee))))
            measured[side]['local_max_delta_deg'] = float(np.max(np.abs(np.diff(knee[max(0,args.sample-16):args.sample+24]))))
        print(json.dumps({'weight': weight, 'ankle_x_m': ankle_x,
                          'ankle_z_m': ankle_z, 'thigh_weight': thigh_weight,
                          'metrics': measured}), flush=True)


if __name__ == '__main__':
    main()
