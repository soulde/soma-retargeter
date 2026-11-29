import numpy as np
import pytest
import warp as wp
from pathlib import Path
from scipy.spatial.transform import Rotation

import newton

from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.assets.smplx import load_smplx_npz
from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline
from soma_retargeter.pipelines.utils import get_registered_targets


DANCE = Path.home() / "dance_gvhmr_smplx.npz"
pytestmark = [
    pytest.mark.skipif(not DANCE.exists(), reason="SMPL-X dance sample unavailable"),
    pytest.mark.skipif(not wp.is_cuda_available(), reason="Chocolate IK requires CUDA"),
    pytest.mark.skipif("chocolate" not in get_registered_targets(), reason="Chocolate package unavailable"),
]


def _motion(start, stop):
    skeleton, animation = load_smplx_npz(str(DANCE))
    short = AnimationBuffer(
        skeleton, stop - start, animation.sample_rate, animation.local_transforms[start:stop].copy()
    )
    pipeline = NewtonPipeline(skeleton, "smplx", "chocolate")
    pipeline.add_input_motions([short], [wp.transform_identity()], True)
    return pipeline, pipeline.execute()[0]


def test_chocolate_smplx_elbows_follow_hands_without_inward_limit_fold():
    with wp.ScopedDevice("cuda:0"):
        pipeline, output = _motion(0, 300)
        targets = pipeline.input_targets[0][0]
        torso_height = (
            targets[pipeline.mapped_joints.index("spine3"), 2]
            - targets[pipeline.mapped_joints.index("pelvis"), 2]
        )
        assert 0.27 < torso_height < 0.37
        names = [name.rsplit("/", 1)[-1] for name in pipeline.ik_model.joint_label]
        starts = pipeline.ik_model.joint_q_start.numpy()
        for side in ("left", "right"):
            coord = starts[names.index(f"{side}_elbow_joint")]
            elbow = np.array([frame[coord] for frame in output.data], dtype=float)
            assert np.count_nonzero(elbow < np.deg2rad(-80)) < 15


def test_chocolate_smplx_foot_soles_track_ground_after_drift():
    with wp.ScopedDevice("cuda:0"):
        pipeline, output = _motion(4500, 4627)
        model = pipeline.ik_model
        state = model.state()
        body_names = [name.rsplit("/", 1)[-1] for name in model.body_label]
        points = np.array([
            [-0.06, -0.04, -0.059], [-0.06, 0.04, -0.059],
            [0.10, -0.04, -0.059], [0.10, 0.04, -0.059],
        ])
        heights = []
        for frame in range(0, len(output.data), 10):
            wp.copy(model.joint_q, wp.array(np.asarray(output.data[frame], dtype=np.float32)))
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            body_q = state.body_q.numpy()
            for side in ("left", "right"):
                body = body_q[body_names.index(f"{side}_ankle_roll_link")]
                world_points = body[:3] + Rotation.from_quat(body[3:7]).apply(points)
                heights.append(world_points[:, 2].min())
        assert min(heights) >= -0.002
        assert np.median(heights) < 0.035
