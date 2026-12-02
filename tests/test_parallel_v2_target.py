"""Exercise Parallel V2 through the installed asset plugin and CSV exporter."""

import csv
from pathlib import Path

import numpy as np
import pytest


def test_parallel_v2_closed_chain_csv(tmp_path):
    asset = pytest.importorskip("parallel_asset")
    mujoco = pytest.importorskip("mujoco")
    import warp as wp

    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.io.bvh import load_bvh
    from soma_retargeter.io.csv import get_csv_profile_for_target, load_csv, save_csv
    from soma_retargeter.pipelines.closed_chain_ik import ConstrainedKinematics, expand_motor_csv
    from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
    from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source

    motion = Path(__file__).parents[1] / "assets/motions/bvh/Neutral_walk_forward_002__A057.bvh"
    with motion.open("rb") as stream:
        if stream.read(8) != b"HIERARCH":
            pytest.skip("BVH requires git lfs pull")

    with wp.ScopedDevice("cpu"):
        skeleton, source = load_bvh(str(motion))
        clip = AnimationBuffer(skeleton, 8, source.sample_rate, source.local_transforms[:8].copy())
        pipeline = SomaRetargetingPipeline(skeleton, "soma", "parallel_v2")
        pipeline.add_input_motions([clip], [get_view_transform_for_source("soma", "Mujoco")], True)
        buffer = pipeline.execute()[0]
        profile = get_csv_profile_for_target("parallel_v2")
        motors = profile["joint_orders"]["retargeting_csv"]
        assert len(motors) == 27

        model = mujoco.MjModel.from_xml_path(str(asset.PARALLEL_V2_MJCF_PATH))
        kin = ConstrainedKinematics(model, motors, tolerance=1e-6)
        assert len(kin.site_pairs) == 6
        labels = [label.rsplit("/", 1)[-1] for label in pipeline.ik_model.joint_label]
        starts = pipeline.ik_model.joint_q_start.numpy()
        for row in buffer.data:
            q = model.qpos0.copy()
            for joint_id in range(model.njnt):
                index = labels.index(model.joint(joint_id).name)
                segment = row[starts[index]:starts[index + 1]]
                if len(segment) == 7:
                    segment = segment[[0, 1, 2, 6, 3, 4, 5]]
                elif len(segment) == 4:
                    segment = segment[[3, 0, 1, 2]]
                start = model.jnt_qposadr[joint_id]
                q[start:start + len(segment)] = segment
            kin.forward(q)
            assert np.max(np.abs(kin.constraint_error())) <= 1.1e-6

        output = tmp_path / "walk.csv"
        save_csv(str(output), motors, buffer, csv_profile=profile)
        with output.open(newline="") as stream:
            assert all(len(row) == 34 for row in csv.reader(stream))
        restored = load_csv(str(output), csv_profile=profile)
        indices = [buffer.joint_coordinate_indices[name] for name in motors]
        np.testing.assert_allclose(np.asarray(restored.data)[:, 7:], buffer.data[:, indices], atol=1e-6)
        replay = expand_motor_csv(
            restored, motors, asset.PARALLEL_V2_MJCF_PATH,
            pipeline.closed_chain_ik_config, pipeline.ik_model, buffer.data.shape[1],
        )
        assert np.isfinite(replay.data).all()
        np.testing.assert_allclose(replay.data[:, indices], buffer.data[:, indices], atol=1e-6)
