from pathlib import Path

import numpy as np
import pytest

from soma_retargeter.io.csv import get_csv_profile_for_target, load_csv, save_csv
from soma_retargeter.pipelines import utils as pipeline_utils
from soma_retargeter.pipelines.utils import TargetRobot
from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer


def test_csv_profile_can_be_provided_by_registered_target_package(tmp_path):
    registry = pipeline_utils._robot_registry
    target_name = "fixture_csv_config_target"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text('{"joint_orders":{"retargeting_csv":["hip","knee"]}}')
    try:
        pipeline_utils.register_target(
            TargetRobot(
                name=target_name,
                retargeter_config="fixture/config.json",
                get_config_base=lambda: Path("/tmp"),
                get_mjcf_path=lambda: Path("/tmp/fixture.xml"),
                profile_path=profile_path,
            )
        )
        profile = get_csv_profile_for_target(target_name)
        assert profile["joint_orders"]["retargeting_csv"] == ["hip", "knee"]
    finally:
        registry._targets.pop(target_name, None)
        registry._registered_targets.pop(target_name, None)


def test_csv_io_uses_shared_profile_joint_order(tmp_path):
    profile = {"joint_orders": {"retargeting_csv": ["hip", "knee"]}}
    source = CSVAnimationBuffer.create_from_raw_data(
        np.asarray([[0, 0, 0, 0, 0, 0, 1, 0.25, -0.5]], dtype=np.float32), 30)
    path = tmp_path / "motion.csv"

    save_csv(path, [], source, csv_profile=profile)
    assert path.read_text().splitlines()[0].endswith("hip_dof,knee_dof")
    loaded = load_csv(path, fps=30, csv_profile=profile)
    np.testing.assert_allclose(loaded.data, source.data, atol=1e-6)
    with pytest.raises(ValueError, match="header does not match profile"):
        load_csv(path, fps=30, csv_profile={"joint_orders": {"retargeting_csv": ["knee", "hip"]}})
