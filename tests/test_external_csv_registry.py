from pathlib import Path

import numpy as np
import pytest

from soma_retargeter.io.csv import (
    get_csv_config_for_target,
    get_csv_profile_for_target,
    load_csv,
    save_csv,
)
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


def test_closed_chain_csv_adapter_exports_active_joints_and_restores_full_state(tmp_path):
    config = get_csv_config_for_target("parallel_closed_chain_16dof")
    assert config is not None

    frame = np.zeros(55, dtype=np.float32)
    frame[6] = 1.0
    frame[[15, 20, 31, 36, 42, 46, 50, 54]] = 1.0
    active_coords = config._ACTIVE_COORDS
    frame[list(active_coords)] = np.linspace(-0.6, 0.6, len(active_coords))
    source = CSVAnimationBuffer.create_from_raw_data(frame[None, :], 50)
    path = tmp_path / "closed_chain.csv"

    save_csv(path, [], source, csv_config=config)

    rows = path.read_text().splitlines()
    assert len(rows[0].split(",")) == 19
    assert len(rows[1].split(",")) == 19
    np.testing.assert_allclose(
        np.asarray(rows[1].split(",")[7:], dtype=float),
        np.rad2deg(frame[list(active_coords)]), atol=1e-5,
    )
    loaded = load_csv(path, fps=50, csv_config=config)
    assert loaded.data.shape == (1, 55)
    np.testing.assert_allclose(
        loaded.data[0, list(active_coords)], frame[list(active_coords)], atol=1e-6
    )
