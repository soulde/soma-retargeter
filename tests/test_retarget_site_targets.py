import numpy as np

from soma_retargeter.pipelines.mjcf_frames import (
    load_mjcf_site_frames,
    resolve_target_link,
    transform_local_point,
)


def test_mjcf_site_resolves_to_parent_body_and_local_frame(tmp_path):
    mjcf = tmp_path / "robot.xml"
    mjcf.write_text(
        '<mujoco><worldbody><body name="foot" pos="0 0 0">'
        '<site name="toe" pos="1 2 3" quat="0.70710678 0 0 0.70710678"/>'
        '</body></worldbody></mujoco>'
    )

    site_frames = load_mjcf_site_frames(mjcf)
    body_index, offset, rotation = resolve_target_link("toe", ["foot"], site_frames)

    assert body_index == 0
    np.testing.assert_allclose(offset, [1, 2, 3])
    np.testing.assert_allclose(rotation, [0, 0, 0.70710678, 0.70710678], atol=1e-6)


def test_local_site_position_is_transformed_by_body_pose():
    body_q = np.array([10, 20, 30, 0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    actual = transform_local_point(body_q, np.array([1, 0, 0]))
    np.testing.assert_allclose(actual, [10, 21, 30], atol=1e-6)
