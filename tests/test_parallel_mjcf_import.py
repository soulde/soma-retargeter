from pathlib import Path

import newton


FIXTURE = Path(__file__).parent / "fixtures" / "parallel_ball_closure.xml"


def test_locked_newton_preserves_ball_rods_and_named_site_closures():
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(FIXTURE))
    model = builder.finalize(device="cpu")

    labels = list(model.joint_label)
    types = model.joint_type.numpy()
    dof_dims = model.joint_dof_dim.numpy()
    for label in ("left_rod_ball", "right_rod_ball"):
        joint_index = next(i for i, full_label in enumerate(labels) if full_label.endswith("/" + label))
        assert types[joint_index] == newton.JointType.BALL
        assert dof_dims[joint_index, 1] == 3

    mujoco = model.mujoco
    assert mujoco.equality_constraint_count == 2
    assert [label.rsplit("/", 1)[-1] for label in mujoco.equality_constraint_label] == [
        "left_closure", "right_closure"
    ]
    assert all(mujoco.equality_constraint_enabled.numpy())

    loop_joint_labels = [
        label for label in labels
        if label.endswith("/left_closure") or label.endswith("/right_closure")
    ]
    assert len(loop_joint_labels) == 2
