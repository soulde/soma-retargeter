import json

import newton
import numpy as np

from soma_retargeter.pipelines.feasibility_report import (
    build_feasibility_report,
    write_feasibility_report,
)


def _model():
    builder = newton.ModelBuilder()
    builder.add_mjcf("tests/fixtures/parallel_ball_closure.xml")
    return builder.finalize(device="cpu")


def test_report_groups_adjacent_failures_and_preserves_sample_times():
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 6, axis=0)
    left = next(i for i, label in enumerate(model.joint_label) if label.endswith("/left_rod_ball"))
    right = next(i for i, label in enumerate(model.joint_label) if label.endswith("/right_rod_ball"))
    for index in (1, 2, 5):
        joint = left if index != 5 else right
        start = int(model.joint_q_start.numpy()[joint])
        sequence[index, start:start + 4] = [np.sin(0.2), 0.0, 0.0, np.cos(0.2)]
    times = np.array([0.0, 0.04, 0.11, 0.19, 0.31, 0.5])

    report = build_feasibility_report(
        model,
        sequence,
        times,
        closed_model=model,
        closed_joint_q=sequence,
        thresholds={"loop_closure_error": 0.01},
    )

    assert report["frame_count"] == len(sequence)
    assert report["sample_times"] == times.tolist()
    assert report["failure_intervals"] == [
        {"start_frame": 1, "end_frame": 2, "start_time": 0.04, "end_time": 0.11,
         "reasons": ["loop_closure_error"]},
        {"start_frame": 5, "end_frame": 5, "start_time": 0.5, "end_time": 0.5,
         "reasons": ["loop_closure_error"]},
    ]


def test_report_marks_nonfinite_frame_without_dropping_it():
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 3, axis=0)
    sequence[1, 0] = np.nan

    report = build_feasibility_report(model, sequence, [0.0, 0.3, 0.7])

    assert report["frame_count"] == 3
    assert [row["frame"] for row in report["frames"]] == [0, 1, 2]
    assert report["failure_intervals"][0]["reasons"] == ["non_finite_output"]


def test_report_sidecar_is_strict_json(tmp_path):
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 2, axis=0)
    report = build_feasibility_report(model, sequence, [0.0, 0.25])
    path = tmp_path / "motion.feasibility.json"

    write_feasibility_report(path, report)
    loaded = json.loads(path.read_text())

    assert loaded["frame_count"] == 2
    assert len(loaded["frames"]) == 2


def test_report_accepts_configured_contact_metrics():
    model = _model()
    sequence = np.repeat(model.joint_q.numpy()[None, :], 3, axis=0)
    report = build_feasibility_report(
        model,
        sequence,
        [0.0, 0.1, 0.2],
        thresholds={"foot_contact_violation": 0.2},
        additional_metrics={"foot_contact_violation": [0.0, 0.4, 0.0]},
    )

    assert report["failure_intervals"] == [
        {"start_frame": 1, "end_frame": 1, "start_time": 0.1, "end_time": 0.1,
         "reasons": ["foot_contact_violation"]}
    ]
