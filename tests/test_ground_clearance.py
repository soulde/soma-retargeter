import numpy as np

from soma_retargeter.pipelines.ground_clearance import vertical_ground_correction


def test_ground_correction_removes_slow_drift_and_preserves_short_lift():
    frames = 300
    support = np.linspace(0.05, 0.20, frames)
    support[120:135] += 0.10

    corrected = support + vertical_ground_correction(support, sample_rate=30, clearance=0.005)

    assert corrected.min() >= 0.005 - 1.0e-6
    assert np.median(corrected[:80]) < 0.035
    assert np.median(corrected[-80:]) < 0.035
    assert corrected[127] - np.median(corrected[105:120]) > 0.07
