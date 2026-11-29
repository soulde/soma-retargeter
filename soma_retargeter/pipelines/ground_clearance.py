"""Remove slow vertical floor drift while retaining short airborne motion."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter


def vertical_ground_correction(support_heights, sample_rate, clearance=0.005):
    """Return a per-frame root Z correction from the lowest sole point.

    A two-second lower envelope follows slow mocap height drift without
    treating brief steps and jumps as a moving ground plane.
    """
    support = np.asarray(support_heights, dtype=np.float64)
    if support.ndim != 1 or len(support) == 0:
        raise ValueError("support_heights must be a nonempty 1D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    window = max(3, 2 * int(round(sample_rate)) + 1)
    floor = percentile_filter(support, percentile=10, size=window, mode="nearest")
    floor = gaussian_filter1d(floor, sigma=max(1.0, 0.4 * sample_rate), mode="nearest")
    correction = clearance - floor
    # Small contact-estimation dips must not push a sole below the ground.
    return np.maximum(correction, clearance - support)
