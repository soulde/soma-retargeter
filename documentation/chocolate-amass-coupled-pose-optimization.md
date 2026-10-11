# Chocolate AMASS coupled pose optimization, 2026-10-11

## Method and diagnosis

Frozen arm-only fitting could not leave a poor shoulder path without worsening local tracking or continuity. Thirty-Hz multistart pose candidates plus dynamic-programming path selection did not fix this: stronger smoothing returned to the original basin, weaker smoothing introduced large travel and larger peaks. All trials are preserved.

Optimizing root pose and 23 existing robot hinges together reduced the cartwheel problem. Position-only fitting degraded foot orientation and was rejected. Final fitting retains torso/pelvis/ankle orientation, elbow normal and bend, actual joint bounds, reference pose priors and first/second joint differences. The existing calibrated torso geometry v2 is unchanged. An additional smooth quartic wrist contribution reduces peak tracking error. One objective is used for all eight clips.

Sampling uses an approximately 30-Hz grid spanning the exact source duration, with frame-count assertions on reconstruction. An early run exposed a one-frame shortfall for nonintegral 30-Hz durations; the complete batch was rerun in a fresh directory after fixing the time grid. Outputs are full source length and exported to 50 Hz.

## Results at 50 Hz

Baseline: previous torso geometry v2 with arm-only temporal16 fit. Values in centimetres; steps in degrees.

| Clip | Wrist mean | Wrist peak | Maximum arm step per frame |
|---|---:|---:|---:|
| dance | 0.66 → 0.40 | 2.56 → 2.06 | 3.78 → 3.59 |
| kick | 1.40 → 1.02 | 7.55 → 4.84 | 6.23 → 5.81 |
| jump | 1.70 → 1.57 | 5.75 → 5.83 | 5.20 → 5.27 |
| back_wipe | 1.22 → 1.01 | 3.48 → 2.79 | 3.49 → 3.41 |
| walk_run | 2.44 → 2.22 | 5.92 → 4.94 | 5.39 → 5.60 |
| wipe_arm | 1.73 → 1.11 | 4.62 → 3.44 | 4.59 → 4.74 |
| crawl | 2.52 → 1.61 | 5.96 → 5.52 | 3.69 → 3.62 |
| cartwheel | 5.24 → 3.07 | 21.05 → 8.58 | 6.96 → 7.17 |

Both original 120 Hz and exported 50 Hz passed finite values, 23-joint limits and confident elbow-plane/upper-arm direction checks. Full-body audit additionally passed knee-plane and thigh-direction checks at both rates. These checks do not exhaustively prove IK branch correctness; the full-motion native GUI remains the visual acceptance check. Final arm steps at 50 Hz are at most 7.17° across this set. All-joint steps and root translation/rotation steps are recorded independently in comparison.json.

## Remaining tradeoffs

- Jump wrist peak increases by about 0.086 cm versus v2, despite lower mean. It remains lower than the earlier v1 peak.
- Cartwheel torso orientation error increases: mean 7.11° → 9.63°, peak 22.88° → 32.08°. Wrist peak reduces 21.05 → 8.58 cm; pelvis and both ankle orientation improve. This torso/hand tradeoff needs visual review.
- Some clips have modest ankle or chest orientation regressions. These are explicitly recorded, rather than claiming every metric improved. Crawl left ankle mean is 17.31° → 18.02°; this was already a weak orientation case.
- Average/max frame steps are continuity evidence, not a universal threshold for acceptable motion. Inspect the complete trajectories, especially cartwheel torso and jump ankles.

## Artifacts

Final candidate directory: `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/path_search_20261011_001017/pose_peak_generalization`

Eight independent case directories contain configs, source/reference/new trajectories, solver logs, per-frame audits, native retarget GUI scripts and 50-Hz NPZ. Combined NPZ directory: `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/path_search_20261011_001017/pose_peak_generalization/amp_npz50`.

All experiment commands and failed variants remain under `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/path_search_20261011_001017`. Pueue 423 completed successfully for final full-batch checks. Existing training 261 was not modified. Active SMPL-X configs and model hashes match the pre-experiment record. Candidate is research output and has not replaced the formal retarget pipeline/config. Existing accepted clips are preserved.
