# DR02 LAFAN1 calibration, 2026-10-09

Source: `/home/jvwei/datasets/lafan1/dance2_subject1.bvh`, 6771 frames at 30 FPS.
Visual review identified 47.24, 47.58, 51.28, 122.73, 134.85 and 166.48 seconds.
The comparison uses five 75-frame continuous windows, starting one second before
47.24, 51.28, 122.73, 134.85 and 166.48 seconds. The first window also covers 47.58.
Each window starts from the previous full export's preceding robot pose, with
four initialization and one stabilization frame. Metrics below average the five windows;
they do not establish whole-clip quality.

## Initial arm geometry changes (task 262)

- `Hand` position maps to `wrist_z_link`, the anatomical wrist joint. `wrist_x_link`
  is 8 cm farther along the hand, so using it for wrist position couples the
  position target to wrist bending. Hand rotation still maps to `wrist_x_link`.
- Source upper arm is approximately 0.33 m; DR02 shoulder-to-elbow length is 0.265 m.
  The `ForeArm` segment ratio is approximately 0.803.
- Source forearm is approximately 0.252 m; DR02 elbow-to-wrist length is 0.1595 m.
  The `Hand` segment ratio is approximately 0.633.
- Shoulder segments (`Arm`, mapped parent `Spine2`) use ratio 1.15. This is the
  tested partial shoulder-width correction; full width matching worsened some poses.
- Remove the former 8% upper-arm translation applied in the elbow's rotating frame.
  Reconstruct articulated targets along the source bone directions instead.
- Remove the former fixed 3 cm world-Z arm lift.

## IK settings

Both arms use position weights: shoulder 4, elbow 4, wrist 6;
rotation weights: shoulder 0.1, elbow 0.3, hand 0.1.
Add elbow and wrist smooth-filter masks of 0.15; global filter weight remains 5.5.
This objective penalizes proximity to joint limits. It does not directly penalize
differences between successive frames; continuity is measured separately below.

| Mean over reviewed windows | Previous | Selected |
| --- | ---: | ---: |
| Wrist position error, cm | 8.62 | 2.47 |
| Elbow position error, cm | 12.04 | 4.54 |
| Elbow bend error, degrees | 17.52 | 11.85 |
| Upper-arm direction error, degrees | 26.89 | 15.95 |
| Joint step 99th percentile, degrees | 28.36 | 22.20 |

Original export: `20261009_001007_full_dance2_subject1`.
Selected window experiment: `20261009_003432_bad_frames`.
New full export: `20261009_003737_offsets_full_dance2_subject1` (Pueue task 262).
All artifacts are under `/home/jvwei/datasets/lafan1_retargeted/dr02_tuning/`.
Original exports remain available for comparison. Full-export settings are snapshotted.

Checks: configuration generator, arm segment vectors on seven representative frames,
scalar/batched scaler agreement, shared arm translation invariance, and existing
walk elbow bend tracking. Targeted pytest runs passed four tests.

## Full continuous export review

Task 262 completed successfully, all 6771 output frames are finite.
Full-clip joint-step RMS decreased from 0.1074 to 0.0919 rad; second-difference
RMS decreased from 0.0941 to 0.0652 rad. These describe continuity, not a tracking score.
Detailed original/selected measurements are saved in `review_frames.json` beside the new export.

| Time, s | Source left elbow bend | Original robot | Selected robot |
| --- | ---: | ---: | ---: |
| 47.24 | 88.3° | 5.2° | 85.6° |
| 47.58 | 38.0° | 10.0° | 43.3° |
| 51.28 | 78.5° | 62.4° | 80.7° |
| 122.73 | 78.6° | 29.8° | 73.3° |
| 134.85 | 129.7° | 86.1° | 119.9° |
| 166.48 | 102.3° | 88.6° | 108.5° |

At 134.85 s the maximum joint step decreased from 55.0° to 11.8°, but the left
shoulder remains at its upper limit and its elbow position error is still 16.8 cm.
The right hip X joint also reaches a limit there. The current result needs continued
visual review of that pose; the new morphology does not make every target attainable.
The GUI shows the adapted targets in cyan alongside the original source skeleton.

## Continued geometry experiments (2026-10-09, tasks 292–294)

Six 45-frame windows begin 0.5 seconds before 47.24, 85.33, 127.67, 134.0,
139.67, and 166.48 seconds. Each starts from the preceding frame of the current
full export, with four initialization frames and one stabilization frame.
All candidates retain joint limits and existing position/rotation weights.

| Candidate | Wrist cm | Elbow cm | Foot cm | Upper arm direction deg | Joint step p99 deg |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current baseline | 4.400 | 6.330 | 0.601 | 21.827 | 23.618 |
| Hip position mapped to hip_y | 4.405 | 6.335 | 0.599 | 21.829 | 23.619 |
| Hip mapping plus leg geometry | 4.190 | 5.947 | 0.095 | 21.538 | 22.510 |
| 80 IK iterations | 4.672 | 5.984 | 0.600 | 21.476 | 26.320 |
| Torso length matched | 5.214 | 7.055 | 0.608 | 25.625 | 21.917 |
| Torso and shoulder segment matched | 4.848 | 6.507 | 0.598 | 23.852 | 23.532 |

Values are averages across windows; p99 is computed within each window and averaged.
Position errors use each candidate's own calibrated targets. Direction errors use
unchanged source bone directions. The anatomical hip is hip_y; hip_z is 12.82 cm
below it. Leg geometry candidate scales Hips→UpLeg by 1.5 (hip-width correction),
UpLeg→Leg by 0.4194/0.435, and Leg→Foot by 0.41/0.423722.
Changing the hip mapping alone has negligible benefit. Shortening the torso worsens
arm tracking overall; 80 iterations increases wrist error and joint steps.
The remaining 134–140 second arm mismatch persists in all these candidates.

Experiment snapshots and window outputs: `20261009_131251_continued_offsets`
and `20261009_131517_continued_offsets`. Full leg-geometry candidate:
`20261009_131652_leg_geometry_full_dance2_subject1` (task 294).
Task 291 failed before running Python because Pueue's shell parsing lost quoting;
task 292 uses a persistent Bash wrapper and completed the intended sweep.

### Full-export decision

Task 294 completed: all 6771 frames are finite. A scan every 10 frames (678 samples)
showed wrist mean error 1.352→1.420 cm and elbow mean 2.656→2.714 cm. Wrist p95
4.016→4.379 cm and elbow p95 5.956→6.885 cm worsened. Foot p95 improved
0.828→0.707 cm, but foot mean worsened 0.215→0.228 cm. Frames with any joint
within 0.02 rad of a limit increased 148→161. Joint-step RMS improved
0.091862→0.090311 rad, while second-difference RMS worsened 0.065207→0.066096 rad.
Therefore the leg-geometry candidate is retained as an experiment and is **not**
selected as the default. Comparisons are saved in `comparison.json` and `full_scan.json`.

### Initial-pose sensitivity (task 295)

Two 90-frame windows start at 133.0 and 138.67 seconds, using the current selected
geometry. Resetting only shoulder/elbow/wrist seed coordinates to model neutral:

| Window start s | Wrist cm, previous seed→neutral | Elbow cm | Upper arm direction deg | Joint step p99 deg |
| --- | ---: | ---: | ---: | ---: |
| 133.0 | 9.059→9.060 | 11.496→11.497 | 42.950→42.952 | 28.938→28.929 |
| 138.67 | 2.924→0.928 | 7.492→2.747 | 26.006→9.042 | 29.830→22.926 |

The later window is sensitive to the chosen IK branch. The earlier failure is not
resolved by this seed change. This is a short-window diagnostic, not a continuous
full-clip improvement; no automatic reset has been introduced. Artifacts:
`20261009_132228_continued_offsets`. Extended the scaler regression check to thigh
and shin segments on the seven existing bent frames; the targeted test passed.

## Axis and transverse-offset diagnosis (2026-10-09, task 296)

At the reviewed frames, calibrated upper-arm and forearm longitudinal axes agree
with source bone directions within 0.024 degrees. However, the calibrated rotation
frames' elbow-plane normals differ from the instantaneous source bend plane by
roughly 30–55 degrees. Both vary with pose; a constant twist cannot correct all frames.
Shoulder position differs by roughly 3–8 cm from the model mount reconstructed in
the calibrated chest frame. Components include front/back and vertical errors,
not only shoulder width. At 134.85 s these discrepancies are 6.39 cm (left) and
8.27 cm (right). These measurements diagnose inconsistent targets, not physical
robot tracking error. Diagnostic script/log are `/tmp/dr02_axis_signed.py` and
`/tmp/dr02_axis_signed.log`; the numeric JSON is `/tmp/dr02_axis_diagnose.json`.

Five 75-frame windows begin one second before 47.24, 122.73, 134.0, 139.67,
and 166.48 seconds. Weights/limits remain fixed to isolate target changes.

| Target change | Wrist cm | Elbow cm | Upper arm direction deg |
| --- | ---: | ---: | ---: |
| Baseline | 3.063 | 5.322 | 18.933 |
| Constant axial twist | 3.006 | 5.905 | 20.973 |
| Instantaneous bone-plane rotation | 2.853 | 5.356 | 19.088 |
| Half shoulder-position correction | 2.811 | 4.779 | 16.264 |
| Model shoulder mount in chest frame | 2.465 | 4.551 | 14.529 |
| Bone plane plus shoulder mount | 2.544 | 4.504 | 15.664 |

Positions are evaluated against each candidate's own corrected targets; bone
angles remain compared to unchanged source directions. Shoulder correction moves
all three arm positions equally, preserving corrected upper/forearm bone vectors.
The full mount correction has the best wrist and upper-arm direction metrics.
The 134 s window wrist/elbow errors decrease from 9.34/11.06 to 6.97/7.80 cm.
Axial twist alone is not the principal explanation of the large position errors.

Artifacts: `20261009_133434_continued_offsets`; reproducible script in
`20261009_133432_axis_offsets_job`. Implementation adds optional
`human_joint_parent_anchors` to both scalar and batched scaler paths. Regression
checks cover moving/rotated source poses, preserved distal bones, scalar/batch
agreement, and invalid anchors. All six new checks first failed before implementation;
9 targeted checks passed afterward. Full-export candidate (task 302):
`20261009_134120_shoulder_anchor_full_dance2_subject1`. Its configuration and scaler
source snapshot are retained separately pending full continuous validation.

## Complete geometry correction and walking regression

The fixed shoulder mount alone (task 302) improves the full dance scan, but a
walking regression exposes a chest-origin mismatch: mean elbow-bend errors rise
from below 10 degrees to 14.53/15.36 degrees. Chest translation `[0, 0, -0.0252]`
in calibrated chest axes reduces them to 3.93/3.96 degrees, but right-side
correlation is 0.787, below the unchanged 0.85 threshold. Source and model chest
landmarks differ by about 2.5–2.7 cm in height; the selected 2.52 cm correction is
motion-validated. This is a chest-frame displacement, not a world-Z floor lift.

Increasing IK iterations to 80 or 120, decreasing elbow/wrist masks, reconstructing
bend planes, and using a torso ratio do not recover the regression with these arm
targets. A diagnostic chest FK reconstruction improves correlation to 0.843 but
also remains below the threshold. None of these probes is adopted.

Combining the chest/shoulder correction with anatomical hip position mapping and
leg morphology resolves it: left/right bend MAE 1.544/0.919 degrees; correlation
0.978/0.981. Fixed hip mounts instead worsen right correlation (0.469), so preserve
source pelvis-to-hip directions with a 1.5 ratio. The old leg-only experiment was
rejected; the new combined calibration has different upper-body targets and must
be evaluated independently.

Current configuration changes:

- Shoulder position anchors in chest coordinates: `[-0.02, ±0.22315, 0.235]` m.
- Chest local translation `[0, 0, -0.0252]` m; all other local translations zero.
- `UpLeg` position maps to hip_y; its rotation still maps to hip_z.
- Hip-width ratio 1.5; thigh/shin ratios 0.4194/0.435 and 0.410/0.423722.
- Preserve wrist_z position mapping and upper/forearm length corrections.
- Existing IK weights, masks, 40 iterations, limits, and post-processing retained.
- Generator reproduces the selected geometry; thigh/shin ratios derive from FK
  and the source reference bone lengths.

Task 306 (chest/shoulder correction) finished all 6771 frames. Every-ten-frame
scan (678 samples) vs task 262: wrist mean/p95 1.352/4.016→0.841/2.514 cm;
elbow mean/p95 2.656/5.956→1.816/3.833 cm; upper-arm direction mean/p95
9.685/17.189→4.924/10.881 degrees; forearm direction mean/p95
7.972/17.984→6.766/13.170 degrees. Any-limit sample count 148→131.
At 134.85 s left elbow position error 16.8→1.9 cm; no joint is within 0.02 rad
of its limit there. Joint step at that frame increases 11.8→20.0 degrees, so
position improvement does not establish local smoothness improvement.

Diagnostic artifacts:
`20261009_135702_continued_offsets` (walk chest offsets),
`20261009_135845_continued_offsets` (dance chest offsets),
`20261009_140720_continued_offsets` (walk correlations),
`20261009_141432_continued_offsets` (convergence/masks),
`20261009_142049_continued_offsets` (diagnostic chest FK),
`20261009_142333_continued_offsets` (hip/leg coupling).
Task 306 full export: `20261009_140218_anchor_chest_full_dance2_subject1`.
Complete geometry export (task 307): `20261009_142645_geometry_full_dance2_subject1`.

The current geometry passed 21 DR02 checks, with the unrelated NPZ schema check
excluded and reported separately. Earlier source-calibration assertions expected
unscaled raw arm endpoints and a neutral LAFAN1 root height; updated them to check
source root/chest placement plus calibrated offsets and actual segment geometry.
The walking quality assertions remain MAE <10 degrees and correlation >0.85.
A whole-suite run failed collection because `chocolate_asset` is absent. Running
with the affected collection file excluded also reports Chocolate integration/
regeneration failures and an existing DR02 NPZ field-schema assertion mismatch.
See retained pytest logs; the full suite is not claimed green.

### Final selected complete export (task 307)

Completed successfully: 6771 finite frames at 30 FPS. Current tracked LAFAN1
configuration matches the selected snapshot. Every-10-frame scan (678 samples):

| Metric | Task 262 baseline | Complete geometry |
| --- | ---: | ---: |
| Elbow mean / p95 error, cm | 2.656 / 5.956 | 1.802 / 4.169 |
| Wrist mean / p95 error, cm | 1.352 / 4.016 | 0.834 / 2.704 |
| Upper-arm mean / p95 direction error, deg | 9.685 / 17.189 | 4.988 / 11.507 |
| Forearm mean / p95 direction error, deg | 7.972 / 17.984 | 6.723 / 14.117 |
| Foot mean / p95 error, cm | 0.215 / 0.828 | 0.224 / 0.705 |
| Any-limit sample count | 148 | 144 |
| Joint-step RMS, rad (all frames) | 0.091862 | 0.088574 |
| Joint second-difference RMS, rad (all frames) | 0.065207 | 0.062601 |

At screenshot time 134.85 s the left elbow error is 1.8 cm (previously 16.8 cm),
with no saturated joints at that frame. Six screenshot times retain improved
left elbow position errors, saved in `review_frames.json`. Isolated bad poses
around 134 seconds still remain: the maximum sampled wrist error is 30.0 cm.
The correction reduces overall error and restores walking checks; it does not
resolve every IK branch/limit failure. At 134.85 s joint step increases to 20 degrees.
The GUI loads the entire selected clip, paused at 134.85 s, with adapted targets.

Verification: 21 relevant DR02 tests pass. Available suite: 51 pass, 5 fail.
Remaining failures are `test_dr02_generic_csv_exports_named_npz` (old quaternion
field expectation), three parametrizations of
`test_lafan1_chocolate_short_clip_retargets_and_exports`, and
`test_standard_regeneration_exports_original_120hz_csv_directly_to_50hz`
(Chocolate package/target absent). The unfiltered suite additionally cannot collect
`tests/test_lafan1_export_workflow.py` because `chocolate_asset` is absent.
Logs are preserved beside the selected export as `tests_dr02.log`,
`tests_available_suite.log`, and `tests_collection_failure.log`.
`git diff --check` passes. No commit or branch merge is performed.
