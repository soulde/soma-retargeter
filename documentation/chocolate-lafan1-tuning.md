# Chocolate LAFAN1 tuning, 2026-10-09

## Scope and active configuration

Compare the DR02 approaches on Chocolate: anatomical position/rotation mappings,
arm segment lengths, shoulder mounts, chest translation, axial rotation offsets,
leg segment lengths and hip mounts, objective weights, joint-limit centering masks,
and bend-plane orientation targets. The elbow-mask geometry candidate is now promoted.

The registered `soma_chocolate` plugin loads the shared asset configuration:
`/home/jvwei/chocolate_training/source/chocolate_asset/retargeting/lafan1.json`
and `lafan1_scaler.json`. The legacy JSON files in `soma-chocolate/configs` are
not the active API-v2 inputs. The migration generator now reads `lafan1_v02_calibration.json` before legacy
conversion, retaining source segment ratios and shoulder parent mounts. This
profile exactly reproduces the selected active API-v2 configuration. SOMA and
SMPLX generation remains byte-for-byte unchanged against the previous generator.

CPU commands activate `/home/jvwei/soma-retargeter/.venv` and set
`PYTHONPATH=/home/jvwei/chocolate_training/source/chocolate_asset:/home/jvwei/soma-chocolate`.
No package installation, GPU job interruption, or existing export replacement was needed.

## Experiments and reproducibility

Artifacts are under `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/`.
Every job has its executable `run.sh`, Python experiment, configuration snapshots,
and `run.log`. Submit the absolute `run.sh` path through Pueue group
`soma-retarget-cpu`. All candidates are evaluated with CPU Newton IK.

| Task | Directory | Scope |
| --- | --- | --- |
| 309 | `20261009_153253_dr02_geometry_ablation` | 8 initial geometry/weight variants, five 45-frame windows |
| 310 | `20261009_153538_isolated_offset_axes` | 12 separate weight, geometry, centering and twist variants |
| 311 | `20261009_153641_rotation_and_leg_geometry` | 10 axis alignment, rotation link, hip and leg variants |
| 312 | `20261009_154046_full_dance_candidates` | Four continuous complete 6771-frame dance2 exports |
| 313 | `20261009_154142_cross_motion_regression` | Four candidates, walk/run/dance1, two 300-frame windows each |
| 314 | `20261009_154320_dr02_limit_masks` | Elbow mask, centering, limit weight and iteration ablations |
| 315 | `20261009_154809_bend_plane_orientation` | Geometry-derived rotation targets for arm and elbow |

Tasks 314/315 use twelve 45-frame windows, four initialization frames, one
stabilization frame, and the corresponding complete candidate's preceding pose.
Their centers include the DR02 review times and actual Chocolate jump times.
The protocol is saved beside each experiment. A near-limit centering objective
is not a temporal continuity penalty.

## Complete dance2 results (task 312)

Source: `/home/jvwei/datasets/lafan1/dance2_subject1.bvh`, 6771 frames at 30 Hz.
Position and axis averages below are sampled every ten frames. Separately,
`all_frame_audit.json` evaluates position errors on every frame, verifies all
values and quaternion norms, and checks every controlled joint against limits.
All four exports are finite and have zero joint-limit violations.

| Candidate | Elbow cm | Wrist cm | Upper-arm direction deg | Maximum joint step deg |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 11.41 | 6.98 | 29.41 | 103.14 |
| DR02 arm weights only | 6.56 | 1.44 | 14.31 | 78.05 |
| Arm geometry + forearm axial +20 deg | 3.68 | 1.29 | 11.16 | 102.44 |
| Axis alignment + shoulder rotation link + hip position mapping | 3.58 | 1.32 | 11.83 | 77.02 |

The geometry candidate has source-direction arm segment ratios approximately
0.95546 (upper arm) and 1.31274 (forearm), relative to the uniform human scale
0.63965. Both shoulders are mounted in the calibrated chest frame at
`[0.017, +/-0.181, 0.0485]` m. Arm position offsets are zero; existing chest and
leg offsets are retained. The +20-degree twist is applied around each forearm's
robot-local bone axis, not an arbitrary Euler axis. Arm position weights are
4/4/6 and rotation weights .1/.3/.1 for shoulder/elbow/wrist.

The baseline's worst jump occurs at frame 5856 (195.2 s), left elbow, 103 degrees.
The source elbow bend changes only about 10 degrees there: this is not a source
frame discontinuity. The geometry candidate has three jumps over 60 degrees at
57.1, 62.433 and 67.567 seconds. The hip-mapping candidate moves the outliers to
57.1, 120.267 and 195.167 seconds. These require continuity checks before promotion.

## Cross-motion checks (task 313)

Each row averages two continuous 300-frame windows beginning at source frames
100 and 1000. These checks do not establish full-dataset quality.

| Motion | Baseline elbow/wrist/foot cm | Geometry + forearm twist elbow/wrist/foot cm |
| --- | --- | --- |
| walk1_subject1 | 9.35 / 7.51 / .53 | 4.00 / 1.13 / .57 |
| run1_subject2 | 11.30 / 4.88 / .82 | 3.21 / .54 / .45 |
| dance1_subject1 | 10.64 / 6.79 / .49 | 4.05 / 1.15 / .53 |

The axis-alignment/hip-mapping candidate worsens the second run window's foot
mean to 1.89 cm, compared with baseline 1.34 cm and forearm-twist candidate .58 cm.
Do not select it solely from the dance2 average. Tracking improvements also do
not imply lower overall joint-step RMS: the geometry candidate moves more than
the baseline and still has large isolated jumps.

## Selected configuration and final validation

Tasks 314/315 completed: fifteen limit/centering/iteration variants and nine
bend-plane variants, using continuous reference poses at twelve review windows.
The forearm-twist candidate's maximum window jump decreased from 102.46 to
50.44 degrees after adding elbow centering masks `[.15, 1, 1]`. Dynamic bend-plane
rotations had inconsistent effects and are not adopted.

Tasks 316/317 validate two masking candidates continuously and across other
motions. The selected `elbow_mask` keeps global centering **12**, joint-limit
weight **15**, and **32** IK iterations. No joint ranges or model geometry changed.

| Complete dance2 | Baseline | Selected |
| --- | ---: | ---: |
| Elbow mean error, cm (stride 10) | 11.41 | 3.64 |
| Wrist mean error, cm (stride 10) | 6.98 | 1.30 |
| Foot mean error, cm (stride 10) | .49 | .50 |
| Maximum joint step, degrees (all frames) | 103.14 | 48.37 |
| Frames with a joint step over 30 degrees | 71 | 22 |
| Frames with a joint step over 60 degrees | 8 | 0 |

Reducing global centering to 5.5 improves dance2 mean tracking further, but
increases frames with steps over 30 degrees to 95 and worsens the second run
window's foot error to 2.53 cm versus .58 cm for the selected version. It is not
adopted. The anatomical hip-mapping candidate likewise has a run regression and
is not adopted. Existing leg/chest calibration remains unchanged. The source and
robot have different anatomy and limits; the selected output still has isolated
steps up to 48 degrees and hip-position mismatch around 9 cm. These experiments
do not establish full LAFAN1-dataset quality.

Selected record:
`/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_161328_selected_elbow_mask`.
It contains original configuration backups, selected JSON files, original-rate
CSV and joint-q array, selection provenance, configuration verification, and
`amp_npz50/dance2_subject1.npz` (50 Hz, 11284 frames, 23 joints).
All full-motion output values are finite, with zero controlled-joint limit
violations, as independently checked on every frame in task 316's
`all_frame_audit.json`. Default plugin/pipeline loading and temporary-directory
regeneration match the selected active files. `configuration_verification.json`
records these assertions and active file hashes.

The calibration input is
`/home/jvwei/soma-chocolate/soma_chocolate/configs/chocolate/lafan1_v02_calibration.json`.
`generate_v02_configs.py` retains this calibration on regeneration. Original
configuration files and the original generator are backed up in the selected
record. No branch was merged or committed, and existing training jobs were not
interrupted.

The first NPZ export task 318 failed before producing an output because the
external script could not import `app`. Task 319 adds the project directory to
`PYTHONPATH`; the failed command and log remain preserved. Export validation is
recorded in `npz_validation.json`.

## Visual follow-up: 78.03, 79.82, 133.44, 133.89 s

A separate round compared shoulder centering masks, forearm axial offsets, and elbow position priority. Tasks 321–328 used CPU; 320 is invalid because its declared frame count did not match its transform buffer. Its results were retained and excluded.

Final review candidate: `elbow_pos8.0_roll0.5`, shoulder roll mask weight .5, shoulder pitch .03, elbow position weight 8; retain previous bone lengths, anchors, +20 degree forearm twist, leg calibration, IK32, global centering12 and limit15. All 6771 frames finite and within actual limits. No steps above60 degrees; maximum58.14 degrees, 51 frames above30 degrees. Average elbow position error2.07cm, wrist1.14cm, foot.51cm (stride10 metrics). Six walk/run/dance1 clips checked; foot mean range.32–.64cm, max step≤27.34 degrees.

At screenshots: elbow errors L/R (cm): 78.03=5.99/6.27;79.82=7.12/7.83;133.44=7.47/6.95;133.89=17.33/18.26. The final time still has substantial upper-arm direction error. Raising elbow priority to12 or lowering shoulder roll to.15 gave better position averages but introduced >60 degree jumps; rejected.

50Hz export task329:11284frames,23joints,all numeric arrays finite. Activity configs changed externally at21:25:59, reverting arm segment scales and parent anchors and changing arm weights. Application of this round is pending the user decision. Separate GUI uses an explicit candidate scaler to avoid mixing active config with candidate motion.

Record: `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_212650_elbow8_full_validation`.

### Expanded validation (task331)

27 windows (120frames each, at15/50/85percent) from9 other LAFAN1 files. Separate skeleton/pipeline for every configuration/window. The elbow8 candidate is rejected as universal: dance2_subject2 mean foot error1.03→5.63cm, aiming2_subject5 newly introduced73.6degree step. Its GUI and export remain experimental artifacts. Configs were not applied. Detailed metrics: `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_214118_unseen_motion_baselines`.

## 2026-10-09 optional root initialization

Implemented `initialize_root_from_targets` (default false); Chocolate LAFAN1 enables it. Each motion uses its own first mapped floating-root body target; articulated initial guesses remain unchanged. Backups and production/manual-seed parity outputs: `20261009_222359_production_root_parity`. Active weights and offsets were preserved.

Root-aligned validation: 9 motions × 3 independent 120-frame windows. Previous / elbow8 mean elbow errors 3.49 / 2.13 cm; mean foot errors 0.452 / 0.489 cm; >60-degree steps 1 / 0. Full elbow8 motion checks: dance2_subject1 6771 frames (58.14-degree max, zero >60); dance2_subject2 6771 (79.58-degree max, two >60); run2_subject4 7345 (44.43-degree max, zero >60); aiming2_subject5 9172 (24.02-degree max, zero >60). All outputs finite with zero joint-limit violations. Position metrics sampled every 10 frames on full motions; jumps and limits checked on all frames. This candidate is not universally stable: dance2_subject2 still needs continuity work and dance2_subject1 at 133.89 s retains substantial arm error.

Records: `20261009_221604_root_aligned_generalization`, `20261009_221604_root_aligned_whole_motions`. Candidate elbow8 profile remains isolated; active calibration weights were not replaced.

## Shoulder branch continuity after model correction

Candidate pitch mask 0.05 verified on both full dance2 clips (maximum steps 57.77 / 58.21 degrees, zero >60 steps), plus 12 motions / 36 windows (elbow mean 2.26 cm, zero >60). Model change only affects shoulder mesh and two inertia cross terms; body/joint kinematics match git HEAD. 133.89s elbow errors remain 17.33/18.26 cm. Active weights/offsets preserved; candidate and model snapshot stored in `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_224000_pitch005_current_model_full`; detailed report `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_224000_pitch005_current_model_full/tuning_record.md`. 50Hz dance2_subject1 exported and native GUI started.

## Experimental whole-trajectory arm fitting

133.89s elbows17.33/18.26->5.50/7.80cm; full dance2_subject1 max elbow18.50->10.94cm and step57.77->31.18degrees. Whole-file dance2_subject2 regresses max elbow17.15->24.32cm (171.47s), so not adopted as universal default. Position-only arm refit with temporal regularization retains root and legs; original arm rotation constraints omitted. 50Hz main export and native GUI candidate retained. Details: `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_225616_full_arm_trajectory/tuning_record.md`. Adaptive reference-window experiment rejected.

## 2026-10-10 shoulder transition investigation

Continuity and correct IK branches take priority over positional averages. Full bend-plane constrained candidate has zero detected identifiable plane reversals and backwards upper directions at30/50Hz on both dance2 clips, but further source-rate inspection exposes a shoulder path transition at68.13s in subject2. A300-frame isolated refit avoids the +90/-164-degree shoulder plateau and reduces right-arm peak step32.92 to12.99degrees. Mean elbow/wrist errors2.96/2.94cm. Window boundaries are not yet continuous with the full candidate; no splice or active profile replacement was made. This is a local improvement, not full-motion acceptance. Record: `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_232532_bend_plane_trajectory_full/shoulder_transition_20261010_095649/findings.md`.

### Full shoulder continuity v4 candidate

Whole-file reoptimization (first/second difference weights4/8) avoids local-window joins. Complete dance2_subject1/2 arm max frame steps26.94/32.92→18.91/17.45degrees at30Hz; mean elbow errors3.22/3.31cm. Both sides converge, including previously budget-limited second-right. All-frame finite/actual-limit audit and identifiable bend-plane/upper-direction checks pass at30/50Hz. Source-relative rate check confirms the68.13s slow-source shoulder transition is absent. Full run2_subject4/aiming2_subject5 additionally verified (7345/9172frames); arm maxima16.14/8.12degrees; zero detectable direction reversals or limits violations. Three additional120frame walk/run/dance windows also checked. All four full clips exported at50Hz. Root and legs remain identical to their native baselines, with lower-body whole-robot peaks up to37.15degrees remaining.

Native CUDA GUI for main225.7s clip is running; CPU OpenGL viewer attempt segfaulted after startup and its log was retained. Position errors can still be substantial (second wrist max29.50cm); user visual acceptance is pending. Production weights/offsets remain unchanged. Evidence, commands, model snapshot, metrics, checks and export hashes: `/home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261010_221348_shoulder_continuity_full/tuning_record.md`.
