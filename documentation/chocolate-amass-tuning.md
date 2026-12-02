# Chocolate AMASS geometry tuning — 2026-10-10

## Scope and ownership

Branch: `feat/chocolate-amass-config` in `/home/jvwei/soma-retargeter`.
Primary example: `/home/jvwei/datasets/RGMT/KIT/952/wipe_arm_bigcircles01_stageii.npz`.
Full example: 1365 frames at 120 Hz; export: 569 frames at 50 Hz.
Experiment directory: `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_223711_wipe_bigcircles`.

Updated only the active Chocolate `retargeting/smplx.json` and `smplx_scaler.json` pair, and added canonical `soma-chocolate/soma_chocolate/configs/chocolate/smplx_v02_calibration.json` so `generate_v02_configs.py` preserves the tuning. Original pair is in `active_config_backup` in the experiment directory. Other source configuration hashes were checked unchanged. External asset/plugin repositories contain unrelated pre-existing work; it was preserved and was not committed.

## Geometry changes

* Replace rotating shoulder/elbow/wrist position offsets with fixed anatomical shoulder anchors and segment scaling. Target upper/forearm lengths now match model lengths (0.201683 / 0.211603 m).
* Match shoulder orientation at `shoulder_yaw_link`, after all three shoulder rotations. Calibrate source upper-arm and bend-plane axes in the source local shoulder frame; frozen calibration was tested on held-out motions.
* Calibrate pelvis-to-chest and pelvis-to-hip anchors, thigh/shin segment scales, and remove contradictory mapped translations at pelvis, spine, hips, knees and ankles. Uniform scale is 0.6085891099292292, with per-segment scales preserving arm lengths.
* Position weights: elbow 8, wrist 6. Shoulder pitch/roll/yaw centering masks: 0.03. First-frame root initialization enabled.

## Results and limitations

Errors below compare model FK to the **scaled retarget targets**, not to raw human coordinates. Native per-frame IK still has a 31.02 degree maximum upper-limb step on the main example, compared with 50.52 degrees in the baseline. The configuration alone does not guarantee continuous playback.

The exported examples additionally use the isolated whole-trajectory arm refit. It optimizes eight arm joints, preserving root, waist and legs exactly, with source bend-plane and elbow-bend constraints. Temporal penalties are scaled with sample rate: D1=16 and D2=128 at 120 Hz (4 / 8 at 30 Hz). Elbows are capped at the model's geometric straight posture, approximately 75.535 degrees, to exclude hyperextended branches.

| Full clip | Elbow mean error | Wrist mean error | Max arm step 120 Hz | Max arm step 50 Hz |
|---|---:|---:|---:|---:|
| wipe_arm_bigcircles01 | 2.67 cm | 1.39 cm | 2.06° | 4.94° |
| wave01 (held out) | 1.66 cm | 1.82 cm | 2.11° | 5.07° |
| walking_forward_4steps_right (held out) | 0.97 cm | 0.81 cm | 0.45° | 1.08° |

Independent MuJoCo FK audits at both rates found finite values, zero joint-limit violations, zero detectable bend-plane reversals and zero upper-arm backward directions on all three clips. Plane checks apply when both human and robot elbow bends have sine >0.25; near-straight branch ambiguity still needs visual review. Main shoulder anchor error remains about 5.27 cm, and the native chest residual about 5.6 cm. Held-out native knee residuals are about 5–6 cm. These three files do not establish generality across all AMASS.

The main baseline mean left/right wrist errors were 13.21 / 12.20 cm. Main native left/right ankle errors fell from 4.35 / 4.77 cm to 0.09 / 0.05 cm. Whole-trajectory processing increases some position residuals in exchange for continuity and bend-plane tracking.

## Artifacts and reproduction

Primary export: `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_223711_wipe_bigcircles/trajectory/amp_npz50/wipe_arm_bigcircles01_stageii.npz`.
Held-out exports: `heldout/wave/amp_npz50` and `heldout/walk/amp_npz50` under the experiment directory.
Native GUI script: `/home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_223711_wipe_bigcircles/retarget_gui.py` (prepared, not started in this round).

CPU commands are retained in `run.sh`, `run_geometry.sh`, `run_body_geometry.sh`, `trajectory/run.sh`, `run_heldout.sh`, `run_audit_export.sh` and `run_heldout_audit.sh`. They activate `/home/jvwei/soma-retargeter/.venv`, set explicit PYTHONPATH and single-thread BLAS, and run through Pueue group `chocolate-retarget-checks`. Pueue IDs: 384–391. Task 386 failed because setup used the system Python without scipy, so its wrapper was missing; corrected setup used the project venv and task 387 succeeded. Final native audits/exports: tasks 390 and 391 succeeded.

`provenance.json` contains source/model hashes and modified/protected paths. Snapshot scripts in `scripts/experiments/chocolate_amass_geometry_20261010` reference the retained experiment files; they are research scripts, not an integrated default pipeline pass. Re-runs must use new output directories; audit exporters refuse to overwrite existing CSV/NPZ results. Source datasets and model were not changed. Visual motion acceptance remains pending user review.
