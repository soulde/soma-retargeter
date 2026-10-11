# Chocolate AMASS torso geometry v2 — 2026-10-10

## Diagnosis and change

Crawl had mean forward shoulder offsets +7.74/+8.69cm in model torso coordinates, with vertical offsets +4.29/+6.25cm. The original target placed the full torso-pelvis .3175m mount along calibrated pelvis Z. MJCF instead has .100m, .062m and .1555m translations in different waist/chest frames.

The new scaler adds existing human spine1 and spine2 reference nodes (no robot joint added) and splits anchors: spine1 is .100m along pelvis Z, spine2 is .062m along spine1 Z, spine3 has zero parent anchor and .1555m along calibrated chest Z as its local position offset. This approximates the model waist-frame contributions using source spine frames. Total neutral mount .3175m preserved. Shoulder/arm bone lengths, all IK weights, limits and first-frame arm trajectory initialization retained.

Crawl shoulder mean error50Hz10.14→3.62cm, wrist4.77→2.52cm, peak wrist13.57→5.96cm. Shoulder mean signed forward offsets now -2.67/-1.12cm; smaller residual bias remains. This is not exact human/robot waist correspondence.

## Complete-motion regression

| Clip | Wrist mean error50Hz cm before → after | Shoulder mean cm after | Max arm step50Hz° | Max all hinge step50Hz° |
|---|---:|---:|---:|---:|
| crawl | 4.77 → 2.52 | 3.62 | 3.69 | 7.23 |
| cartwheel | 5.33 → 5.24 | 4.31 | 6.96 | 16.36 |
| dance | 1.45 → 0.66 | 1.06 | 3.78 | 6.39 |
| kick | 1.96 → 1.40 | 1.82 | 6.23 | 20.23 |
| jump | 1.85 → 1.70 | 1.64 | 5.20 | 9.16 |
| back_wipe | 2.03 → 1.22 | 2.32 | 3.49 | 5.07 |
| walk_run | 2.62 → 2.44 | 2.35 | 5.39 | 12.67 |
| wipe_arm | 1.39 → 1.73 | 3.70 | 4.59 | 4.59 |

Eight complete motions tested, at native120Hz and exported50Hz. All values finite, 23 joint limits checked, no detectable arm/thigh direction reversals or elbow/knee bend-plane reversals. Plane checks apply only when both bend sines>.25. These checks do not replace user review of motion expression, and do not validate allKIT/AMASS. Higher knee motion in kick is consistent with fast source knee extension documented in the preceding regression.

Wipe-arm mean wrist residual increased approximately.35cm; cartwheel mean improved slightly, but peak wrist50Hz increased17.96→21.05cm. Previous visually accepted cartwheel result is retained. Waist/leg trajectory is unchanged by the arm refit relative to each new native solve, but differs from the old profile because native torso geometry changed. Full-body maximum steps are shown explicitly above. No default per-frame IK continuity guarantee: arm results still use the isolated whole-trajectory pass. Geometry-only native cartwheel still has large arm switching.

## Ownership and artifacts

Updated only active Chocolate SMPL-X pair and its canonical smplx_v02_calibration.json. Backup: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/active_config_backup. Other source configuration hashes checked unchanged. Original dataset/model/exports and existing processes retained.
Experiment: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry. Pueue401–403 succeeded; wrappers, full logs, frozen candidate configurations and independent audits retained. New50Hz exports are in each clip's amp_npz50 directory. GUI launcher for improved crawl: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/crawl/gui.sh.

The shared retargeter checkout is currently feat/g1-to-chocolate-config; this round makes no commit or branch switch, preserving concurrent work. Previous accepted cartwheel remains untouched. comparison.json holds detailed before/after results; provenance.json holds modified/protected paths.
