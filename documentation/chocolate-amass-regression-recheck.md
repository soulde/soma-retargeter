# Chocolate torso v2 regression recheck — 2026-10-11

Scope: recheck cartwheel wrist peak, arm-circle wrist mean, jump elbow mean and kick arm step. Existing datasets, active geometry configuration and previous accepted exports unchanged this round. Experiment directory: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/recheck_20261010_235401

## Cartwheel

Worst new wrist error50Hz is left wrist at2.52s:21.047cm. Old same-frame error13.537cm; old clip-wide peak17.961cm. New shoulder pitch -88.718deg is close to its lower limit, roll50.369deg, yaw-15.575deg; old same-frame pitch-15.239deg, roll122.592deg, yaw56.210deg. Elbow-plane cosine.893 remains positive. This illustrates why a passing elbow plane check does not establish a good shoulder solution. The new/old torso world orientation differs18.426deg at this frame; copying old motor angles does not preserve old world arm orientation.

Single-frame refit with unchanged limits and objective coefficients, temporal terms removed, found a feasible solution with wrist2.454cm, elbow6.173cm, pitch47.146deg, roll147.643deg, yaw109.658deg; plane cosine.971 and no upper-arm backwards. This proves the isolated pose can be expressed; it is not a verified continuous whole-motion repair.

Whole-trajectory probes retained root/waist/legs. Old-trajectory initialization yields mean wrist4.54cm but peak25.48cm and max arm step10.08deg at50Hz. A world-orientation-transferred old-arm seed gives nearly the same result, peak25.48cm. These trade the original bad interval for worse error elsewhere and are rejected. Alternate-angle initialization resulted in55 detected elbow-plane reversals and43 upper-arm backwards at50Hz; audit rejected it and no NPZ was exported. Three initialization probes did not produce a superior continuous trajectory; further work requires reassessing joint-space temporal regularization versus geometric branch selection, not continuing blind seed trials.

Keep the previously user-accepted cartwheel output for review/playback. Do not label the v2 cartwheel as a replacement accepted by the user. Shared torso geometry remains because the preceding eight-clip regression showed major improvements in other motions; no additional active config change in this recheck.

## Other local regressions

Arm circles: mean wrist1.388→1.733cm but peak6.195→4.621cm, mean elbow2.666→1.285cm, and shoulder5.271→3.697cm. At the worst new wrist frame10.32s, old wrist5.033cm versus new4.621cm; nearby shoulder angle trajectory is continuous and plane cosine.984. Isolated frame fit can reduce wrist error further, but whole-trajectory result trades tracking residual for smoothness.

Jump: mean elbow1.454→1.684cm, while shoulder2.432→1.644cm and wrist1.849→1.697cm. At1.12s, wrist5.747cm, plane cosine.982. Single-frame fit can track wrist.387cm and elbow.466cm; the whole-trajectory continuous objective sacrifices tracking accuracy here. No direction reversal detected; source expression still needs visual review.

High kick: max arm50Hz step5.839→6.229deg at1.38s, right shoulder yaw, with neighboring angles -17.14,-22.96,-28.99,-35.17,-41.40,-47.59,-53.64,-59.45deg. This is a continuous turn, not an isolated jump. Mean wrist1.957→1.401cm and peak8.991→7.552cm. Torso rotation error at the wrist peak1.02s improves31.629→11.487deg.

Errors are relative to scaled targets. Checking joint limits and bend planes does not prove all shoulder IK branch choices are acceptable. Four datasets were checked at every50Hz sample, with separate single-frame120Hz-source/50Hz-target feasibility probes. Complete original120Hz/50Hz audits remain in preceding experiment. No successful single-frame solve was substituted into a playback trajectory.

## Records

Pueue404 diagnosis success,405 rejected alternate seed (failed guard),406 feasibility success,407 world seed audited but rejected on peak/continuity regression. Detailed data: diagnosis.json, root_rotation_comparison.json, torso_orientation_diagnosis.json, single_frame_feasibility.json, review_summary.json, per-frame old/new NPZ traces, and regression_recheck.png.
