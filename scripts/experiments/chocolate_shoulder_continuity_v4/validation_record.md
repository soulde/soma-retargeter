# Shoulder continuity candidate v4 — 2026-10-10

## User acceptance criteria

Continuous motion and correct IK branches take priority over small positional errors. Final motion expression requires user visual confirmation. This candidate is isolated; production retarget weights/offsets were not replaced.

## Investigation and change

The previous bend-plane candidate had a right-shoulder path transition around68.13s in dance2_subject2:32.92 degrees per30Hz frame while source upper/fore/bend-plane directions in torso coordinates changed only2.86 degrees. Simple plane-reversal checks missed this shoulder path problem. A300-frame experiment with stronger whole-trajectory regularization escaped the +90/-164-degree shoulder pitch/roll plateau. Local output was not spliced into the full motion.

Both complete dance2 clips were reoptimized from the previous full candidate, retaining all6771 frames at30Hz (225.7s). First-difference weight4, second-difference weight8; elbow/wrist weights8/6, source bending-plane weight2*sqrt(sin bend), elbow bend-angle weight2, max320 least-squares evaluations per arm. Original arm rotation and centering residuals remain omitted in this experimental pass. Elbow bound avoids reverse hyperextension beyond model geometric straightness; actual model joint limits remain unchanged. Only8 arm joints change; floating root and15 waist/leg joints remain bit-for-bit equal to native baseline.

Model SHA256:37bb2c3bba073a00dd9c3e0c02630f7be82c780bc7e5ea6ab615d757b70c92b7. Snapshot and configuration/source provenance are in this folder. CPU-only fitting, single-thread BLAS, sequential Pueue group chocolate-retarget-checks; executable wrappers preserve workdir/environment/output paths. jobs.json records task IDs. No random multistart in this round.

## Full dance2 checks

| Clip | Previous arm max step | Current arm max step | Elbow mean/max cm | Wrist mean/max cm |
|---|---:|---:|---:|---:|
|subject1|26.94deg|18.91deg|3.22/13.54|3.24/17.80|
|subject2|32.92deg|17.45deg|3.31/21.09|3.11/29.50|

All four arm solves terminate by ftol (main9/26 evaluations, second41/43), rather than previous second-right evaluation-budget exhaustion. Whole-robot max steps31.18/30.97degrees remain in unchanged lower-body trajectories; these are not arm maxima.

All-frame MuJoCo audit: finite values, zero actual-joint limit violations. Foot mean/max errors remain0.506/4.410cm and0.490/4.183cm. Identifiable source/robot bent-elbow frames (sin bend>.25) have zero plane reversals (>90deg), and there are zero backwards upper-bone directions, at both30 and50Hz. Near-straight bend planes are ambiguous and excluded. These tests do not prove every possible IK branch is correct.

Additional source-rate audit: previous second-right contains one fast-joint/slow-source event68.10–68.20s (joint step>15deg while identifiable source directions in torso coordinates step<5deg). Current two clips contain zero such events. This is a diagnostic threshold, not a physical actuator speed limit. Current maximum second differences are5.03–5.54deg, vs prior9.55–11.91deg.

50Hz exports: each11284 frames,23 joints,28 bodies, all numeric arrays finite; separate CSV/NPZ files under each clip directory. Branch checks at50Hz apply to resampled q, while NPZ finite/fps/shape checks apply to exported files. Source-rate interpolation and body FK export are preserved.

## Other motions

120-frame windows from dance1_subject1, walk1_subject1, run1_subject2 all converge with zero optimizer-detected identifiable plane reversals. Elbow/wrist mean errors3.93/3.41cm,2.93/2.88cm,3.89/3.45cm. This is window coverage, not entire-file coverage. Complete run2_subject4 and aiming2_subject5 checks are additionally submitted in heldout_full; their independent audits and metrics determine generality, not these three windows alone.

## GUI and limitations

Native retarget GUI for main clip: dance2_subject1/retarget_gui_cuda.sh. It displays original30Hz source,50Hz robot and scaled overlay, full duration, loop, starts133.44s. Title includes shoulder continuity v4 full trajectory. The initial CPU OpenGL attempt hit a kernel-reported segmentation fault at22:18:55 after GUI_READY; CUDA viewer is used, matching previously working viewer. Fitting and audits remain CPU. Existing GUI and training processes were preserved.

Residual localized errors are substantial, especially second clip wrist max29.50cm; they require visual assessment of motion expression. No claim of perfect IK/general LAFAN1 acceptance is made.

## Completed whole-file held-out validation

Pueue382/383 succeeded. Complete run2_subject4 (7345frames at30Hz,244.8s) and aiming2_subject5 (9172frames,305.7s), matching frozen scaler configuration from dance2. Native rooted elbow8 trajectories initialize these two additional clips; torso/leg coordinates remain identical to those baselines. Thus their starting arm seeds differ from the previous bend-plane dance2 seeds, providing another initialization check.

| Clip | Arm max step degrees | Elbow mean/max cm | Wrist mean/max cm |50Hz frames|
|---|---:|---:|---:|---:|
|run2_subject4|16.14|2.98/13.68|2.67/19.40|12241|
|aiming2_subject5|8.12|1.88/9.10|2.08/6.59|15286|

Both full clips converge by ftol, are finite, have zero actual limit violations and zero identifiable bent-plane/upper-direction reversals at30 and50Hz. Rate audit reports no fast-joint/slow-source events in either candidate. Native run2 had two such left-arm events around191.33s/201.07s, which disappear. Whole-robot max37.15/24.02deg occurs in unchanged lower-body trajectories; arm-only maxima are listed above. This remains four complete motions plus three windows, not the whole LAFAN1 dataset.

Final exported NPZ files independently checked for finite numeric arrays,50fps,23 joints,28 bodies and quaternion unit norms (max error4.77e-7). SHA256/frame counts recorded in final_export_validation.json. Model hash rechecked after all jobs.

CUDA GUI session chocolate_continuity_v4_cuda_gui verified alive after startup; initial CPU viewer segmentation fault retained in notes/logs. Monitor with `tmux -S /tmp/codex-tmux-sockets/chocolate.sock attach -t chocolate_continuity_v4_cuda_gui` or `tmux -S /tmp/codex-tmux-sockets/chocolate.sock capture-pane -p -t chocolate_continuity_v4_cuda_gui -S -30`.
