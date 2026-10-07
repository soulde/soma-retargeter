# Closed-chain projected IK

Goal: rocker motor coordinates must determine the foot pose through connect constraints during retargeting. Serial retargeting remains compatible. No temporal smoothing or dynamic stepping.

Implementation:

- Preserve existing closed-chain work on `feat/closed-chain-projected-ik` in the three participating repositories; leave unrelated edits unstaged.
- Add a MuJoCo kinematic backend: close connect constraints using passive-coordinate Newton iterations, then construct T with C T = 0 and expose J_eff = J T. Use tangent-space increments for free/ball joints, damped solves, limits, line search and explicit failure on invalid closure.
- Integrate an opt-in closed_chain_ik configuration with the existing BasePass target interface and Newton named-state conversion. The CPU analytic backend bypasses CUDA graph capture. Serial targets retain the existing Newton solver.
- Disable the incompatible unconstrained post-processing pass for the closed-chain target. Its foot targets are handled inside the constrained solve.
- Verify analytic Jacobians against re-closed finite differences, active-coordinate preservation, limit behavior, serial degeneration and the real parallel model. Smoke-test a short BVH retarget without overwriting existing output.

Acceptance: changing rocker motor angles changes foot pose; every accepted IK candidate meets closure tolerance; projected derivatives match finite differences; existing serial tests pass.

Completed: core, adapter, parallel config and documentation. Verification: 34 selected tests pass including a serial DR02 short motion and real parallel BVH frames 520–527. A separate existing DR02/LAFAN1 reference calibration test fails by 0.04432422 m before executing IK; no changes were made to that calibration work.
