# Closed-chain retargeting

The opt-in `closed_chain_ik` retargeter setting selects position-level constrained IK. Serial targets without this setting keep the existing Newton IK solver.

Install the additional dependency with `pip install -e '.[closed-chain]'`. The implementation is verified with MuJoCo 3.8.1.

```json
{
  "enable_post_processing": false,
  "closed_chain_ik": {
    "active_joint_names": ["motor_joint"],
    "tolerance_m": 1e-6,
    "closure_iterations": 80,
    "projection_damping": 1e-8
  }
}
```

Specify all independent scalar motor joints by name. Free-root coordinates are independent automatically; all other joint tangent coordinates are passive. Active site-based MJCF connect equalities supply closure constraints. Other equality types are rejected explicitly.

For each candidate, passive-coordinate Newton iterations close the chain without dynamics. MuJoCo's analytic site Jacobians form `C_a` and `C_p`. A damped SVD gives the tangent map `T = [I; -C_p† C_a]`; the optimizer uses `J_eff = J T` for position and SO(3) orientation errors. Free and ball rotations use three-dimensional tangent increments, integrated back into unit quaternions. Scalar and ball-angle limits are enforced during candidate evaluation. Infeasible candidates are rejected; failure to close the initial state raises an error.

There is no temporal smoothing objective. Previous joint state is used as the next initialization. Step lengths and line search control the local nonlinear solve; they are not frame-to-frame filters.

LM directions now include linearized joint-limit inequalities on the full
projected tangent, including passive hinge/slide joints and ball cone angle
gradients. Interior directions retain the original dense solve; directions
crossing a limit use a small SLSQP quadratic subproblem. The nonlinear limit
and closure checks still guard every accepted candidate. This prevents a
passive ankle at its limit from repeatedly rejecting outward directions until
a later frame suddenly catches up. Limits and closure tolerance are unchanged;
this does not guarantee globally optimal or jump-free motion.

The projected tangent also includes an affine passive correction
`-C_p† C(q)` for the current nonzero connect residual. Its contribution is
included in the joint-limit inequalities, and step caps scale the entire
corrected tangent. Otherwise a warm state already at the 1e-6 m tolerance
boundary can reject every tangent candidate solely from second-order error
at a passive stop, freezing for several frames then jumping. Closure tolerance
is not increased.

On the forward-walk segment starting at source frame 910, the previous
926-to-927 right-hip jump was 21.63 degrees. With limit-aware directions it is
zero, and the right-knee change decreases from 11.63 to 2.95 degrees. The
120-frame diagnostic had no closure-candidate failures and maximum internal
closure residual 9.92e-7 m. Other knee changes still approach 10 degrees per
frame in that segment, so this is a boundary-stall fix, not proof that all
remaining motion discontinuities are resolved.

The adapter defaults to `1e-6 m` closure tolerance because exported Newton state is float32. A motor coordinate rounded at a passive joint's limit can introduce around `1e-8 m` of unavoidable closure error on the next frame. The float64 kinematic core still permits stricter tolerances for Jacobian validation. States exceeding the configured tolerance remain errors.

The solver retains a float64 warm state per environment rather than reconstructing it from its own float32 output every frame. A feasible state close to the tolerance at a passive limit can otherwise become infeasible solely through rounding: the real forward-walk failure had `9.99455e-7 m` residual before export and `1.00211e-6 m` after rounding. Warm states are used only when the public joint row exactly matches the last exported row; explicit external edits are re-imported and checked. This preserves numerical precision, not a temporal smoothing penalty. Public float32 output still has quantization error; it is not guaranteed to retain every digit of the internal closure residual.

The adapter reads existing Newton target buffers and exports the same named Newton state, including passive joints. CSV continues to export 12 commanded motor joints. No separate post-solve scalar clamp is applied because it could invalidate closure. The existing unconstrained limb post-processing pass must be disabled; foot tracking remains part of the constrained optimization.

This first backend computes analytic Jacobians on **CPU**, even when target preparation uses CUDA. It deliberately bypasses CUDA graph capture. It does not call `mj_step`, apply PD, gravity, or contact forces. It currently supports site-based connect constraints rather than general weld/tendon/mimic constraints. Near singular configurations the damped projection is approximate, and closure feasibility is checked for every accepted candidate.

Validation covers serial degeneration, motor-preserving passive closure, infeasible limits, real parallel foot sensitivity, position/orientation Jacobians against re-closed finite differences, and short real BVH retargeting with full exported-state closure checks. The existing CSV/NPZ dataset is not regenerated by this code change.

## Parallel hip/knee target calibration

The parallel closed-chain target uses its own `soma_to_parallel_closed_chain_16dof_scaler_config.json`. The uniform scale is now `0.55` (previously `0.6176470588235294`, then `0.59`) to reduce target stride, while orientation/local-offset mapping is retained. Recalibration from the neutral SOMA pose relative to robot pelvis gives symmetric world-Z translations:

| Human targets | Robot reference | Z offset (m) |
| --- | --- | --- |
| LeftLeg / RightLeg | hip_roll_link origin | +0.04511049225389838 |
| LeftShin / RightShin | knee_link origin | +0.0024773298027264967 |
| LeftFoot / RightFoot | ankle_roll_link origin, plus 5 mm upward adjustment | -0.05660048463051632 |
| LeftToeBase / RightToeBase | toe site | -0.06183889995319086 |

Each initial value averages the left/right neutral pelvis-relative height discrepancies; ankle Z subsequently received the approved 5 mm upward adjustment. Ankle targets also have a tuned `+0.04 m` local-X offset in `human_joint_offsets`, transformed by each mapped ankle orientation (not a fixed world-X shift). Root has no added world offset, but root and limb target positions change with the global scale. Current position weights are knee `2`, ankle `5`, toe `0`; their original orientation weights remain unchanged. The optional display-only pelvis alignment is not a motion-dependent retargeting offset. Existing datasets must be regenerated explicitly to use the calibration; serial configuration is not changed. The boundary-stall measurements above used the earlier scale and offsets.

## Leg direction tracking

The closed-chain configuration may opt into `direction_targets`, each with
mapped `start_body`, `end_body`, `fraction` in `(0,1]`, and nonnegative `weight`.
The parallel target uses hip-roll-to-knee and knee-to-ankle segments on both
sides, fraction `0.5` and weight `12`. A virtual midpoint's displacement from
its actual start joint tracks the scaled human segment direction, normalized
to the robot reference length. Using both actual endpoints correctly handles
intermediate joints in the hip-to-knee segment. Subtracting the start center
avoids duplicating its translation objective.
Analytic point-Jacobian differences are projected through the same closed-chain
tangent map. This is a per-frame spatial objective, not temporal smoothing;
existing position/orientation objectives, joint limits, and closure checks stay
in place. Targets without the optional section retain their original behavior.

An in-memory CPU sweep selected weight `12` with ankle local-X `+0.04 m` as a
compromise for `walk_forward_normal_004__A417.bvh`. At frame 916 (7.633 s), left
knee angle changed from -4.985 to +15.200 degrees, knee-center error decreased
from 6.12 to 3.16 cm, and ankle error changed from 1.49 to 1.87 cm. Right ankle
error increased from 1.78 to 3.02 cm, a remaining tradeoff rather than a solved
foot-tracking problem. Across all 3606 frames, maximum single-frame knee
changes decreased from 6.27/17.82 to 3.34/4.28 degrees (left/right), and internal
closure residual was at most 5.96e-8 m. On the full 2145-frame left-sideway
clip, final knee changes were at most 1.41/3.02 degrees with 3.07e-8 m closure
residual. Shin-only direction tracking had worsened its right-knee jump to
about 26 degrees, so the final configuration includes thigh direction targets
as well. These measurements do not guarantee the same quality on other clips;
no existing CSV/NPZ was overwritten. Baseline measurements predate the affine
closure repair; disabling direction targets today retains that repair.

Reproduce these comparisons with additional offsets relative to the saved
scaler configuration:

```bash
source .venv/bin/activate
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/tune_shin_direction.py --weights 0 --thigh-weight 0 --ankle-x -0.04 --frames 3606
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/tune_shin_direction.py --weights 12 --thigh-weight 12 --ankle-x 0 --frames 3606
```

## CPU performance

The parallel configuration retains its 48-iteration IK cap. Candidate line searches evaluate residuals without computing unused Jacobians. Effector metadata and local rotations are cached, target rotations are converted once per frame, and tangent projections and body Jacobians are reused within each iteration. The solver also stops after three accepted steps with relative cost improvement at most `1e-6`; this is within-frame convergence, not temporal smoothing.

On a 32-frame real turn-walk clip (plus 15 initialization frames), baseline commit `20d4ad6` took 9.07 seconds (5.18 processed frames/s), compared with 2.24 seconds (20.96 frames/s) after optimization. Both runs used the 48-iteration cap and produced the same measured foot-position RMSE (0.016685 m), foot-orientation RMSE (0.130108 rad), and maximum closure residual (9.53e-7 m). This short-clip measurement is not a full-dataset throughput guarantee.

Reproduce the in-memory comparison without writing dataset outputs:

```bash
source .venv/bin/activate
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_closed_chain_ik.py
```

Already-running processes keep their imported solver code; the optimization takes effect on the next launch.

Limited scalar and ball joint indices are also cached. Scalar clipping and ball-angle checks run in batches; range values remain live so changes to `model.jnt_range` are respected. Closure input validation reuses its clipped state instead of computing limits twice. Joint topology and limited flags must remain unchanged after constructing the solver.

A same-process comparison against `9deb0af` on the same 32-frame clip measured 2.44 versus 1.49 seconds (19.27 versus 31.50 processed frames/s). Maximum exported foot position and rotation differences were both zero, with unchanged tracking RMSE and closure residual. Compare this incremental optimization using `--baseline-commit 9deb0af` in the benchmark command above.
