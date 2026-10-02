# Robot-Feasible Motion Retargeting Design

## Goal

Retarget complete motion clips into robot-feasible trajectories by prioritizing robot constraints over exact source-pose tracking. Preserve every frame and its timing; report the few intervals that remain infeasible instead of deleting, reordering, or joining frames.

## Confirmed requirements

- Robot feasibility has priority when source tracking and robot constraints conflict. The optimizer may accept larger source tracking error to remain feasible.
- Retain the original number and order of samples and the source timing. Do not filter failed frames or create discontinuities through removal or concatenation.
- Treat joint limits, parallel-ankle kinematic feasibility, foot geometry/contact conditions, and closed-chain geometry as feasibility constraints.
- Penalize or project infeasible candidates during optimization; do not rely on a final clamp as the only constraint mechanism.
- Add temporal velocity and acceleration regularization so framewise feasibility does not create discontinuous motion.
- Mark only residual failure intervals and include enough metrics to diagnose them.
- Keep the project on the upstream Newton IK and simulation architecture where possible. Any compatibility code must be narrowly scoped to model representation and expose verifiable behavior.

## Current implementation

`SomaRetargetingPipeline.execute()` runs a frame loop. `BasePass` updates one frame of end-effector targets and solves IK using the previous result as the next seed. Existing objectives cover end-effector position/rotation, a soft joint-limit objective, and a smooth preference near selected joint limits. That smooth filter is not a temporal velocity or acceleration objective. After the pass chain, `JointLimitClamper` clamps recorded coordinates, so a post-clamp result can differ from the pose whose tracking objectives were solved.

`pipeline_utils.create_robot_builder()` imports MJCF with `ModelBuilder.add_mjcf()`. Newton's IK solver optimizes joint coordinates against its configured objectives; it does not automatically add the model's equality constraints to those objectives. Equality data can therefore exist in the model without being enforced by the kinematic IK pass.

## Closed-chain model audit

The user-provided model is `/home/jvwei/soma-parallel/soma_parallel/configs/parallel/mjcf_close/xpang_urdf_aligned.xml`, with referenced meshes under `symmetric_meshes/`. It has two ankle mechanisms, each represented by two rocker links and two rod links. Four `<connect>` equality constraints join sites on the rods to sites on the ankle body. The MJCF declares the rod joints as `type="ball"` and defines bounded rocker hinges and corresponding motor actuators.

The project's lockfile requires Newton 1.3.0, but the pre-sync local `.venv` had Newton 1.0.0. That stale environment imported 21 bodies, 20 generalized coordinates, and four `CONNECT` constraints, while incorrectly mapping each explicit MJCF ball joint to a one-DOF `PRISMATIC` joint. After `uv sync --locked`, Newton 1.3.0 imports the same model as 21 bodies, 25 joints, 40 generalized DOFs, and 48 coordinates. The four rod joints are `BALL` with three rotational DOFs each; the four `<connect>` constraints are retained and also represented by loop-closing ball joints in the builder. The repo dependency is already at the upstream version with the needed ball-joint importer support; no project-local importer patch is needed.

Model fidelity remains a regression-test requirement: ensure the development environment uses the lockfile, the four rod joints remain `BALL`, and all four named connect constraints survive import. Newton's IK objectives still do not automatically enforce the MJCF equality constraints, so the retarget solve must explicitly handle closure feasibility or use a verified constraint-solving pass. Physical replay must use the representation-verified model.

## Architecture

### 1. Model fidelity gate

Add a robot-model audit that loads the configured model and compares expected source elements with Newton's resulting model: body and joint names/types, generalized-coordinate dimensions, joint limits, equality-constraint labels/types, and actuator-to-joint mapping where available. For this parallel ankle, the audit must verify four rod ball joints with the intended rotational degrees of freedom and four enabled site-connect constraints. A mismatch must stop feasibility optimization with a clear diagnostic.

### 2. Feasibility terms in the retarget solve

Keep the upstream frame target, FK, Jacobian, and IK solver flow on the registered virtual retarget model. Newton 1.3.0's IK optimizer is unsafe for models containing imported loop joints (memory corruption was reproduced); handle the separate physical closed model with a CPU equality-constrained projection driven by Newton FK and SciPy SLSQP. The initial constraint groups are:

- joint coordinate limits, including limit violations before any output projection;
- ankle linkage reachability and motor-coordinate limits derived from the closed-chain model and actuator mapping;
- closed-loop site separation for each equality connection;
- foot geometry and contact targets already available to the pipeline.

Robot feasibility has higher priority than end-effector tracking. Constraint residuals and their Jacobians must be independently checked against finite differences or a trusted simulator result. If a feasible solution cannot be found for a frame, retain the best candidate and mark that frame for interval reporting rather than silently changing sequence length.

The design does not assume that a soft penalty alone is a hard guarantee. The selected solver strategy must enforce accepted-state feasibility by bounded coordinates, projection with a subsequent constraint solve, or another verified constrained solve. Final clamping alone is insufficient.

### 3. Temporal trajectory regularization

Add terms that depend on adjacent output states, not only the current frame. Use joint velocity and acceleration with the actual sample interval. Because current IK is framewise, this requires either a multi-frame window/trajectory objective or an explicitly validated sequential method that includes previous states and avoids irreversible greedy choices. Evaluate both options on representative clips and choose the smallest approach that achieves the required continuity and feasibility. Do not retime or remove samples as a hidden smoothing operation.

### 4. Validation and failure reporting

Validate the unmodified full sequence at these layers:

1. Numeric validity: every exported coordinate and transform is finite.
2. Kinematic feasibility: joint and ankle motor ranges are respected; closed-loop site residuals are below model-derived tolerances.
3. Temporal quality: per-joint velocity and acceleration metrics are measured using source sample timing.
4. Task fidelity: end-effector tracking error is measured and reported as the optimization trades it for feasibility.
5. Physical replay: run a short, bounded replay with the representation-verified Newton model and report solver/constraint failures and residuals.

Produce a sidecar report containing per-frame metrics and contiguous failure intervals. The motion output keeps the original frame count, ordering, and timestamps even when intervals are flagged. Thresholds must be derived from the model, solver tolerances, and agreed motion acceptance criteria; do not invent universal constants.

## Alternatives considered

1. **Extend the current per-frame objectives only.** This is the smallest change and can express joint or other single-frame residuals, but it does not naturally enforce temporal acceleration and does not make Newton equality constraints active in IK. It is insufficient as the complete solution.
2. **Jointly optimize a multi-frame window.** This directly couples tracking, limits, closure, velocity, and acceleration while preserving frame timing. It is the recommended trajectory method if the model audit shows the residuals can be differentiated and solved robustly at practical window sizes.
3. **Run physical replay/correction after existing IK.** This is useful as an early diagnostic and final validator, but replay alone cannot make output feasible. Keep it as a validation stage; use it as a correction stage only if experiments prove stable convergence and bounded cost.

## Rollout

1. Establish the current Newton/MJCF import behavior with focused tests and resolve ball-joint model fidelity.
2. Build a baseline report on a short known-failing clip and one representative control clip. Record un-clamped joint values, closure errors, tracking, temporal metrics, and replay behavior.
3. Add feasibility constraints in the solve, starting with model-derived coordinate and parallel-ankle constraints.
4. Add temporal coupling and compare per-frame and windowed optimization on the same clips.
5. Run short GPU validation only when the device is available and not occupied; then evaluate the full representative set before enabling the path by default.

## Acceptance criteria

- The model audit fails for the currently observed ball-to-prismatic import and passes only for a representation-preserving model.
- Outputs retain the input frame count, order, and sample times; no bad frame is dropped or stitched around.
- Accepted frames contain finite values and satisfy configured joint, ankle-mapping, foot, and closed-loop tolerances.
- Velocity and acceleration metrics show no new spikes beyond agreed limits; source tracking error is reported for trade-off review.
- Remaining infeasible frames are reported as contiguous intervals with reasons and metrics.
- Short known-failure and control clips pass CPU-side model, objective, and reporting tests; bounded GPU replay passes before full-batch use.

## Out of scope

- Changing or editing files under `soma-parallel`.
- Silently rewriting the supplied MJCF or changing the robot's physical topology.
- Dropping, reordering, interpolating across, or concatenating frames to hide infeasibility.
- Changing unrelated source loaders, dataset support, robot selection, GUI behavior, or the general retargeting algorithm beyond the constraint and model-compatibility extensions described here.
