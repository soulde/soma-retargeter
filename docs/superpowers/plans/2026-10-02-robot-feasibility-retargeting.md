# Robot-Feasible Motion Retargeting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retarget full motion clips into robot-feasible trajectories while preserving every input frame and marking residual infeasible intervals.

**Architecture:** Keep Newton 1.3.0's upstream MJCF importer and the registered 12-DOF virtual retarget/export model. When an installed target package provides a separate closed-chain MJCF, project the virtual model's scalar joint solution through a SciPy SLSQP equality-constrained solve whose residuals come from Newton FK. Do not pass looped models to Newton's IK optimizer (Newton 1.3.0 corrupts memory on that path). Then optimize the complete exported sequence with temporal velocity/acceleration coupling and report frame-level feasibility without deleting samples.

**Tech Stack:** Python 3.12, Newton 1.3.0, Warp 1.16, NumPy, pytest (add as a locked development dependency before running the suite; it is not currently installed in `.venv`).

**Spec:** `docs/superpowers/specs/2026-10-02-robot-feasibility-retargeting-design.md`

## Global Constraints

- Use the versions in `uv.lock`; run `uv sync --locked` before tests that exercise Newton import behavior.
- Keep the test runner reproducible in the project environment: add a `test` dependency group for pytest and update `uv.lock` as the first implementation change, then sync with `uv sync --locked`.
- Do not modify files under `/home/jvwei/soma-parallel`; tests use a small self-contained MJCF fixture.
- Preserve input sample count, ordering, and timestamps; never filter, reorder, or concatenate failed frames.
- Prioritize robot feasibility over source-pose tracking and report the resulting tracking error.
- Use the upstream Newton model importer and FK interfaces; add only the feasibility and temporal objectives required by the spec. The closed-loop projection uses SciPy constraints because Newton's looped-model IK optimizer is unsafe in the locked version.
- Do not replace the registered virtual retarget model with the physical closed-chain model: the parallel target's CSV contract contains 12 actuated scalar joints, while the physical model also contains passive ball and rocker coordinates.
- Keep tests CPU-capable; only run GPU replay when a GPU is available and not occupied.

## Review Focus

- A stale Newton environment maps MJCF ball joints incorrectly — pin the locked-version model contract in Task 1.
- Site-based closure anchors can be mapped to the wrong body/frame — test local anchor residuals and Jacobians in Task 2.
- Ball-joint quaternion sign flips can look like large temporal jumps — test sign-invariant angular differences in Task 3.
- An unreachable ankle target can trigger projection that breaks loop closure — test the accepted-state constraints and preserve/flag the frame in Tasks 2 and 4.
- Nonuniform sample intervals can corrupt velocity and acceleration metrics — test use of per-frame timestamps in Tasks 3 and 4.

---

### Task 1: Pin the locked Newton closed-chain import contract

**Files:**
- Create: `tests/fixtures/parallel_ball_closure.xml`
- Create: `tests/test_parallel_mjcf_import.py`

**Interfaces:**
- Consumes: `newton.ModelBuilder.add_mjcf()` from the locked Newton dependency.
- Produces: a test fixture with a ball-jointed rod and a site-based `<connect>` loop, plus assertions for imported Newton joints and constraints.

- [ ] **Step 1: Write the failing import-contract test**

Create a minimal MJCF with two `type="ball"` rod joints and two site-based `<connect>` entries. Assert that import yields `JointType.BALL` with three angular DOFs per rod and preserves both named closure constraints/loop joints.

- [ ] **Step 2: Run the test against the current environment**

Run: `WARP_CACHE_PATH=/tmp/soma-retargeter-warp-test-cache .venv/bin/python -m pytest tests/test_parallel_mjcf_import.py -q`
Expected: PASS with Newton 1.3.0; the check must fail clearly if Newton is absent or below the tested import contract.

- [ ] **Step 3: Make the test use the supported public model fields**

Read finalized Newton 1.3 model data through the namespaced `model.mujoco` equality fields where available; avoid deprecated top-level equality properties.

- [ ] **Step 4: Run the regression test and confirm the environment version**

Run: `WARP_CACHE_PATH=/tmp/soma-retargeter-warp-test-cache .venv/bin/python -c 'import importlib.metadata as m; print(m.version("newton"))'`
Expected: `1.3.0`, followed by a passing fixture test.

- [ ] **Step 5: Commit**

Commit the fixture and import-contract test as `test: pin Newton parallel MJCF import contract`.

### Task 2: Add closed-model projection, loop-closure and accepted-state feasibility

**Files:**
- Create: `soma_retargeter/pipelines/robot_feasibility.py`
- Add: a closed-chain projection that matches scalar joint labels between the virtual source model and physical MJCF
- Modify: `soma_retargeter/pipelines/soma_retargeting_pipeline.py`
- Test: `tests/test_robot_feasibility_objectives.py`

**Interfaces:**
- Consumes: Newton loop-closing ball-joint indices, `joint_parent`, `joint_child`, `joint_X_p`, `joint_X_c`, model joint limits, and configured actuator coordinates.
- Produces: `IKObjectiveLoopClosure(model, loop_joint_indices, weight)` contributing three point-coincidence residuals per enabled connect constraint; a projection that returns the original virtual coordinate layout; a frame evaluator returning joint-limit, actuator-range, and loop-gap metrics.

- [x] **Step 1: Write tests for loop-gap residuals and accepted-state limits**

Cover zero residual at a closed rest pose, a nonzero residual after moving one side, all four connections in the parallel model fixture, and joint/actuator range violation metrics before final clamping.

- [x] **Step 2: Validate analytic derivatives against finite differences**

Perturb each influencing hinge coordinate by `±epsilon`; assert the custom closure Jacobian matches central finite differences within a tolerance derived from float32 precision.

- [x] **Step 3: Implement `IKObjectiveLoopClosure`**

Compute each closure's two world-space anchor positions from the loop joint's parent/child body transforms and local joint frames. Emit their XYZ difference; use the difference of the two point Jacobians so only tree coordinates influencing the endpoints contribute. Ignore loop-joint pseudo-coordinates that do not move either body in FK.

- [x] **Step 4: Integrate a constrained physical-model projection after upstream retargeting**

Keep existing source position/rotation objectives and joint-limit objective on the registered virtual model. After the existing final clamp, project the frame into the separate physical model with SLSQP equality constraints and Newton FK residuals; write only name-matched scalar channels back into the original virtual coordinate layout. Collect pre/post-projection metrics. Retain the final clamper only as a guard.

- [x] **Step 5: Run focused objective and existing pipeline tests**

Run: `WARP_CACHE_PATH=/tmp/soma-retargeter-warp-test-cache .venv/bin/python -m pytest tests/test_parallel_mjcf_import.py tests/test_robot_feasibility_objectives.py tests/test_lafan1_chocolate_integration.py -q`
Expected: all pass; residuals/Jacobians agree and invalid candidates are detected before they can be labeled feasible.

- [x] **Step 6: Commit**

Commit as `feat: constrain retarget IK to robot closure feasibility`.

### Task 3: Optimize temporal continuity over the complete sequence

**Files:**
- Create: `soma_retargeter/pipelines/trajectory_ik.py`
- Modify: `soma_retargeter/pipelines/ik_objectives.py`
- Modify: `soma_retargeter/pipelines/soma_retargeting_pipeline.py`
- Test: `tests/test_trajectory_ik.py`

**Interfaces:**
- Consumes: all frame targets, the framewise feasible seeds from Task 2, per-frame sample times, and current Newton IK objectives.
- Produces: `TrajectoryIKOptimizer.solve(position_targets, rotation_targets, initial_joint_q, sample_times) -> TrajectorySolveResult`, with full-length joint coordinates and per-frame objective/constraint metrics.

- [ ] **Step 1: Write scalar and quaternion trajectory objective tests**

Use a small synthetic target sequence whose unconstrained per-frame solutions jump. Assert the joint velocity/acceleration terms reduce jumps while every sample remains represented. Include a ball-joint quaternion sequence with alternating equivalent signs and verify the angular smoothness cost is sign-invariant.

- [ ] **Step 2: Write nonuniform-time tests**

Use unequal adjacent sample intervals and assert velocity and acceleration residuals use those intervals rather than assuming a constant rate.

- [ ] **Step 3: Implement the full-sequence temporal objective**

Define first-difference velocity and second-difference acceleration residuals over adjacent states. Use scalar differences for bounded hinge/prismatic coordinates and quaternion log-map differences for ball/free rotational coordinates. Keep sample timestamps unchanged.

- [ ] **Step 4: Implement iterative trajectory refinement using Newton's per-frame solver**

Initialize with Task 2 feasible frame solves. Perform deterministic forward/backward block-coordinate sweeps: solve all frame IK problems conditioned on the current neighboring-state temporal targets, update the complete sequence, and stop on configured convergence or iteration cap. Every sweep evaluates source tracking, closure, range, and temporal terms over the same full sequence; no frame is removed.

- [ ] **Step 5: Preserve best feasible complete-sequence iterate**

Store the lowest-cost iterate satisfying accepted-state constraints. If a frame or clip has no fully feasible iterate, return the best full-length sequence and mark affected frames for reporting; never substitute a shorter sequence.

- [ ] **Step 6: Verify the trajectory tests and regression suite**

Run: `WARP_CACHE_PATH=/tmp/soma-retargeter-warp-test-cache .venv/bin/python -m pytest tests/test_trajectory_ik.py tests/test_robot_feasibility_objectives.py -q`
Expected: temporal metrics improve on the jump fixture, quaternion sign changes do not create artificial spikes, and output length/timestamps match input exactly.

- [ ] **Step 7: Commit**

Commit as `feat: add full-sequence temporal retarget optimization`.

### Task 4: Report residual intervals and validate physical replay

**Files:**
- Create: `soma_retargeter/pipelines/feasibility_report.py`
- Modify: `soma_retargeter/pipelines/soma_retargeting_pipeline.py`
- Modify: `app/csv_to_npz.py` (write the feasibility JSON beside the NPZ export)
- Test: `tests/test_feasibility_report.py`

**Interfaces:**
- Consumes: full-length retargeted states, original sample times, and Task 2/3 per-frame metrics.
- Produces: JSON sidecar report with per-frame metric arrays and contiguous interval records containing start/end frame, time range, and failure reasons.

- [ ] **Step 1: Write report tests**

Assert adjacent failing frames combine into one interval, separated failures remain separate, all samples remain in the motion output, and times are computed from the input timestamps.

- [ ] **Step 2: Implement report aggregation**

Classify non-finite output, joint/actuator violations, excessive loop residual, foot/contact violation, and temporal spikes independently. Preserve all metric values and use explicit configured tolerances.

- [ ] **Step 3: Attach the report to export without changing motion shape**

Write a sidecar next to the exported motion. Keep the existing CSV/NPZ schema, frame count, order, and timestamps unchanged.

- [ ] **Step 4: Add a short Newton physical replay check**

Replay a bounded short clip with the verified Newton 1.3 model and configured simulation solver; record equality residuals and solver/finite-state failures. This is validation evidence, not a frame-removal or repair mechanism.

- [ ] **Step 5: Run CPU tests and a bounded GPU smoke test when available**

Run: `WARP_CACHE_PATH=/tmp/soma-retargeter-warp-test-cache .venv/bin/python -m pytest -q`
Expected: full CPU suite passes. If a GPU is available and idle, replay one short control clip and one known-failure clip; otherwise record that GPU replay remains unverified.

- [ ] **Step 6: Commit**

Commit as `feat: report robot-feasibility intervals`.
