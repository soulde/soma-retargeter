from pathlib import Path
import json, numpy as np, warp as wp, mujoco
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, coo_matrix, vstack
from soma_retargeter.assets.lafan1 import load_lafan1_bvh
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
import argparse, hashlib

parser = argparse.ArgumentParser(
    description="Experimental Chocolate full-trajectory arm refit; preserves root and legs."
)
parser.add_argument("--bvh", type=Path, required=True)
parser.add_argument("--baseline-q", type=Path, required=True)
parser.add_argument("--initial-q", type=Path)
parser.add_argument(
    "--retargeter-config", type=Path, default=Path(__file__).parent / "retargeter.json"
)
parser.add_argument(
    "--scaler-config", type=Path, default=Path(__file__).parent / "scaler.json"
)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument(
    "--model-sha256",
    default="37bb2c3bba073a00dd9c3e0c02630f7be82c780bc7e5ea6ab615d757b70c92b7",
)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--temporal", type=float, default=4.0)
parser.add_argument("--max-nfev", type=int, default=320)
args = parser.parse_args()
if hashlib.sha256(args.model.read_bytes()).hexdigest() != args.model_sha256:
    raise ValueError("Model does not match the calibrated model SHA256")
if args.temporal <= 0 or args.max_nfev <= 0:
    raise ValueError("Temporal weight and evaluation budget must be positive")
args.output_dir.mkdir(parents=True, exist_ok=False)
wp.set_device("cpu")
root = args.output_dir
results = {}
for stem, start in [(args.bvh.stem, 0)]:
    s, a = load_lafan1_bvh(str(args.bvh))
    cfg = json.loads(args.retargeter_config.read_text())
    cfg["human_robot_scaler_config"] = str(args.scaler_config.resolve())
    p = SomaRetargetingPipeline(s, "lafan1", "chocolate", cfg)
    count = a.num_frames
    original = np.load(args.baseline_q).copy()
    initial = np.load(args.initial_q or args.baseline_q)
    if (
        original.shape != (count, 30)
        or initial.shape != original.shape
        or not np.isfinite(original).all()
        or not np.isfinite(initial).all()
    ):
        raise ValueError(
            "Expected finite full-motion Newton joint_q arrays with shape (BVH frames, 30)"
        )
    clip = AnimationBuffer(
        s, count, 30, a.local_transforms[start : start + count].copy()
    )
    targets = p.human_robot_scaler.compute_effectors_from_buffer(clip, True)
    ei = p.human_robot_scaler.effector_names()
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = model and mujoco.MjData(model)
    labels = [str(l).rsplit("/", 1)[-1] for l in p.ik_model.joint_label]
    starts = p.ik_model.joint_q_start.numpy()
    dims = p.ik_model.joint_dof_dim.numpy()
    mapq = [
        (starts[j], model.joint(labels[j]).qposadr[0])
        for j, (lin, ang) in enumerate(dims)
        if lin + ang == 1
    ]
    mq = np.zeros((count, model.nq))
    mq[:, :3] = original[:, :3]
    mq[:, 3:7] = original[:, [6, 3, 4, 5]]
    for nq, iq in mapq:
        mq[:, iq] = original[:, nq]
    for temporal in [args.temporal]:
        q = original.copy()
        errs = []
        solver = []
        for side in ["Left", "Right"]:
            names = [
                side.lower() + k + "_joint"
                for k in [
                    "_shoulder_pitch",
                    "_shoulder_roll",
                    "_shoulder_yaw",
                    "_elbow",
                ]
            ]
            jids = [model.joint(n).id for n in names]
            inds = model.jnt_qposadr[jids]
            ninds = [starts[labels.index(n)] for n in names]
            bounds = model.jnt_range[jids]
            el, wr = [
                model.body(side.lower() + x).id for x in ["_elbow_link", "_wrist_link"]
            ]
            te, tw = [targets[:, ei.index(side + x), :3] for x in ["ForeArm", "Hand"]]
            data.qpos[:] = model.qpos0
            mujoco.mj_forward(model, data)
            sh0, el0, wr0 = [
                data.xpos[model.body(side.lower() + k).id].copy()
                for k in ["_shoulder_pitch_link", "_elbow_link", "_wrist_link"]
            ]
            straight = float(
                np.arctan2(
                    np.linalg.norm(np.cross(el0 - sh0, wr0 - el0)),
                    np.dot(el0 - sh0, wr0 - el0),
                )
            )
            bounds[3, 1] = min(bounds[3, 1], straight)
            tu = te - targets[:, ei.index(side + "Arm"), :3]
            tv = tw - te
            normal = np.cross(tu, tv)
            normal_norm = np.linalg.norm(normal, axis=1)
            confidence = normal_norm / (
                np.linalg.norm(tu, axis=1) * np.linalg.norm(tv, axis=1)
            )
            normal /= np.maximum(normal_norm[:, None], 1e-10)
            plane_weights = 2.0 * np.sqrt(confidence)
            desired_elbow = np.clip(
                straight - np.arctan2(normal_norm, np.sum(tu * tv, axis=1)),
                bounds[3, 0],
                bounds[3, 1],
            )
            cached_x = None
            cached_pos = None
            cached_jac = None

            def evaluate(x):
                global cached_x, cached_pos, cached_jac
                if cached_x is not None and np.array_equal(x, cached_x):
                    return
                pos = np.empty((count, 10))
                blocks = np.zeros((count, 10, 4))
                for f in range(count):
                    data.qpos[:] = mq[f]
                    data.qpos[inds] = x[f]
                    mujoco.mj_forward(model, data)
                    pos[f, :3] = data.xpos[el] - te[f]
                    pos[f, 3:6] = data.xpos[wr] - tw[f]
                    predicted_normal = -data.xaxis[jids[3]]
                    pos[f, 6:9] = plane_weights[f] * (predicted_normal - normal[f])
                    pos[f, 9] = 2.0 * (x[f, 3] - desired_elbow[f])
                    blocks[f, 9, 3] = 2.0
                    for j, jid in enumerate(jids):
                        if j < 3:
                            blocks[f, :3, j] = 8 * np.cross(
                                data.xaxis[jid], data.xpos[el] - data.xanchor[jid]
                            )
                            blocks[f, 6:9, j] = plane_weights[f] * np.cross(
                                data.xaxis[jid], predicted_normal
                            )
                        blocks[f, 3:6, j] = 6 * np.cross(
                            data.xaxis[jid], data.xpos[wr] - data.xanchor[jid]
                        )
                rows = np.broadcast_to(
                    np.arange(count * 10).reshape(count, 10, 1), (count, 10, 4)
                ).ravel()
                cols = np.broadcast_to(
                    np.arange(count * 4).reshape(count, 1, 4), (count, 10, 4)
                ).ravel()
                cached_x = x.copy()
                cached_pos = pos
                cached_jac = coo_matrix(
                    (blocks.ravel(), (rows, cols)), shape=(count * 10, count * 4)
                ).tocsr()

            def positions(x):
                evaluate(x)
                return cached_pos[:, :6].copy()

            def residual(flat):
                x = flat.reshape(count, 4)
                evaluate(x)
                pos = cached_pos.copy()
                pos[:, :3] *= 8
                pos[:, 3:6] *= 6
                return np.r_[
                    pos.ravel(),
                    temporal * np.diff(x, axis=0).ravel(),
                    temporal * 2 * np.diff(x, n=2, axis=0).ravel(),
                ]

            d1 = lil_matrix(((count - 1) * 4, count * 4))
            d2 = lil_matrix(((count - 2) * 4, count * 4))
            for f in range(count - 1):
                for j in range(4):
                    d1[f * 4 + j, f * 4 + j] = -temporal
                    d1[f * 4 + j, (f + 1) * 4 + j] = temporal
            for f in range(count - 2):
                for j in range(4):
                    d2[f * 4 + j, f * 4 + j] = temporal * 2
                    d2[f * 4 + j, (f + 1) * 4 + j] = -temporal * 4
                    d2[f * 4 + j, (f + 2) * 4 + j] = temporal * 2
            d1 = d1.tocsr()
            d2 = d2.tocsr()

            def jacobian(flat):
                evaluate(flat.reshape(count, 4))
                return vstack([cached_jac, d1, d2], format="csr")

            x0 = np.clip(initial[:, ninds], bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6)
            sol = least_squares(
                residual,
                x0.ravel(),
                bounds=(np.tile(bounds[:, 0], count), np.tile(bounds[:, 1], count)),
                jac=jacobian,
                max_nfev=args.max_nfev,
                ftol=1e-5,
                xtol=1e-5,
                gtol=1e-5,
            )
            x = sol.x.reshape(count, 4)
            q[:, ninds] = x
            pos = positions(x)
            errs.append(
                np.c_[
                    np.linalg.norm(pos[:, :3], axis=1) * 100,
                    np.linalg.norm(pos[:, 3:], axis=1) * 100,
                ]
            )
            plane_delta = cached_pos[:, 6:9] / np.maximum(plane_weights[:, None], 1e-10)
            plane_cos = 1.0 - 0.5 * np.sum(plane_delta**2, axis=1)
            solver.append(
                {
                    "status": int(sol.status),
                    "nfev": sol.nfev,
                    "optimality": float(sol.optimality),
                    "plane_reversals": int(
                        ((confidence > 0.25) & (plane_cos < 0)).sum()
                    ),
                    "straight_elbow_rad": straight,
                }
            )
        np.testing.assert_array_equal(q[:, :22], original[:, :22])
        assert np.isfinite(q).all()
        errors = np.array(errs)
        step = np.degrees(abs(np.diff(q[:, 7:], axis=0))).max(axis=1)
        key = f"{stem}_{start}_temporal{temporal}"
        np.save(root / (key + "_q.npy"), q)
        result = {
            "elbow_mean_cm": float(errors[:, :, 0].mean()),
            "elbow_max_cm": float(errors[:, :, 0].max()),
            "wrist_mean_cm": float(errors[:, :, 1].mean()),
            "step_max_deg": float(step.max()),
            "steps_over_60": int((step > 60).sum()),
            "elbow_at_13389_cm": errors[:, 4017 - start, 0].tolist()
            if stem == "dance2_subject1"
            else None,
            "solver": solver,
        }
        results[key] = result
        (root / "metrics.json").write_text(json.dumps(results, indent=2))
        print(key, json.dumps(result), flush=True)
