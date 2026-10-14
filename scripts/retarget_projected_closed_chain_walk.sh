#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/jvwei/soma-retargeter"
INPUT_DIR="/home/jvwei/datasets/soma_uniform/walk"
RUN_DIR="${1:?Usage: retarget_projected_closed_chain_walk.sh /absolute/new/output/directory}"

cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [[ "$RUN_DIR" != /* || -e "$RUN_DIR" ]]; then
    echo "Output directory must be absolute and must not already exist: $RUN_DIR" >&2
    exit 2
fi
mkdir -p "$RUN_DIR"

python - "$INPUT_DIR" "$RUN_DIR" <<'PY'
import json
import pathlib
import subprocess
import sys

source, run = map(pathlib.Path, sys.argv[1:])
files = sorted(source.rglob("*.bvh"))
if len(files) != 18:
    raise RuntimeError(f"Expected 18 input BVHs, found {len(files)}")
config = {
    "import_folder": str(source), "export_folder": str(run / "csv"),
    "batch_size": 1, "retargeter": "Newton", "retarget_source": "soma",
    "retarget_target": "parallel_closed_chain_16dof",
    "retarget_source_facing_direction": "Mujoco",
    "extra_robot_paths": ["/home/jvwei/soma-parallel"],
}
asset_root = pathlib.Path("/home/jvwei/soma-parallel/soma_parallel/configs")
target = asset_root / "parallel/soma_to_parallel_closed_chain_16dof_retargeter_config.json"
target_config = json.loads(target.read_text())
if not target_config.get("closed_chain_ik"):
    raise RuntimeError("The closed-chain projected IK configuration is not enabled")
snapshots = {
    "run_config.json": config,
    "retarget_config_snapshot.json": target_config,
    "scaler_config_snapshot.json": json.loads((asset_root / target_config["human_robot_scaler_config"]).read_text()),
    "provenance.json": {
        "device": "cpu", "inputs": [str(p.relative_to(source)) for p in files],
        "git": {
            repo: {
                "branch": subprocess.check_output(["git", "-C", repo, "branch", "--show-current"], text=True).strip(),
                "commit": subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
            } for repo in ["/home/jvwei/soma-retargeter", "/home/jvwei/soma-parallel"]
        },
    },
}
for name, value in snapshots.items():
    (run / name).write_text(json.dumps(value, indent=2) + "\n")
print(f"[Projected IK batch] input={source} motions={len(files)} device=cpu batch_size=1")
print(f"[Projected IK batch] output={run / 'csv'}")
PY

python app/bvh_to_csv_converter.py --config "$RUN_DIR/run_config.json" --viewer null --device cpu

python - "$RUN_DIR" <<'PY'
import json
import pathlib
import sys
import numpy as np

run = pathlib.Path(sys.argv[1])
files = sorted((run / "csv").rglob("*.csv"))
expected = json.loads((run / "provenance.json").read_text())["inputs"]
if {str(p.relative_to(run / "csv")) for p in files} != {str(pathlib.Path(p).with_suffix(".csv")) for p in expected}:
    raise RuntimeError("Exported CSV files do not match the input motion set")
frames = 0
for path in files:
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != 19 or not np.isfinite(rows).all():
        raise RuntimeError(f"Invalid active-joint CSV: {path}")
    frames += len(rows)
    print(f"[CSV OK] {path.name}: {len(rows)} frames, 12 motor joints")
summary = {"status": "complete", "motion_count": len(files), "frame_count": frames}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"[Projected IK batch] COMPLETE motions={len(files)} source_frames={frames}")
PY
