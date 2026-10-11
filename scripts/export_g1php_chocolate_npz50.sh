#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$project_root/.venv/bin/activate"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONPATH="$project_root:/home/jvwei/soma-chocolate:/home/jvwei/chocolate_training/source/chocolate_asset${PYTHONPATH:+:$PYTHONPATH}"

: "${INPUT_ROOT:=/home/jvwei/datasets/PHP_motions}"
: "${OUTPUT_ROOT:=$INPUT_ROOT/retarget/chocolate}"
: "${BATCH_SIZE:=4}"
: "${DEVICE:=cpu}"
: "${OUTPUT_FPS:=50}"
: "${RESUME:=0}"

mapfile -d '' source_files < <(
    find -L "$INPUT_ROOT" -path "$OUTPUT_ROOT" -prune -o -type f -name '*_motion.npz' -print0 | sort -z
)
if [[ ${#source_files[@]} -eq 0 ]]; then
    echo "No *_motion.npz files found under $INPUT_ROOT" >&2
    exit 1
fi

csv_root="$OUTPUT_ROOT/csv"
stage_root=$(mktemp -d /tmp/g1php-chocolate-stage.XXXXXX)
config_path=$(mktemp /tmp/g1php-chocolate-config.XXXXXX.json)
trap 'rm -rf "$stage_root"; rm -f "$config_path"' EXIT
mkdir -p "$csv_root"

pending_csv=0
pending_npz=0
for source_path in "${source_files[@]}"; do
    relative_path=${source_path#"$INPUT_ROOT"/}
    csv_path="$csv_root/${relative_path%.npz}.csv"
    npz_path="$OUTPUT_ROOT/$relative_path"

    if [[ -e "$npz_path" ]]; then
        if [[ "$RESUME" != "1" ]]; then
            echo "Output exists; refusing to overwrite: $npz_path (set RESUME=1 to validate and continue)" >&2
            exit 1
        fi
        if ! python - "$npz_path" "$OUTPUT_FPS" <<'PY'
import sys
import numpy as np

path, output_fps = sys.argv[1], float(sys.argv[2])
required = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
try:
    with np.load(path, allow_pickle=False) as data:
        valid = float(data["fps"]) == output_fps
        valid &= all(name in data and data[name].size and np.isfinite(data[name]).all() for name in required)
        valid &= data["body_quat_w"].shape[-1] == 4
except Exception:
    valid = False
raise SystemExit(0 if valid else 1)
PY
        then
            echo "Existing NPZ is incomplete or invalid; refusing to overwrite: $npz_path" >&2
            exit 1
        fi
        continue
    fi

    ((pending_npz += 1))
    if [[ -e "$csv_path" ]]; then
        if [[ "$RESUME" != "1" || ! -s "$csv_path" ]]; then
            echo "CSV output exists; refusing to overwrite: $csv_path" >&2
            exit 1
        fi
    else
        relative_dir=$(dirname "$relative_path")
        mkdir -p "$stage_root/$relative_dir" "$(dirname "$csv_path")"
        ln -s "$source_path" "$stage_root/$relative_path"
        ((pending_csv += 1))
    fi
done

echo "Found ${#source_files[@]} source motions; $pending_csv need retargeting, $pending_npz need 50 Hz NPZ export."

if (( pending_csv > 0 )); then
    python - "$stage_root" "$csv_root" "$BATCH_SIZE" "$config_path" "/home/jvwei/soma-retargeter/assets/robotics" <<'PY'
import json
import sys
import os
from pathlib import Path

source_root, output_root, batch_size, config_path, robot_path = sys.argv[1:]
config = {
    "import_folder": source_root,
    "export_folder": output_root,
    "batch_size": int(batch_size),
    "retargeter": "Newton",
    "retarget_source": "g1php",
    "retarget_target": "chocolate",
    "retarget_source_facing_direction": "Mujoco",
    "extra_robot_paths": [robot_path],
}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
    cd "$project_root"
    python app/bvh_to_csv_converter.py --config "$config_path" --viewer null --device "$DEVICE"
fi

cd "$project_root"
python - "$INPUT_ROOT" "$OUTPUT_ROOT" "$csv_root" "$OUTPUT_FPS" <<'PY'
import os
import sys
from pathlib import Path

import newton  # noqa: F401 - target package uses Newton during FK.
import numpy as np
import warp as wp

from app.csv_to_npz import convert_csv_to_npz

input_root, output_root, csv_root = map(Path, sys.argv[1:4])
output_fps = float(sys.argv[4])
wp.set_device(os.environ.get("DEVICE", "cpu"))
csv_files = sorted(csv_root.rglob("*.csv"))
if not csv_files:
    raise SystemExit(f"No retarget CSV files found under {csv_root}")

written = 0
for csv_path in csv_files:
    relative_csv = csv_path.relative_to(csv_root)
    relative_npz = relative_csv.with_suffix(".npz")
    source_path = input_root / relative_npz
    output_path = output_root / relative_npz
    if not source_path.is_file():
        raise FileNotFoundError(f"No source motion matches {csv_path}: expected {source_path}")
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as existing:
            valid = float(existing["fps"]) == output_fps
            valid &= all(
                key in existing and existing[key].size and np.isfinite(existing[key]).all()
                for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
            )
        if valid:
            continue
        raise FileExistsError(f"Refusing to overwrite incomplete NPZ: {output_path}")

    with np.load(source_path, allow_pickle=False) as source_data:
        input_fps = float(np.asarray(source_data["fps"]).reshape(-1)[0])
    temporary_path = output_path.with_name(output_path.stem + ".tmp.npz")
    if temporary_path.exists():
        raise FileExistsError(f"Refusing to overwrite temporary NPZ: {temporary_path}")
    convert_csv_to_npz(
        csv_path, temporary_path, "chocolate", input_fps, output_fps,
        out_beyondmimic=True,
    )
    with np.load(temporary_path, allow_pickle=False) as result:
        required = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
        if float(result["fps"]) != output_fps or not all(
            key in result and result[key].size and np.isfinite(result[key]).all() for key in required
        ):
            temporary_path.unlink(missing_ok=True)
            raise ValueError(f"Generated NPZ failed validation: {temporary_path}")
        if result["body_quat_w"].shape[-1] != 4:
            temporary_path.unlink(missing_ok=True)
            raise ValueError(f"body_quat_w must be WXYZ quaternions: {temporary_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.replace(output_path)
    written += 1
    print(f"[{written}] {output_path.relative_to(output_root)}")

source_files = [path for path in input_root.rglob("*_motion.npz") if output_root not in path.parents]
expected = len(source_files)
outputs = len(list(output_root.rglob("*_motion.npz")))
if outputs != expected:
    raise SystemExit(f"Output count mismatch: expected {expected}, found {outputs}")
print(f"Validated {outputs} Chocolate NPZ files at {output_fps:g} Hz under {output_root}")
PY
