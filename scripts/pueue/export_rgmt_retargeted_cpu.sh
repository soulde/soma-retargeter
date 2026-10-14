#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/jvwei/soma-retargeter
DATA_ROOT=/home/jvwei/datasets/RGMT
OUTPUT_ROOT="$DATA_ROOT/retargeted"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
BATCH_SIZE="${BATCH_SIZE:-1}"
DEVICE="${DEVICE:-cpu}"
LIMIT_CLIPS="${LIMIT_CLIPS:-0}"

source "$PROJECT_ROOT/.venv/bin/activate"
if [[ "$DEVICE" == "cpu" ]]; then
    export CUDA_VISIBLE_DEVICES=""
else
    unset CUDA_VISIBLE_DEVICES
fi
export OMP_NUM_THREADS="1"
export OPENBLAS_NUM_THREADS="1"
export MKL_NUM_THREADS="1"
export NUMEXPR_NUM_THREADS="1"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/rgmt-retarget-cpu-warp-cache}"
export PYTHONPATH="/home/jvwei/soma-chocolate:/home/jvwei/chocolate_training/source/chocolate_asset:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUTPUT_ROOT"

is_valid_csv() {
    "$PYTHON" - "$1" <<'PY'
import csv
import math
import sys

try:
    with open(sys.argv[1], newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        if len(header) < 8:
            raise ValueError("CSV has too few columns")
        count = 0
        for row in rows:
            if len(row) != len(header):
                raise ValueError("CSV row width mismatch")
            values = [float(value) for value in row]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("CSV contains non-finite values")
            count += 1
        if count == 0:
            raise ValueError("CSV has no motion rows")
except Exception as exc:
    print(f"Invalid CSV {sys.argv[1]}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
}

is_valid_npz() {
    "$PYTHON" - "$1" <<'PY'
import sys
import numpy as np

required = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w")
try:
    with np.load(sys.argv[1], allow_pickle=False) as data:
        if float(data["fps"]) != 50.0:
            raise ValueError("expected 50 Hz")
        arrays = [np.asarray(data[name]) for name in required]
        if any(array.shape[0] == 0 or not np.isfinite(array).all() for array in arrays):
            raise ValueError("empty or non-finite motion array")
        if len({array.shape[0] for array in arrays}) != 1:
            raise ValueError("motion array frame counts differ")
        quat = arrays[3]
        if quat.shape[-1] != 4 or not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=2e-3):
            raise ValueError("invalid wxyz body quaternion")
except Exception as exc:
    print(f"Invalid NPZ {sys.argv[1]}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
}

retarget_pair() {
    local target="$1" dataset="$2" source_type="$3" extension="$4" input_root="$5"
    local csv_root="$OUTPUT_ROOT/$target/$dataset/csv"
    local npz_root="$OUTPUT_ROOT/$target/$dataset/npz50"
    local stage_root config_path source_file relative csv_path npz_path fps
    local -a source_files pending_files

    mapfile -d '' -t source_files < <(find "$input_root" -type f -name "*$extension" -print0 | sort -z)
    if ((${#source_files[@]} == 0)); then
        echo "No $extension files found under $input_root" >&2
        return 1
    fi
    if ((LIMIT_CLIPS > 0 && LIMIT_CLIPS < ${#source_files[@]})); then
        source_files=("${source_files[@]:0:LIMIT_CLIPS}")
    fi

    mkdir -p "$csv_root" "$npz_root"
    stage_root=$(mktemp -d "${TMPDIR:-/tmp}/rgmt-stage.XXXXXX")
    config_path=$(mktemp "${TMPDIR:-/tmp}/rgmt-config.XXXXXX.json")
    trap 'rm -rf "$stage_root"; rm -f "$config_path"' RETURN
    pending_files=()

    for source_file in "${source_files[@]}"; do
        relative="${source_file#"$input_root"/}"
        csv_path="$csv_root/${relative%.*}.csv"
        npz_path="$npz_root/${relative%.*}.npz"
        if [[ -e "$npz_path" ]]; then
            is_valid_npz "$npz_path"
            continue
        fi
        if [[ -e "$csv_path" ]]; then
            is_valid_csv "$csv_path"
        else
            mkdir -p "$stage_root/$(dirname "$relative")"
            ln -s "$source_file" "$stage_root/$relative"
            pending_files+=("$source_file")
        fi
    done

    echo "[$target/$dataset] discovered=${#source_files[@]} pending_retarget=${#pending_files[@]} batch_size=$BATCH_SIZE device=$DEVICE"
    if ((${#pending_files[@]} > 0)); then
        cat >"$config_path" <<JSON
{
  "import_folder": "$stage_root",
  "export_folder": "$csv_root",
  "batch_size": $BATCH_SIZE,
  "retargeter": "Newton",
  "retarget_source": "$source_type",
  "retarget_target": "$target",
  "retarget_source_facing_direction": "Mujoco"
}
JSON
        (
            cd "$PROJECT_ROOT"
            python app/bvh_to_csv_converter.py --config "$config_path" --viewer null --device "$DEVICE"
        )
    fi

    for source_file in "${source_files[@]}"; do
        relative="${source_file#"$input_root"/}"
        csv_path="$csv_root/${relative%.*}.csv"
        npz_path="$npz_root/${relative%.*}.npz"
        if [[ -e "$npz_path" ]]; then
            is_valid_npz "$npz_path"
            continue
        fi
        if [[ ! -s "$csv_path" ]]; then
            echo "Missing retargeted CSV: $csv_path" >&2
            return 1
        fi
        is_valid_csv "$csv_path"
        if [[ "$dataset" == "KIT" ]]; then
            fps=120
        else
            fps=$(awk '$1 == "Frame" && $2 == "Time:" { if ($3 > 0) printf "%.10g", 1.0 / $3; exit }' "$source_file")
            if [[ -z "$fps" ]]; then
                echo "Could not read BVH frame rate: $source_file" >&2
                return 1
            fi
        fi
        (
            cd "$PROJECT_ROOT"
            python app/csv_to_npz.py "$csv_path" "$npz_path" --robot "$target" \
                --input-fps "$fps" --output-fps 50 --out-beyondmimic
        )
        is_valid_npz "$npz_path"
    done
    echo "[$target/$dataset] complete=${#source_files[@]} output_fps=50 quaternion=BeyondMimic-wxyz"
    rm -rf "$stage_root"
    rm -f "$config_path"
    trap - RETURN
}

for target in chocolate dr02; do
    retarget_pair "$target" lafan1 lafan1 .bvh "$DATA_ROOT/lafan1"
    retarget_pair "$target" KIT smplx .npz "$DATA_ROOT/KIT"
done

echo "RGMT batch complete: $OUTPUT_ROOT"
