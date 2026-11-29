#!/usr/bin/env bash
set -euo pipefail

project_root=/home/jvwei/soma-retargeter/.worktrees/develop
source_root=/home/jvwei/datasets/soma_uniform/filtered/locomotion
output_root=/home/jvwei/datasets/soma_uniform/filtered/retargeted/locomotion_parallel_except_fast_walk_20260928
csv_root=$output_root/parallel_csv
npz_root=$output_root/parallel_npz50
batch_size=${BATCH_SIZE:-1}
device=${DEVICE:-cuda:0}
start_now=${1:-}

cd "$project_root"
source /home/jvwei/soma-retargeter/.venv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export WARP_CACHE_PATH=${WARP_CACHE_PATH:-/tmp/soma-locomotion-except-fast-walk-warp-cache}

# The interactive parallel retarget GUI currently owns substantial GPU and RAM
# capacity. Wait without loading the retargeter until both resources are free.
if [[ "$start_now" == "--start-now" ]]; then
    echo "Starting now at user request; batch size is limited to $batch_size."
else
    while true; do
        gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)
        mem_available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
        if [[ "$gpu_used" =~ ^[0-9]+$ ]] && (( gpu_used < 12000 )) && (( mem_available_kib > 8 * 1024 * 1024 )); then
            break
        fi
        echo "Waiting for resources: GPU ${gpu_used:-unknown} MiB used, RAM ${mem_available_kib:-unknown} KiB available"
        sleep 60
    done
fi

mapfile -t source_files < <(find "$source_root" -maxdepth 1 -type f -iname '*.bvh' -print | sort)
selected_files=()
for source_path in "${source_files[@]}"; do
    filename=${source_path##*/}
    lower_name=${filename,,}
    if [[ "$lower_name" != *walk* ]]; then
        continue
    fi
    if [[ "$lower_name" == *walk*fast* || "$lower_name" == *fast*walk* ]]; then
        echo "Excluding fast-walk motion: $filename"
        continue
    fi
    selected_files+=("$source_path")
done
if (( ${#selected_files[@]} == 0 )); then
    echo "No eligible BVH motions found under $source_root" >&2
    exit 1
fi

mkdir -p "$csv_root" "$npz_root"
stage_root=$(mktemp -d /tmp/soma-locomotion-except-fast-walk.XXXXXX)
config_path=$(mktemp /tmp/soma-locomotion-except-fast-walk.XXXXXX.json)
trap 'rm -rf "$stage_root"; rm -f "$config_path"' EXIT

pending=0
for source_path in "${selected_files[@]}"; do
    stem=$(basename "${source_path%.bvh}")
    if [[ ! -s "$npz_root/$stem.npz" ]]; then
        if [[ ! -s "$csv_root/$stem.csv" ]]; then
            ln -s "$source_path" "$stage_root/$stem.bvh"
            pending=$((pending + 1))
        fi
    fi
done

echo "Input: $source_root"
echo "Selected walk motions: ${#selected_files[@]} (fast walks excluded by filename)"
echo "Output: $output_root"
echo "Pending retargets: $pending; batch size: $batch_size; device: $device"

if (( pending > 0 )); then
    python - "$stage_root" "$csv_root" "$batch_size" "$config_path" <<'PY'
import json
import sys
from pathlib import Path

stage_root, csv_root, batch_size, config_path = sys.argv[1:]
config = {
    "import_folder": stage_root,
    "export_folder": csv_root,
    "batch_size": int(batch_size),
    "retargeter": "Newton",
    "retarget_source": "soma",
    "retarget_target": "parallel",
    "retarget_source_facing_direction": "Mujoco",
}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n")
PY
    python app/bvh_to_csv_converter.py --config "$config_path" --viewer null --device "$device"
fi

for source_path in "${selected_files[@]}"; do
    stem=$(basename "${source_path%.bvh}")
    npz_path=$npz_root/$stem.npz
    if [[ -s "$npz_path" ]]; then
        continue
    fi
    csv_path=$csv_root/$stem.csv
    if [[ ! -s "$csv_path" ]]; then
        echo "Missing retargeted CSV: $csv_path" >&2
        exit 1
    fi
    frame_time=$(awk '/^[[:space:]]*Frame Time:/ {print $3; exit}' "$source_path")
    input_fps=$(awk -v dt="$frame_time" 'BEGIN {if (dt <= 0) exit 1; printf "%.10g", 1.0/dt}')
    python app/csv_to_npz.py "$csv_path" "$npz_path" \
        --robot parallel --input-fps "$input_fps" --output-fps 50
done

python scripts/report_locomotion_npz_quality.py \
    "$npz_root" "$output_root/quality_report.csv" \
    --summary "$output_root/quality_summary.json"

echo "Completed ${#selected_files[@]} SOMA-to-parallel locomotion motions at 50 Hz."
