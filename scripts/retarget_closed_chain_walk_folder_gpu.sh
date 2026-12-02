#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/jvwei/soma-retargeter"
INPUT_DIR="/home/jvwei/datasets/soma_uniform/walk"
RUN_DIR="/home/jvwei/datasets/soma_uniform/retargeted/walk_parallel_closed_chain_gpu_20261007"
CONFIG_PATH="$RUN_DIR/run_config.json"

cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

if [[ -e "$CONFIG_PATH" || -e "$RUN_DIR/csv" ]]; then
    echo "Refusing to overwrite existing run artifacts in $RUN_DIR" >&2
    exit 2
fi

mkdir -p "$RUN_DIR"
python -c 'import json,sys; json.dump({"import_folder":sys.argv[1],"export_folder":sys.argv[2],"batch_size":1,"retargeter":"Newton","retarget_source":"soma","retarget_target":"parallel_closed_chain_16dof","retarget_source_facing_direction":"Mujoco","extra_robot_paths":["/home/jvwei/soma-parallel"]},open(sys.argv[3],"w"),indent=2)' \
    "$INPUT_DIR" "$RUN_DIR/csv" "$CONFIG_PATH"

python app/bvh_to_csv_converter.py --config "$CONFIG_PATH" --viewer null --device cuda:0
