#!/usr/bin/env bash
set -euo pipefail

project_root=/home/jvwei/soma-retargeter
output_root=/home/jvwei/datasets/lafan1_retargeted/chocolate_dance2_subject1_50hz_20260929_urdf_segment
input_root=/home/jvwei/datasets/lafan1_retargeted/chocolate_dance2_subject1_50hz_20260929_tpose_offset/input

cd "$project_root"
source "$project_root/.venv/bin/activate"

export INPUT_ROOT="$input_root"
export CSV_ROOT="$output_root/csv30"
export NPZ_ROOT="$output_root/npz50"
export BATCH_SIZE=1
export DEVICE=cuda:0
export RESUME=0
export SKIP_RETARGET=0

exec "$project_root/scripts/export_lafan1_chocolate_npz50.sh"
