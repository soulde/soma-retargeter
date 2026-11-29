#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/soma-retargeter
source /home/jvwei/soma-retargeter/.venv/bin/activate

export INPUT_ROOT=/home/jvwei/datasets/lafan1
export CSV_ROOT=/home/jvwei/datasets/lafan1_retargeted/chocolate_csv30
export NPZ_ROOT=/home/jvwei/datasets/lafan1_retargeted/chocolate_npz50
export BATCH_SIZE=1
export DEVICE=cuda:0
export RESUME=1
export SKIP_RETARGET=0
export WARP_CACHE_PATH=/tmp/soma-lafan1-warp-cache

/home/jvwei/soma-retargeter/scripts/export_lafan1_chocolate_npz50.sh
exec /home/jvwei/soma-retargeter/scripts/verify_lafan1_chocolate_npz50_pueue.sh
