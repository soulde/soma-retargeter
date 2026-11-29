#!/usr/bin/env bash
set -uo pipefail

PROJECT_DIR="/home/jvwei/soma-retargeter"
RUN_DIR="${1:-/home/jvwei/datasets/soma_uniform/retargeted/walk_parallel_closed_chain_gpu_20261007}"
CSV_DIR="$RUN_DIR/csv"
NPZ_DIR="$RUN_DIR/amp_npz50"

cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ -e "$NPZ_DIR" ]]; then
    echo "Refusing to overwrite existing outputs in $NPZ_DIR" >&2
    exit 2
fi
mkdir -p "$NPZ_DIR"
mapfile -d '' csv_files < <(find "$CSV_DIR" -type f -name '*.csv' -print0 | sort -z)
if [[ ${#csv_files[@]} -ne 18 ]]; then
    echo "Expected 18 retargeted CSV files, found ${#csv_files[@]}" >&2
    exit 2
fi

success=0
failed=0
for csv_path in "${csv_files[@]}"; do
    relative_path="${csv_path#"$CSV_DIR"/}"
    npz_path="$NPZ_DIR/${relative_path%.csv}.npz"
    mkdir -p "$(dirname "$npz_path")"
    echo "[Batch closed-chain downsampling] $relative_path"
    if python app/csv_to_npz.py "$csv_path" "$npz_path" \
        --robot parallel_closed_chain_16dof \
        --input-fps 120 --output-fps 50 \
        --closure-iterations 100 --closure-tolerance-m 0.0001; then
        success=$((success + 1))
    else
        echo "[FAILED] $relative_path" >&2
        failed=$((failed + 1))
    fi
done

python - "$NPZ_DIR" <<'PY'
import pathlib
import sys
import numpy as np

root = pathlib.Path(sys.argv[1])
for path in sorted(root.rglob("*.npz")):
    with np.load(path) as data:
        valid = data["closed_chain_converged"]
        residual = data["closed_chain_position_residual_m"]
        print(
            f"[NPZ summary] {path.relative_to(root)} frames={len(valid)} "
            f"converged={int(valid.sum())}/{len(valid)} "
            f"max_residual_m={float(residual.max()):.6g}"
        )
PY

echo "[Batch closed-chain downsampling] success=$success failed=$failed"
[[ $failed -eq 0 ]]
