#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/soma-retargeter
source /home/jvwei/soma-retargeter/.venv/bin/activate
exec python scripts/verify_lafan1_chocolate_npz50.py
