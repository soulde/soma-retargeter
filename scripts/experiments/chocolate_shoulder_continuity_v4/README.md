# Chocolate shoulder continuity v4 (experimental)

This archives the verified full-trajectory arm objective as a standalone CPU script.
It does not change default pipeline behavior. See `validation_record.md` and the
JSON audits for four full-motion checks, 50 Hz exports, retained errors and coverage.
Raw motion, robot meshes, checkpoints, and q/NPZ outputs remain outside Git.

The CLI adapts input/output paths around the original verified objective and
analytic Jacobian. It was syntax checked, not separately rerun. Input arrays
are Newton joint_q (xyz, xyzw, 23 scalar joints), not MuJoCo qpos or NPZ joint_pos.
`--baseline-q` supplies the fixed root/leg trajectory; `--initial-q` optionally
supplies an existing arm seed. The default frozen scaler is shared by all four
validated motions. Other robot models are not supported by this experiment.

Activate the retargeting environment and expose the Chocolate target package first.
Example (use a new output directory):

```bash
source /home/jvwei/soma-retargeter/.venv/bin/activate
export PYTHONPATH=/home/jvwei/soma-retargeter:/home/jvwei/chocolate_training/source/chocolate_asset:/home/jvwei/soma-chocolate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/experiments/chocolate_shoulder_continuity_v4/refit.py \
  --bvh /home/jvwei/datasets/lafan1/dance2_subject1.bvh \
  --baseline-q /home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_224000_pitch005_current_model_full/dance2_subject1/dance2_subject1_0_6771__pitch005_q.npy \
  --initial-q /home/jvwei/datasets/lafan1_retargeted/chocolate_tuning/20261009_232532_bend_plane_trajectory_full/dance2_subject1/dance2_subject1_0_temporal2.0_q.npy \
  --model /home/jvwei/chocolate_training/source/chocolate_asset/description/mjcf/Chocolate.xml \
  --output-dir /path/to/new/output
```

Run sustained refits through Pueue with an explicit executable Bash wrapper,
matching `jobs.json`/the machine's resource rules. The script refuses an existing
output directory, validates the calibrated MJCF hash, and preserves root/leg q.
It writes 30 Hz q and optimizer metrics; validated CSV/50 Hz NPZ exports remain
at paths in `final_export_validation.json`.
