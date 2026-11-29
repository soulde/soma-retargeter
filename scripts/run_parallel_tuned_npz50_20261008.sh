#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/jvwei/soma-retargeter
RUN_DIR=/home/jvwei/datasets/soma_uniform/retargeted/walk_parallel_tuned_20261008
SMOKE_DIR=${RUN_DIR}_smoke
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export PYTHONPATH="$PROJECT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ -e "$RUN_DIR" || -e "$SMOKE_DIR" ]]; then
    echo "Refusing to overwrite existing run or smoke output" >&2
    exit 2
fi
mkdir -p "$SMOKE_DIR"
echo "[Workflow] CPU, scale=0.55, thigh/shin weight=12, ankle local-X=0.04m"
echo "[Workflow] output=$RUN_DIR; input=walk; CSV=120Hz; AMP NPZ=50Hz"

python - "$SMOKE_DIR" <<'PY'
import sys
from pathlib import Path
import newton
import numpy as np
import warp as wp
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.io.csv import save_csv, get_csv_config_for_target
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.robot_registry import register_robots_path
from soma_retargeter.utils.space_conversion_utils import get_view_transform_for_source
from soma_retargeter.utils.newton_utils import get_filtered_joint_names
from soma_retargeter.assets.closed_chain_newton import convert_closed_chain_csv_to_npz

wp.set_device('cpu')
register_robots_path('/home/jvwei/soma-parallel')
root = Path(sys.argv[1])
skeleton, source = load_bvh('/home/jvwei/datasets/soma_uniform/walk/walk_forward_normal_004__A417.bvh')
clip = AnimationBuffer(skeleton, 48, source.sample_rate, source.local_transforms[900:948].copy())
pipeline = SomaRetargetingPipeline(skeleton, 'soma', 'parallel_closed_chain_16dof')
pipeline.add_input_motions([clip], [get_view_transform_for_source('soma', 'Mujoco')], True)
output = pipeline.execute()[0]
csv_path = root / 'smoke_120hz.csv'
save_csv(csv_path, get_filtered_joint_names(pipeline.robot_builder, [newton.JointType.REVOLUTE]), output,
         csv_config=get_csv_config_for_target('parallel_closed_chain_16dof'))
convert_closed_chain_csv_to_npz(csv_path, root / 'smoke_50hz.npz', 'parallel_closed_chain_16dof',
                              input_fps=120, output_fps=50, max_constraint_iterations=100,
                              constraint_tolerance_m=1e-4)
with np.load(root / 'smoke_50hz.npz') as data:
    assert data['closed_chain_converged'].all(), 'Smoke closure failed'
    assert data['rsi_joint_pos'].shape[1] == 32
    assert np.isfinite(data['body_pos_w']).all()
    print('[Smoke PASS] frames=', len(data['joint_pos']), 'max_closure_m=', float(data['closed_chain_position_residual_m'].max()))
PY

bash scripts/retarget_projected_closed_chain_walk.sh "$RUN_DIR"
# Record uncommitted solver/config changes as provenance without committing them.
git diff --binary > "$RUN_DIR/retargeter_worktree.patch"
git -C /home/jvwei/soma-parallel diff --binary > "$RUN_DIR/parallel_worktree.patch"
cp soma_retargeter/pipelines/closed_chain_ik.py "$RUN_DIR/closed_chain_ik_snapshot.py"
bash scripts/downsample_closed_chain_walk_npz50.sh "$RUN_DIR"

python - "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
csv_paths = sorted((root / 'csv').rglob('*.csv'))
npz_paths = sorted((root / 'amp_npz50').rglob('*.npz'))
assert len(csv_paths) == len(npz_paths) == 18
assert {p.relative_to(root / 'csv').with_suffix('.npz') for p in csv_paths} == {p.relative_to(root / 'amp_npz50') for p in npz_paths}
report = []
for path in npz_paths:
    with np.load(path, allow_pickle=False) as data:
        n = len(data['joint_pos'])
        assert float(data['fps']) == 50
        assert str(data['quaternion_order']) == 'wxyz'
        assert data['joint_pos'].shape == (n, 12)
        assert data['rsi_joint_pos'].shape == (n, 32)
        assert data['rsi_joint_vel'].shape == (n, 28)
        assert data['body_pos_w'].shape == (n, 21, 3)
        assert data['body_quat_w'].shape == (n, 21, 4)
        for key in data.files:
            if np.issubdtype(data[key].dtype, np.number):
                assert np.isfinite(data[key]).all(), (path.name, key)
        assert np.allclose(np.linalg.norm(data['body_quat_w'], axis=-1), 1, atol=2e-5)
        assert data['closed_chain_converged'].all(), (path.name, 'closure not converged')
        assert data['closed_chain_transition_valid'].all()
        residual = float(data['closed_chain_position_residual_m'].max())
        assert residual <= 1e-4
        report.append({'file': str(path.relative_to(root)), 'frames': n, 'max_closure_m': residual})
        print('[NPZ VERIFIED]', path.name, n, 'frames; max_closure_m=', residual)
summary = {'status': 'complete', 'csv_motion_count': 18, 'npz_motion_count': 18,
           'csv_frame_count': json.loads((root / 'summary.json').read_text())['frame_count'],
           'npz_frame_count': sum(item['frames'] for item in report),
           'fps': 50, 'max_closure_m': max(item['max_closure_m'] for item in report),
           'all_frames_converged': True, 'motions': report}
(root / 'npz_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('[Workflow COMPLETE]', json.dumps(summary))
PY
