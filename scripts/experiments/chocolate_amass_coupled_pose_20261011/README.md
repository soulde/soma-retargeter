# Chocolate AMASS whole trajectory coupled pose experiment

Research scripts, not integrated into the production pipeline. Existing three-segment torso geometry v2 is unchanged. Fits root translation/rotation and 23 hinges together at approximately 30 Hz, using a grid that exactly spans the original clip duration. Exports full duration at 50 Hz after independent audits.

Position targets: pelvis 15, torso 4, shoulders 6, elbows 8, wrists 6, knees 8, ankles 30. Rotation chord residuals: torso, pelvis, both ankles weight 2. Elbow normal and bend constraints are retained. First and second differences regularize the trajectory. Joint bounds use MJCF and the geometric straight elbow cap. Pose priors limit drift. Local root offsets are bounded, not a new robot model or actuator.

Run scripts in an independent output directory containing `candidate_q.npy`, `reference_q.npy` (previous continuous 120 Hz trajectory), and the frozen retarget/scaler config pair. Set the source and file stem to match the case. Use `/home/jvwei/soma-retargeter/.venv`, CPU, one BLAS thread, and the Chocolate asset and plugin on PYTHONPATH. Audit both original rate and 50 Hz. Orientation audit requires `audit_manifest.json` mapping case directory to source NPZ. Do not overwrite existing outputs.

Original results and full commands: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_234235_torso_geometry/path_search_20261011_001017

Rejected experiments are preserved: unrestricted candidate path switching, reduced arm smoothing, and position-only coupled body fitting (which degraded foot orientation). This version includes orientation constraints; its remaining tradeoffs must be assessed from the comparison report and native GUI.

Final candidate applies an extra smooth quartic contribution to wrist position errors, with scale 7 cm, to reduce local tracking peaks. Eight complete clips passed audits. See `comparison.json` for position, orientation and continuity tradeoffs. Formal configs and robot model were not replaced.
