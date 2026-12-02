# Chocolate AMASS cartwheel continuity, 2026-10-10

Source: /home/jvwei/datasets/KIT/200/RadSchlagen02_stageii.npz.
Full 3 seconds, 361 frames at120Hz, exported151 frames at50Hz.
Experiment directory: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_231818_cartwheel

Native IK switched left shoulder pitch at2.50s from -89.954deg to -2.034deg; shoulder yaw also switched. Largest native arm step87.920deg. Root/targets had no corresponding discontinuity. Selected continuous arm fit initializes all arm frames from the first robot frame, uses D1=16 / D2=128 at120Hz, elbow/wrist position coefficients8/6, plane coefficient2 and geometric straight-elbow cap75.535deg. Root, waist and legs confirmed bit-identical to native output.

Independent FK audit: maximum arm step120Hz approximately3.17deg; 50Hz7.5915deg. Mean elbow error50Hz4.2567cm, wrist5.3257cm; max wrist17.9612cm; mean shoulder7.0553cm. Errors relative to scaled targets. Both rates finite, zero joint limit violations, zero detectable bend-plane reversals and zero upper-arm backwards. Plane checks only apply when both bend sines>.25; motion expression needs user visual acceptance.

Temporal8/4 and reduced-plane variants trade more per-frame motion for lower error. Chest split anchor (.162m pelvis + .1555m chest) improves shoulder residual but worsens waist/leg continuity and peak wrist residual, so rejected. Final-frame seed found a worse solution with a reversed bend plane; independent audit rejected it (Pueue398 failed as intended). Active default configuration unchanged this round. This continuous pass remains an isolated experiment, not default pipeline integration.

Selected50Hz data: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_231818_cartwheel/seed_start/amp_npz50/RadSchlagen02_stageii.npz
Native retarget GUI: /home/jvwei/datasets/amass_retargeted/chocolate_tuning/20261010_231818_cartwheel/seed_start/retarget_gui.py
Pueue392–398 scripts/logs and all original/comparison outputs retained in the experiment directory.
