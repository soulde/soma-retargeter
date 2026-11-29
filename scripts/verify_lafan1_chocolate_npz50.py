#!/usr/bin/env python3
"""Verify every LAFAN1 BVH has a 30 Hz CSV and a 50 Hz Chocolate NPZ."""

import json
import os
from pathlib import Path

import numpy as np


SOURCE = Path(os.environ.get("LAFAN1_SOURCE", "/home/jvwei/datasets/lafan1"))
OUTPUT = Path(os.environ.get("LAFAN1_OUTPUT", "/home/jvwei/datasets/lafan1_retargeted"))
CSV = OUTPUT / "chocolate_csv30"
NPZ = OUTPUT / "chocolate_npz50"


def bvh_timing(path):
    frames = frame_time = None
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("Frames:"):
                frames = int(line.split(":", 1)[1].strip())
            elif line.startswith("Frame Time:"):
                frame_time = float(line.split(":", 1)[1].strip())
                break
    if frames is None or frame_time is None or frame_time <= 0:
        raise ValueError(f"Invalid BVH timing: {path}")
    return frames, frame_time


def main():
    sources = sorted(SOURCE.glob("*.bvh"))
    stems = {path.stem for path in sources}
    if not sources:
        raise ValueError(f"No BVH files in {SOURCE}")
    for folder, suffix in ((CSV, ".csv"), (NPZ, ".npz")):
        actual = {path.stem for path in folder.glob(f"*{suffix}")}
        if actual != stems:
            raise ValueError(f"{folder}: missing={sorted(stems-actual)}, extra={sorted(actual-stems)}")

    entries = []
    for source in sources:
        source_frames, frame_time = bvh_timing(source)
        expected_frames = round((source_frames - 1) * frame_time * 50) + 1
        csv_path = CSV / f"{source.stem}.csv"
        npz_path = NPZ / f"{source.stem}.npz"
        with csv_path.open() as stream:
            csv_rows = sum(1 for _ in stream) - 1
        if csv_rows != source_frames:
            raise ValueError(f"{csv_path}: {csv_rows} rows, expected {source_frames}")
        with np.load(npz_path) as data:
            if float(data["fps"]) != 50.0:
                raise ValueError(f"{npz_path}: FPS is not 50")
            for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                        "body_lin_vel_w", "body_ang_vel_w"):
                values = data[key]
                if len(values) != expected_frames or not np.isfinite(values).all():
                    raise ValueError(f"{npz_path}: invalid {key}")
            if data["joint_pos"].shape[1] != 23:
                raise ValueError(f"{npz_path}: expected 23 Chocolate joints")
        entries.append({"source": source.name, "source_frames": source_frames,
                        "output_frames": expected_frames, "csv": csv_path.name,
                        "npz": npz_path.name})

    manifest = OUTPUT / "manifest_50hz.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    temporary = OUTPUT / f".manifest_50hz.{os.getpid()}.tmp"
    temporary.write_text(json.dumps({"fps": 50, "robot": "chocolate", "motions": entries},
                                    indent=2) + "\n")
    os.replace(temporary, manifest)
    print(f"Verified {len(entries)} motions, {sum(x['output_frames'] for x in entries)} frames at 50 Hz")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
