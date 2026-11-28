# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation as R

from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer

_CSV_EXPORT_ROOT_TITLE = ["Frame", "root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ"]


def get_csv_profile_for_target(target: str):
    """Load the shared robot profile used to determine CSV joint ordering."""
    from soma_retargeter.robotics.robot_registry import registry

    profile_path = registry.get(target).profile_path
    if profile_path is None:
        return None
    with open(profile_path, encoding="utf-8") as stream:
        return json.load(stream)


def get_csv_config_for_target(target: str):
    """Instantiate a target-specific adapter for non-standard CSV layouts."""
    from soma_retargeter.robotics.robot_registry import registry

    factory = registry.get(target).csv_config_factory
    return factory() if factory is not None else None


def _csv_joint_names(profile, actuated_joint_names=None):
    if profile is None:
        return list(actuated_joint_names or [])
    try:
        names = profile["joint_orders"]["retargeting_csv"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Robot profile must define joint_orders.retargeting_csv") from exc
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("joint_orders.retargeting_csv must be a list of joint names")
    return names


def load_csv(file_path: str, fps: float = 120.0, csv_profile=None, csv_config=None) -> CSVAnimationBuffer:
    """
    Load a robot motion CSV file into a ``CSVAnimationBuffer``.
    Args:
        file_path (str): Path to the CSV file to load.
        fps (float, optional): Frames per second for the animation. Defaults to 120.0.
    Returns:
        CSVAnimationBuffer: An animation buffer containing the loaded and converted animation data.
    Raises:
        FileNotFoundError: If the CSV file at file_path does not exist.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        print(f"[INFO]: Loading CSV [{file_path}]")
        header = next(csv.reader(f), [])
        if csv_config is not None and header != csv_config.csv_header:
            raise ValueError("CSV header does not match target CSV adapter")
        expected_header = _CSV_EXPORT_ROOT_TITLE + [
            f"{name}_dof" for name in _csv_joint_names(csv_profile)
        ]
        if csv_profile is not None and header != expected_header:
            raise ValueError("CSV header does not match profile joint order")
        f.seek(0)
        csv_data = np.loadtxt(f, delimiter=',', skiprows=1)
        if csv_data.ndim == 1:
            csv_data = csv_data[np.newaxis, :]
        num_frames = csv_data.shape[0]
        if csv_config is not None:
            animation_data = np.stack([csv_config.to_anim_frame(row) for row in csv_data])
            return CSVAnimationBuffer.create_from_raw_data(animation_data, fps)
        joint_names = _csv_joint_names(csv_profile)
        if csv_profile is not None and csv_data.shape[1] != 7 + len(joint_names):
            raise ValueError(f"CSV has {csv_data.shape[1] - 7} joints; profile declares {len(joint_names)}")
        # first column is frame index, so skip it
        num_joint_dofs = csv_data.shape[1]# 6 is root translation, root rotation, and 1 is frame index, but we want to include 1 joint for hip
        anim_data = np.zeros((num_frames, num_joint_dofs), dtype=np.float32)
        for i in range(num_frames):
            # first column is frame index, so skip it
            # first 3 are root translation that needs scale
            anim_data[i, 0:3] = csv_data[i, 1:4] * 0.01
            # now next 3 is root rotation that needs to be converted to quaternion
            euler= np.deg2rad(csv_data[i, 4:7])
            anim_data[i, 3:7] = R.from_euler('xyz', euler).as_quat()
            # note that since we convert 3 eulers to 4 floats quat, now we're in the same index after removing the first column of index
            # next quaternion, we want to copy exactly same, so no touch
            for j in range(7, num_joint_dofs):
                anim_data[i, j] = np.deg2rad(csv_data[i, j])

        return CSVAnimationBuffer.create_from_raw_data(anim_data, fps)


def save_csv(file_path: str, actuated_joint_names: list[str], buffer: CSVAnimationBuffer,
             csv_profile=None, csv_config=None) -> None:
    """
    Save a ``CSVAnimationBuffer`` to a robot motion CSV file.

    Args:
        file_path (str): The path where the CSV file will be saved.
		actuated_joint_names (list): List of joints to be written
        buffer (CSVAnimationBuffer): The animation buffer containing frame data to be saved.

    Raises:
        RuntimeError: If the buffer is empty or invalid.
        OSError: If the file cannot be opened or written.
    """
    if buffer is None or buffer.num_frames == 0:
        raise RuntimeError("[ERROR]: Empty or invalid buffer.")

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if csv_config is not None:
            writer.writerow(csv_config.csv_header)
            for i in range(buffer.num_frames):
                writer.writerow(csv_config.to_csv_row(i, buffer.get_data(i)))
            return
        joint_names = _csv_joint_names(csv_profile, actuated_joint_names)
        writer.writerow(_CSV_EXPORT_ROOT_TITLE + [f"{name}_dof" for name in joint_names])

        for i in range(buffer.num_frames):
            data = buffer.get_data(i)

            t = np.asarray(data[0:3]) * 100.0
            euler = R.from_quat(np.asarray(data[3:7])).as_euler('xyz', degrees=True)

            row = [i, t[0], t[1], t[2], euler[0], euler[1], euler[2]]
            row.extend(np.rad2deg(data[7:]))
            writer.writerow(row)
