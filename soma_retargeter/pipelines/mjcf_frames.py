"""Utilities for resolving body and site frames from MJCF assets."""

import xml.etree.ElementTree as ET

import numpy as np


def load_mjcf_site_frames(mjcf_path):
    """Return named site frames as ``(parent_body, pos, quat_xyzw)``."""
    root = ET.parse(mjcf_path).getroot()
    frames = {}

    def visit(element, parent_body=None):
        current_body = element.get("name") if element.tag == "body" else parent_body
        if element.tag == "site" and current_body is not None:
            pos = np.fromstring(element.get("pos", "0 0 0"), sep=" ", dtype=np.float32)
            quat_wxyz = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ", dtype=np.float32)
            if pos.size != 3 or quat_wxyz.size != 4:
                raise ValueError(f"Invalid local frame on MJCF site [{element.get('name')}]")
            frames[element.get("name")] = (current_body, pos, quat_wxyz[[1, 2, 3, 0]])
        for child in element:
            visit(child, current_body)

    visit(root)
    return frames


def resolve_target_link(name, body_names, site_frames):
    """Resolve a target name to a body and body-local frame."""
    if name in body_names:
        return body_names.index(name), np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1], dtype=np.float32)
    if name in site_frames:
        body_name, offset, rotation = site_frames[name]
        if body_name not in body_names:
            raise ValueError(f"Parent body [{body_name}] for site [{name}] is not in the Newton model")
        return body_names.index(body_name), offset, rotation
    raise ValueError(f"Target [{name}] is neither a Newton body nor an MJCF site")


def transform_local_point(body_q, local_pos):
    """Transform a body-local point with a Newton xyzw body transform."""
    position = np.asarray(body_q[:3], dtype=np.float64)
    x, y, z, w = np.asarray(body_q[3:7], dtype=np.float64)
    point = np.asarray(local_pos, dtype=np.float64)
    qvec = np.array([x, y, z])
    rotated = point + 2.0 * np.cross(qvec, np.cross(qvec, point) + w * point)
    return (position + rotated).astype(np.float32)
