"""Editor pose files store joint positions by name, independent of qpos order."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np


_JOINT_TYPES = {
    mujoco.mjtJoint.mjJNT_FREE: ("free", 7),
    mujoco.mjtJoint.mjJNT_BALL: ("ball", 4),
    mujoco.mjtJoint.mjJNT_SLIDE: ("slide", 1),
    mujoco.mjtJoint.mjJNT_HINGE: ("hinge", 1),
}
_VERSION = 1


def named_joints(model: mujoco.MjModel) -> dict[str, tuple[int, int, str, int]]:
    """Each joint's ID, qpos address, type and width."""
    joints = {}
    for jid in range(model.njnt):
        name = model.joint(jid).name
        if not name or name in joints:
            raise ValueError("Saving poses requires a unique name for every joint.")
        kind, width = _JOINT_TYPES[int(model.jnt_type[jid])]
        joints[name] = (jid, int(model.jnt_qposadr[jid]), kind, width)
    return joints


def capture(model: mujoco.MjModel, qpos: np.ndarray) -> dict:
    return {name: {"type": kind, "qpos": qpos[addr:addr + width].tolist()}
            for name, (_, addr, kind, width) in named_joints(model).items()}


def positions(model: mujoco.MjModel, pose: dict) -> np.ndarray:
    """Validate the whole pose before returning an array suitable for MuJoCo."""
    joints = named_joints(model)
    if not isinstance(pose, dict) or set(pose) != set(joints):
        raise ValueError("Pose does not match this model's joint names.")
    qpos = model.qpos0.copy()
    for name, (jid, addr, kind, width) in joints.items():
        entry = pose[name]
        if not isinstance(entry, dict) or entry.get("type") != kind:
            raise ValueError(f"{name}: incompatible joint type in pose.")
        raw = entry.get("qpos")
        if (not isinstance(raw, list) or len(raw) != width
                or any(type(x) not in (int, float) for x in raw)):
            raise ValueError(f"{name}: expected {width} numeric position values.")
        values = np.asarray(raw, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: pose values must be finite.")
        if kind in ("free", "ball"):
            quat = values[-4:]
            norm = np.linalg.norm(quat)
            if abs(norm - 1.0) > 1e-6:
                raise ValueError(f"{name}: expected a unit quaternion (wxyz).")
            quat /= norm
        if model.jnt_limited[jid]:
            lo, hi = model.jnt_range[jid]
            angle = (2 * np.arccos(min(1.0, abs(values[0])))
                     if kind == "ball" else values[0])
            if not lo - 1e-8 <= angle <= hi + 1e-8:
                raise ValueError(f"{name}: pose position is outside its joint range.")
        qpos[addr:addr + width] = values
    return qpos


def read(folder: Path) -> dict[str, dict]:
    path = folder / "poses.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        raise ValueError(f"{path.name}: unsupported pose file version.")
    poses = data.get("poses")
    if not isinstance(poses, dict) or not all(name.strip() for name in poses):
        raise ValueError(f"{path.name}: invalid pose list.")
    return poses


def save(folder: Path, name: str, pose: dict, *, overwrite: bool = False) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Enter a name for the pose.")
    poses = read(folder)
    if name in poses and not overwrite:
        raise ValueError(f'A pose named "{name}" already exists.')
    poses[name] = pose
    path = folder / "poses.json"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder,
                                prefix=".poses-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"version": _VERSION, "poses": poses}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
