"""The 3D half of the editor: a viser scene showing one generated model.

Owns the scene and physics loop and exposes the joints as data; the joint
sliders and simulate toggle live on the editor page (`editor/web/`), which runs
this class in the same process.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import viser
from mjviser.scene import ViserMujocoScene

from draft.editor.core import poses
from draft.generation import mjcf_assets


_PENETRATION_LIMIT_M = 0.002


def _torso_qpos_addr(model: mujoco.MjModel) -> int | None:
    """First of the free joint's three xyz and four wxyz coordinates."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "torso_link_freejoint")
    if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        return None
    bid = int(model.jnt_bodyid[jid])
    if model.body(bid).name != "torso_link" or model.body_parentid[bid] != 0:
        return None
    return int(model.jnt_qposadr[jid])


def _ground_check(model: mujoco.MjModel, data: mujoco.MjData) -> dict | None:
    """Report the deepest collision contact of each part with the scene floor."""
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor < 0 or model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT:
        return None
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    depths: dict[str, float] = {}
    for contact in data.contact:
        first, second = contact.geom1, contact.geom2
        other = second if first == floor else first if second == floor else -1
        if other < 0 or contact.dist >= 0:
            continue
        name = model.geom(other).name
        if model.geom_bodyid[other] == torso:
            part = "torso"
        elif name.endswith("_wheel_geom"):
            part = name.removesuffix("_geom")
        else:
            continue
        depths[part] = max(depths.get(part, 0.0), -float(contact.dist))
    return {"threshold_m": _PENETRATION_LIMIT_M, "depths_m": depths}


def _pitch_degrees(quat: np.ndarray) -> float | None:
    """Extract the world +Y twist over the full circle, including either half-turn."""
    w, y = quat[0], quat[2]
    if math.hypot(w, y) < 1e-12:
        return None  # a half-turn perpendicular to Y has no unique twist
    angle = math.degrees(2 * math.atan2(y, w))
    if abs(abs(angle) - 180) < 1e-10:
        return math.copysign(180.0, angle)
    if angle > 180:
        return angle - 360
    if angle < -180:
        return angle + 360
    return angle


def _payload_body(model: mujoco.MjModel) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top_payload")


class Viewer3D:
    """A viser server showing one MuJoCo model. The editor page drives it."""

    def __init__(self, port: int = 8080, verbose: bool = True) -> None:
        self.server = viser.ViserServer(port=port)
        # viser's own panel cannot be hidden; `floating` overlays the canvas
        # instead of taking a column from it.
        self.server.gui.configure_theme(control_layout="floating",
                                        show_logo=False, show_share_button=False)
        # The bound port: viser moves to the next free one if `port` is taken.
        self.port = self.server.get_port()
        if verbose:
            print(f"[viewer] 3D scene on http://localhost:{self.port}", flush=True)

        self._mj_model: mujoco.MjModel | None = None
        self._mj_data: mujoco.MjData | None = None
        self._scene: ViserMujocoScene | None = None
        self._scene_lock = threading.Lock()
        self._simulate = False
        #: One entry per movable joint: name, limits, and its qpos address.
        #: Handed to the page, which draws the sliders.
        self._joints: list[dict[str, Any]] = []
        self._preview_velocities: dict[str, float] = {}
        self._status = "Ready."

    # ── what the page drives ─────────────────────────────────────────────────

    def set_status(self, msg: str) -> None:
        self._status = msg

    @property
    def simulate(self) -> bool:
        return self._simulate

    @property
    def has_standing_pose(self) -> bool:
        return (self._mj_model is not None and mujoco.mj_name2id(
            self._mj_model, mujoco.mjtObj.mjOBJ_KEY, 'standing') >= 0)

    @staticmethod
    def _reset_data(model: mujoco.MjModel, data: mujoco.MjData,
                    *, zero: bool = False) -> None:
        key = (-1 if zero else mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_KEY, 'standing'))
        if key >= 0:
            mujoco.mj_resetDataKeyframe(model, data, key)
        else:
            mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)

    def set_simulate(self, on: bool) -> None:
        """Run physics, or hold the slider pose (resetting on the way out)."""
        with self._scene_lock:
            self._simulate = bool(on)
            self._clear_preview()
        if not self._simulate:
            self.reset_pose()

    def pose_state(self) -> dict:
        """Read the joint angles and base orientation from one scene state."""
        with self._scene_lock:
            model, data = self._mj_model, self._mj_data
            addr = None if model is None else _torso_qpos_addr(model)
            return {
                "joints": [{**j, "value": float(data.qpos[j["qadr"]]),
                            "preview_velocity": self._preview_velocities.get(j["name"], 0.0)}
                           for j in self._joints],
                "torso_pitch": ({"degrees": _pitch_degrees(data.qpos[addr + 3:addr + 7])}
                                if addr is not None else None),
                "base_z_m": float(data.qpos[addr + 2]) if addr is not None else None,
                "ground_check": (_ground_check(model, data)
                                 if addr is not None and not self._simulate else None),
                "simulate": self._simulate,
            }

    def joints(self) -> list[dict]:
        """The movable joints of the loaded model, with their current angles."""
        return self.pose_state()["joints"]

    def set_torso_pitch(self, degrees: float) -> None:
        if not math.isfinite(degrees) or not -180 <= degrees <= 180:
            raise ValueError("Torso Pitch must be between −180° and +180°.")
        target = math.copysign(math.floor(2 * abs(degrees) + 0.5) / 2, degrees)
        with self._scene_lock:
            model, data = self._paused_model()
            addr = _torso_qpos_addr(model)
            if addr is None:
                raise ValueError("This model has no torso_link free joint.")
            quat = data.qpos[addr + 3:addr + 7]
            current = _pitch_degrees(quat)
            if current is None:
                raise ValueError("Torso Pitch is undefined here. Reset the pose first.")
            half_delta = math.radians(target - current) / 2
            rotation = np.array([math.cos(half_delta), 0, math.sin(half_delta), 0])
            updated = np.empty(4)
            # Left multiplication applies the delta about world Y and preserves
            # the orientation left over after factoring out that Y rotation.
            mujoco.mju_mulQuat(updated, rotation, quat.copy())
            # Both signs describe the same half-turn. Keep the slider endpoint
            # that the user chose, also when the loaded quaternion was negated.
            if abs(target) == 180 and updated[2] * target < 0:
                updated *= -1
            quat[:] = updated / np.linalg.norm(updated)
            self._forward_pose()

    def set_base_z(self, meters: float) -> None:
        if not math.isfinite(meters) or abs(meters) >= mujoco.mjMAXVAL:
            raise ValueError("Enter a finite Base Z height within MuJoCo's position range.")
        with self._scene_lock:
            model, data = self._paused_model()
            addr = _torso_qpos_addr(model)
            if addr is None:
                raise ValueError("This model has no torso_link_freejoint.")
            data.qpos[addr + 2] = meters
            self._forward_pose()

    def _paused_model(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Caller holds the scene lock."""
        if self._simulate:
            raise ValueError("Stop physics before editing the pose.")
        if self._mj_model is None or self._mj_data is None:
            raise ValueError("Load a model first.")
        return self._mj_model, self._mj_data

    def _forward_pose(self) -> None:
        mujoco.mj_forward(self._mj_model, self._mj_data)
        if self._scene:
            self._scene.update_from_mjdata(self._mj_data)

    def model_info(self) -> dict:
        with self._scene_lock:
            model = self._mj_model
            if model is None:
                return {"keyframes": [], "sensors": [], "can_save_pose": False, "payload_mass": None}
            payload = _payload_body(model)
            return {
                "keyframes": [model.key(i).name for i in range(model.nkey) if model.key(i).name],
                "sensors": [{"name": model.sensor(i).name or f"sensor_{i}",
                             "size": int(model.sensor_dim[i])} for i in range(model.nsensor)],
                "can_save_pose": bool(model.njnt) and all(model.joint(i).name for i in range(model.njnt)),
                "payload_mass": float(model.body_mass[payload]) if payload >= 0 else 0.0,
            }

    def capture_pose(self) -> dict:
        with self._scene_lock:
            model, data = self._paused_model()
            pose = poses.capture(model, data.qpos)
            poses.positions(model, pose)
            return pose

    def load_pose(self, *, pose: dict | None = None, keyframe: str | None = None) -> None:
        with self._scene_lock:
            model, data = self._paused_model()
            if keyframe is not None:
                kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
                if kid < 0:
                    raise ValueError(f'Unknown keyframe "{keyframe}".')
                qpos = model.key_qpos[kid]
            else:
                qpos = poses.positions(model, pose)
            self._clear_preview()
            mujoco.mj_resetData(model, data)
            data.qpos[:] = qpos
            self._forward_pose()

    def set_joint(self, qadr: int, value: float) -> None:
        """Pose one joint. Ignored while physics is running, which owns qpos."""
        with self._scene_lock:
            if self._simulate or self._mj_data is None:
                return
            joint = next((j for j in self._joints if j["qadr"] == qadr), None)
            if joint is None or not math.isfinite(value):
                raise ValueError("Invalid joint position.")
            if joint["limited"] and not joint["lo"] <= value <= joint["hi"]:
                # Range inputs can round their last step by a few ulps.
                if not joint["lo"] - 1e-8 <= value <= joint["hi"] + 1e-8:
                    raise ValueError("Joint position is outside its range.")
                value = min(joint["hi"], max(joint["lo"], value))
            self._mj_data.qpos[qadr] = value
            self._forward_pose()

    def _clear_preview(self) -> None:
        """Called under the scene lock; preview momentum never enters physics."""
        self._preview_velocities = {}
        if self._mj_data is not None:
            for joint in getattr(self, '_joints', []):
                if joint.get('continuous'):
                    self._mj_data.qvel[joint['vadr']] = 0.0

    def stop_preview(self) -> None:
        with self._scene_lock:
            self._clear_preview()

    def set_preview_velocity(self, name: str, velocity: float) -> None:
        """Kinematic preview only: independent unlimited hinges, in rad/s."""
        if not math.isfinite(velocity):
            raise ValueError('preview velocity must be finite')
        with self._scene_lock:
            if self._simulate:
                return
            joint = next((j for j in self._joints if j['name'] == name), None)
            if joint is None or not joint.get('continuous'):
                raise ValueError(f'{name}: preview needs an unlimited hinge')
            limit = joint.get('velocity_limit')
            if limit is None or abs(velocity) > limit:
                raise ValueError(f'{name}: preview speed exceeds velocity limit {limit}')
            self._preview_velocities[name] = velocity

    def _step_preview(self, dt: float) -> None:
        """Advance raw qpos without wrapping; the page wraps its display only."""
        if self._simulate or self._mj_model is None or self._mj_data is None:
            return
        changed = False
        for j in self._joints:
            velocity = self._preview_velocities.get(j['name'], 0.0)
            if j.get('continuous'):
                self._mj_data.qvel[j['vadr']] = velocity
            if velocity:
                self._mj_data.qpos[j['qadr']] += velocity * dt
                changed = True
        if changed:
            mujoco.mj_forward(self._mj_model, self._mj_data)

    # ── model ─────────────────────────────────────────────────────────────────

    @classmethod
    def prepare_model(cls, mjcf_path: Path, *, pose: dict | None = None):
        """Compile and pose a candidate without touching the live scene."""
        scene_xml = Path(mjcf_path).parent / "scene.xml"
        load_path = scene_xml if scene_xml.is_file() else Path(mjcf_path)
        model = mjcf_assets.load_model(load_path)
        data = mujoco.MjData(model)
        if pose is None:
            cls._reset_data(model, data)
        else:
            data.qpos[:] = poses.positions(model, pose)
            mujoco.mj_forward(model, data)
        return model, data

    def check_payload_candidate(self, candidate: mujoco.MjModel, expected_mass: float) -> None:
        """A payload switch is limited to the installed box on a compatible model."""
        with self._scene_lock:
            current, _ = self._paused_model()
        new_payload = _payload_body(candidate)
        mass = float(candidate.body_mass[new_payload]) if new_payload >= 0 else 0.0
        if not math.isclose(mass, expected_mass, rel_tol=5e-6, abs_tol=1e-8):
            raise ValueError("Generated payload mass differs from the requested setting.")

        def parts(model, payload):
            bodies = [i for i in range(1, model.nbody) if i != payload]
            geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] != payload]
            return bodies, geoms

        before_bodies, before_geoms = parts(current, _payload_body(current))
        after_bodies, after_geoms = parts(candidate, new_payload)
        comparisons = (
            ("body", before_bodies, after_bodies, ("mass", "inertia", "pos", "quat", "ipos", "iquat")),
            ("geom", before_geoms, after_geoms, ("type", "size", "pos", "quat", "friction",
                                                "solref", "solimp", "contype", "conaffinity")),
        )
        mismatch = "The regenerated robot differs beyond its payload. Generate the design first."
        for kind, before, after, fields in comparisons:
            old_names = [getattr(current, kind)(i).name for i in before]
            new_names = [getattr(candidate, kind)(i).name for i in after]
            if old_names != new_names or any(not np.allclose(
                    getattr(current, f"{kind}_{field}")[before],
                    getattr(candidate, f"{kind}_{field}")[after], rtol=5e-6, atol=1e-8)
                    for field in fields):
                raise ValueError(mismatch)

        # The payload is fixed. There are no joints, DOFs or drives to remap.
        for field in ("jnt_axis", "jnt_pos", "jnt_range", "jnt_limited",
                      "dof_armature", "dof_damping", "dof_frictionloss",
                      "actuator_trnid", "actuator_gear", "actuator_ctrlrange",
                      "actuator_forcerange", "actuator_gainprm", "actuator_biasprm"):
            before, after = getattr(current, field), getattr(candidate, field)
            if before.shape != after.shape or not np.allclose(before, after, rtol=5e-6, atol=1e-8):
                raise ValueError(mismatch)

    def install_model(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Commit a candidate after compilation and pose checks have passed."""
        with self._scene_lock:
            self.server.scene.reset()
            try:
                scene = ViserMujocoScene(self.server, model, num_envs=1)
                scene.update_from_mjdata(data)
            except Exception:
                self.server.scene.reset()
                if self._mj_model is not None and self._scene is not None:
                    self._scene = ViserMujocoScene(self.server, self._mj_model, num_envs=1)
                    self._scene.update_from_mjdata(self._mj_data)
                raise
            self._mj_model, self._mj_data, self._scene = model, data, scene
            self._scan_joints()

    def load_model(self, mjcf_path: Path) -> bool:
        """Replace the 3D scene with a freshly-generated MJCF, in place."""
        try:
            self.install_model(*self.prepare_model(mjcf_path))
        except Exception as exc:
            self.set_status(f"**Error loading model:** {exc}")
            return False
        return True

    def clear_model(self) -> None:
        with self._scene_lock:
            self.server.scene.reset()
            self._mj_model = self._mj_data = self._scene = None
            self._simulate = False
            self._scan_joints()

    def reset_pose(self, *, zero: bool = False) -> None:
        with self._scene_lock:
            if self._mj_model is not None and self._mj_data is not None:
                self._clear_preview()
                self._reset_data(self._mj_model, self._mj_data, zero=zero)
                if self._scene:
                    self._scene.update_from_mjdata(self._mj_data)

    # ── joints ────────────────────────────────────────────────────────────────

    def _scan_joints(self) -> None:
        """Record the movable joints of the freshly-loaded model."""
        self._joints = []
        self._preview_velocities = {}
        model = self._mj_model
        if model is None:
            return
        HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
        SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
        for jid in range(model.njnt):
            jtype = int(model.jnt_type[jid])
            if jtype not in (HINGE, SLIDE):
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
            limited = bool(model.jnt_limited[jid])
            continuous = jtype == HINGE and not limited
            if limited:
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            elif continuous:
                lo = hi = None
            else:
                lo, hi = -1.0, 1.0
            numeric = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC,
                                        f'{name}_velocity_limit')
            speed = (float(model.numeric_data[model.numeric_adr[numeric]])
                     if numeric >= 0 and model.numeric_size[numeric] == 1 else None)
            if speed is not None and (not math.isfinite(speed) or speed <= 0):
                speed = None
            self._joints.append({
                "name": name, "lo": lo, "hi": hi,
                "qadr": int(model.jnt_qposadr[jid]),
                "vadr": int(model.jnt_dofadr[jid]),
                "limited": limited, "continuous": continuous,
                "velocity_limit": speed,
                "unit": "rad" if jtype == HINGE else "m",
            })

    # ── loop ──────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Run the render/physics loop on a daemon thread."""
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        previous = time.monotonic()
        while True:
            now = time.monotonic()
            elapsed, previous = min(now - previous, 0.1), now
            with self._scene_lock:
                if self._scene and self._mj_data and self._mj_model:
                    if self._simulate:
                        mujoco.mj_step(self._mj_model, self._mj_data)
                    else:
                        self._step_preview(elapsed)
                    self._scene.update_from_mjdata(self._mj_data)
            dt = (self._mj_model.opt.timestep
                  if (self._simulate and self._mj_model) else 1.0 / 60.0)
            time.sleep(dt)
