#!/usr/bin/env python
"""Run a MATLAB stand-up reference on the linked Galileo X MuJoCo scene."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation, Slerp

from draft.generation.wheel_leg_inspection import (
    MATLAB_ANGLE_TOLERANCE,
    MATLAB_AXIS_TOLERANCE_DEG,
    MATLAB_POSITION_TOLERANCE,
)
from draft.paths import evaluation_dir


LEGS = ("fl", "fr", "rl", "rr")
JOINTS = tuple(f"{leg}_j{joint}" for leg in LEGS for joint in (1, 2, 3))
WHEELS = tuple(f"{leg}_j4" for leg in LEGS)
REFERENCE_FIELDS = ("q_ref", "qd_ref", "qdd_ref")
GEOMETRY_FIELDS = ("torso_x_geometry_ref_m", *(f"{joint}_roll_ref" for joint in WHEELS))
BASE_FIELDS = ("torso_x_m", "torso_y_m", "torso_z_m", "torso_qw", "torso_qx", "torso_qy", "torso_qz")
WHEEL_INITIAL_FIELDS = tuple(f"{joint}_initial_rad" for joint in WHEELS)
# Simulation gains tuned for the current Galileo X scene at 2 ms.
DEFAULT_KP = (1100.0, 450.0, 4500.0)  # J1, J2, J3, N m/rad
DEFAULT_KD = (20.0, 12.0, 42.0)  # J1, J2, J3, N m s/rad
LOADED_WHEEL_N = 1.0


def read_reference(path: Path, *, require_base: bool = False):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        required = ["time", *(f"{joint}_{field}" for field in REFERENCE_FIELDS for joint in JOINTS)]
        if len(set(fields)) != len(fields):
            raise ValueError("Reference column names must be unique")
        missing = sorted(set(required) - set(fields))
        if missing:
            raise ValueError(f"Missing reference columns: {', '.join(missing)}")
        initial_fields = (*BASE_FIELDS, *WHEEL_INITIAL_FIELDS)
        has_base = require_base or any(field in fields for field in initial_fields)
        if has_base and (missing := sorted(set(initial_fields) - set(fields))):
            raise ValueError(f"Missing base or wheel reference columns: {', '.join(missing)}")
        optional = [field for field in (*GEOMETRY_FIELDS, *BASE_FIELDS) if field in fields]
        rows = list(reader)
        if len(rows) < 2:
            raise ValueError(f"Expected at least two MATLAB samples, got {len(rows)}")
        try:
            values = np.array([[float(row[field]) for field in required + optional] for row in rows])
            wheel_angles = [float(rows[0][field]) for field in WHEEL_INITIAL_FIELDS] if has_base else []
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected numeric trajectory samples and initial wheel angles") from exc

    time = values[:, 0]
    if (not np.isfinite(values).all() or not np.isfinite(wheel_angles).all()
            or time[0] != 0 or np.any(np.diff(time) <= 0)):
        raise ValueError("Reference values must be finite and time must start at zero and increase")
    knots = values[:, 1:len(required)].reshape(len(time), len(REFERENCE_FIELDS), len(JOINTS))
    if not np.allclose(knots[[0, -1], 1:], 0, rtol=0, atol=1e-8):
        raise ValueError("First and last reference samples must have zero velocity and acceleration")
    reference = {field: values[:, len(required) + i] for i, field in enumerate(optional)}
    if has_base:
        quat = np.column_stack([reference[field] for field in BASE_FIELDS[3:]])
        if not np.allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-6):
            raise ValueError("Expected unit wxyz reference quaternions")
        reference.update(zip(WHEEL_INITIAL_FIELDS, wheel_angles))
    return time, knots, reference


def load_scene(scene: Path, wheel_mode: str) -> mujoco.MjModel:
    if wheel_mode == "passive":
        return mujoco.MjModel.from_xml_path(str(scene))
    spec = mujoco.MjSpec.from_file(str(scene))
    for wheel in WHEELS:
        spec.add_equality(
            name=f"{wheel}_simulation_lock", type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=wheel, active=False,
            solref=(2 * spec.option.timestep, 1), solimp=(.999, .999, .001, .5, 2),
        )
    return spec.compile()


def initialize_from_reference(model, data, initial_joints, reference):
    base = model.joint("torso_link_freejoint").id
    q_base = model.jnt_qposadr[base]
    for offset, field in enumerate(BASE_FIELDS):
        data.qpos[q_base + offset] = reference[field][0]
    for joint, angle in zip(JOINTS, initial_joints):
        data.qpos[model.joint(joint).qposadr[0]] = angle
    for joint, field in zip(WHEELS, WHEEL_INITIAL_FIELDS):
        data.qpos[model.joint(joint).qposadr[0]] = reference[field]
    # The CSV allows rounding of unit quaternions.
    mujoco.mj_normalizeQuat(model, data.qpos)
    data.qvel.fill(0)
    data.time = 0
    mujoco.mj_forward(model, data)


def reference_base_samples(reference, knot_time, sample_time):
    xyz = [np.interp(sample_time, knot_time, reference[field]) for field in BASE_FIELDS[:3]]
    quat_xyzw = np.column_stack([reference[field] for field in (*BASE_FIELDS[4:], BASE_FIELDS[3])])
    rotations = Slerp(knot_time, Rotation.from_quat(quat_xyzw))(sample_time)
    return np.column_stack([*xyz, rotations.as_quat()[:, [3, 0, 1, 2]]])


def pitch_up_deg(quaternions):
    w, x, y, z = quaternions.T
    return np.rad2deg(np.arcsin(np.clip(2 * (x * z - w * y), -1, 1)))


def torque_transmissions(model: mujoco.MjModel, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if model.nu != len(JOINTS) or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError("Expected 12 joint motors for J1–J3 and no J4 actuator")
    targets = model.actuator_trnid[:, 0].tolist()
    if sorted(targets) != sorted(joints):
        raise ValueError("Expected one torque actuator per J1–J3 hinge, with J4 passive")
    actuators = np.array([targets.index(joint) for joint in joints])
    if (np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype != mujoco.mjtBias.mjBIAS_NONE)
            or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)):
        raise ValueError("PD output requires direct torque motors")
    joint_nm_per_ctrl = model.actuator_gear[actuators, 0] * model.actuator_gainprm[actuators, 0]
    if not np.isfinite(joint_nm_per_ctrl).all() or np.any(joint_nm_per_ctrl == 0):
        raise ValueError("A torque motor has an invalid gain or gear")
    return actuators, joint_nm_per_ctrl


def check_reference_model(model, params, design):
    """Check the compiled robot against the independent MATLAB design export."""
    errors = []
    for field, expected in {
        "matlab_exchange_version": 1, "upper_leg_link_length": .26,
        "lower_leg_link_length": .24, "j1_motor_inner_clearance_m": .18,
    }.items():
        if not all(math.isclose(float(source[field]), expected, rel_tol=0, abs_tol=1e-9)
                   for source in (params, design)):
            errors.append(f"{field}: expected {expected} in the MATLAB design and resolved parameters")
    if params.get("payload_mass_kg") != 0 or design.get("payload_mass_kg", 0) != 0:
        errors.append("Expected payload_mass_kg = 0 in the resolved parameters")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top_payload") >= 0:
        errors.append("The compiled scene contains top_payload")

    motor_names = ("JM150", "JM100", "JM250")
    for role, expected in enumerate(motor_names, start=1):
        field = f"J{role}_motor"
        if params.get(field) != expected or design.get(field) != expected:
            errors.append(f"{field}: expected {expected} in the MATLAB design and resolved parameters")

    metadata = design["_matlab_reference"]
    matlab_mass = float(metadata["total_mass_kg"])
    draft_mass = float(mujoco.mj_getTotalmass(model))
    if matlab_mass <= 0 or not math.isclose(draft_mass, matlab_mass, rel_tol=0, abs_tol=.001):
        errors.append(f"Total mass mismatch: MATLAB {matlab_mass:.6f} kg, MuJoCo {draft_mass:.6f} kg "
                      "(tolerance 0.001 kg)")

    # Use the independent pose and axes from MATLAB, without reading any MJCF keyframe.
    pose = metadata["poses"]["standing"]
    joints = {name: model.joint(name).id for name in (*JOINTS, *WHEELS)}
    if any(model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE for joint in joints.values()):
        raise ValueError("Expected hinge joints J1–J4")
    drives, scale = torque_transmissions(model, np.array([joints[joint] for joint in JOINTS]))
    data = mujoco.MjData(model)
    base = model.joint("torso_link_freejoint").id
    if model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("The torso must have a free joint")
    q_base = model.jnt_qposadr[base]
    data.qpos[q_base:q_base + 7] = [*pose["base_position_m"], *pose["base_quaternion_wxyz"]]
    for name, joint in joints.items():
        data.qpos[model.jnt_qposadr[joint]] = pose["joints"][name]["angle_rad"]
    mujoco.mj_kinematics(model, data)

    axis_errors = {}
    for name, joint in joints.items():
        axis = np.asarray(pose["joints"][name]["axis"], dtype=float)
        if axis.shape != (3,) or not math.isclose(np.linalg.norm(axis), 1, abs_tol=1e-6):
            raise ValueError(f"{name}: expected a unit MATLAB joint axis")
        actual_axis = data.xaxis[joint]
        error_deg = math.degrees(math.atan2(np.linalg.norm(np.cross(actual_axis, axis)), actual_axis @ axis))
        axis_errors[name] = error_deg
        if error_deg > MATLAB_AXIS_TOLERANCE_DEG:
            errors.append(f"{name}: directed joint axis differs by {error_deg:.3f} deg")
        if name in WHEELS:
            if model.jnt_limited[joint]:
                errors.append(f"{name}: expected a continuous hinge")
            continue
        field = f"j{name[-1]}_range"
        expected_range = np.asarray(design[field], dtype=float)
        if (expected_range.shape != (2,) or not model.jnt_limited[joint]
                or not np.allclose(params[field], expected_range, rtol=0, atol=MATLAB_ANGLE_TOLERANCE)
                or not np.allclose(model.jnt_range[joint], expected_range, rtol=0, atol=MATLAB_ANGLE_TOLERANCE)):
            errors.append(f"{name}: compiled joint range differs from the MATLAB design")

    for i, (name, actuator) in enumerate(zip(JOINTS, drives)):
        effort = float(params[f"j{name[-1]}_motor_effort"])
        if (not model.actuator_ctrllimited[actuator] or not model.actuator_forcelimited[actuator]
                or not np.allclose(np.sort(model.actuator_ctrlrange[actuator] * scale[i]), [-effort, effort])
                or not np.allclose(np.sort(model.actuator_forcerange[actuator] * model.actuator_gear[actuator, 0]),
                                   [-effort, effort])):
            errors.append(f"{name}: motor torque limits differ from the resolved JM configuration")
    for leg in LEGS:
        for body, expected in (("j3_output", .26), ("j4_housing", .24)):
            length = np.linalg.norm(model.body(f"{leg}_{body}").pos)
            if not math.isclose(length, expected, rel_tol=0, abs_tol=MATLAB_POSITION_TOLERANCE):
                errors.append(f"{leg}_{body}: compiled link length is {length:.6f} m, expected {expected} m")
    for left, right in (("fl", "fr"), ("rl", "rr")):
        a, b = [model.geom(f"{leg}_j1_housing_motor").id for leg in (left, right)]
        torso_y = data.xmat[model.jnt_bodyid[base]].reshape(3, 3)[:, 1]
        spacing = abs((data.geom_xpos[a] - data.geom_xpos[b]) @ torso_y)
        gap = spacing - model.geom_size[a, 1] - model.geom_size[b, 1]
        if not math.isclose(gap, .18, rel_tol=0, abs_tol=MATLAB_POSITION_TOLERANCE):
            errors.append(f"{left}/{right}: compiled J1 inner clearance is {gap:.6f} m, expected 0.18 m")

    return {
        "valid": not errors, "errors": errors, "matlab_mass_kg": matlab_mass,
        "mujoco_mass_kg": draft_mass, "mass_difference_kg": draft_mass - matlab_mass,
        "mass_tolerance_kg": .001, "max_directed_axis_error_deg": max(axis_errors.values()),
        "jm_motor_models": list(motor_names),
    }


def ground_contacts(model, data, floor, wheels):
    normal_force = np.zeros(len(wheels))
    slip_speed = np.full(len(wheels), np.nan)
    hardware_normal = {}
    wrench = np.zeros(6)
    jacobian = np.empty((3, model.nv))
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = contact.geom
        if contact.efc_address < 0 or floor not in (a, b):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        if wrench[0] <= 0:
            continue
        geom = b if a == floor else a
        if geom not in wheels:
            name = model.geom(geom).name
            hardware_normal[name] = hardware_normal.get(name, 0.0) + float(wrench[0])
            continue

        wheel = wheels[geom]
        normal_force[wheel] += wrench[0]
        # Point Jacobian includes the free torso, the leg and the passive wheel.
        mujoco.mj_jac(model, data, jacobian, None, contact.pos, model.geom_bodyid[geom])
        tangents = contact.frame.reshape(3, 3)[1:]
        speed = np.linalg.norm(tangents @ (jacobian @ data.qvel))
        slip_speed[wheel] = np.fmax(slip_speed[wheel], speed)
    slip_speed[normal_force < LOADED_WHEEL_N] = np.nan
    return normal_force, slip_speed, hardware_normal


def simulate_standup(model, knot_time, knots, reference, kp, kd, hold_sec, *,
                     mode="legacy", wheel_mode="passive"):
    if not np.isfinite([*kp, *kd, hold_sec]).all() or min(*kp, *kd, hold_sec) < 0:
        raise ValueError("PD gains and hold time must be finite and nonnegative")
    if (model.opt.gravity[2] >= 0
            or any(model.opt.disableflags & flag for flag in (
                mujoco.mjtDisableBit.mjDSBL_CONTACT, mujoco.mjtDisableBit.mjDSBL_GRAVITY,
                mujoco.mjtDisableBit.mjDSBL_CONSTRAINT, mujoco.mjtDisableBit.mjDSBL_ACTUATION,
            ))):
        raise ValueError("The scene must have gravity, contact, constraints and actuation enabled")
    floor = model.geom("floor").id
    if model.geom_bodyid[floor] != 0 or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError("Expected a fixed floor plane in the Draft scene")
    wheel_geoms = {model.geom(f"{leg}_wheel_geom").id: i for i, leg in enumerate(LEGS)}
    joints = np.array([model.joint(name).id for name in JOINTS])
    wheel_joints = np.array([model.joint(name).id for name in WHEELS])
    all_hinges = np.r_[joints, wheel_joints]
    if (np.any(model.jnt_type[all_hinges] != mujoco.mjtJoint.mjJNT_HINGE)
            or np.any(model.jnt_limited[wheel_joints])):
        raise ValueError("Expected hinge joints and continuous J4 wheel rotation")
    actuator_ids, torque_scale = torque_transmissions(model, joints)
    base = model.joint("torso_link_freejoint").id
    if model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("The torso must have a free joint")
    q_base = int(model.jnt_qposadr[base])
    dof_base = int(model.jnt_dofadr[base])
    q_joint = model.jnt_qposadr[all_hinges]
    dof_joint = model.jnt_dofadr[all_hinges]
    q_drive, q_wheel = np.split(q_joint, [len(JOINTS)])
    dof_drive = dof_joint[:len(JOINTS)]

    dt = float(model.opt.timestep)
    duration = float(knot_time[-1])
    steps = max(1, math.ceil((duration + hold_sec) / dt - 1e-9))
    time = dt * np.arange(steps + 1)
    target_time = np.minimum(time, duration)
    # Hermite interpolation uses MATLAB's angle, velocity and acceleration at
    # each knot, reproducing the original quintic between export samples.
    spline = BPoly.from_derivatives(knot_time, knots)
    targets = np.stack([spline(target_time, nu=order) for order in range(3)], axis=1)
    limited = model.jnt_limited[joints].astype(bool)
    lower, upper = model.jnt_range[joints[limited]].T
    if (not np.isfinite(targets).all()
            or np.any(targets[:, 0, limited] < lower - 1e-8)
            or np.any(targets[:, 0, limited] > upper + 1e-8)):
        raise ValueError("The interpolated reference exceeds the scene's joint limits")
    kp = np.tile(kp, len(LEGS))
    kd = np.tile(kd, len(LEGS))

    data = mujoco.MjData(model)
    base_ref = None
    if mode == "legacy":
        crouched, standing = model.key("crouched").id, model.key("standing").id
        if not np.allclose(knots[[0, -1], 0], model.key_qpos[[crouched, standing]][:, q_drive],
                           rtol=0, atol=1e-5):
            raise ValueError("Reference endpoints differ from the scene's crouched/standing keyframes")
        mujoco.mj_resetDataKeyframe(model, data, crouched)
        data.time = 0
    else:
        initialize_from_reference(model, data, knots[0, 0], reference)
        base_ref = reference_base_samples(reference, knot_time, target_time)
    initial_wheel_angles = data.qpos[q_wheel].copy()
    lock_ids = []
    if wheel_mode == "locked":
        lock_ids = [model.equality(f"{wheel}_simulation_lock").id for wheel in WHEELS]
        # A one-joint equality is defined relative to the model's qpos0.
        model.eq_data[lock_ids, 0] = initial_wheel_angles - model.qpos0[q_wheel]
        data.eq_active[lock_ids] = True
        mujoco.mj_forward(model, data)

    count = len(time)
    qpos = np.empty((count, model.nq))
    qvel = np.empty((count, model.nv))
    qacc = np.empty_like(qvel)
    actual_tau = np.empty((count, len(all_hinges)))
    requested_tau = np.empty((count, len(joints)))
    normal = np.empty((count, len(wheel_geoms)))
    slip = np.empty_like(normal)
    angular_y = np.empty_like(normal)
    wheel_locked = np.zeros_like(normal, dtype=bool)
    wheel_lock_torque = np.zeros_like(normal)
    hardware_normal = np.zeros(count)
    hardware_peak = {}
    velocity = np.zeros(6)

    for i, instant in enumerate(time):
        if not math.isclose(data.time, instant, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"MuJoCo did not reach the expected time at step {i}")
        q_ref, qd_ref, _ = targets[i]
        requested_tau[i] = kp * (q_ref - data.qpos[q_drive]) + kd * (qd_ref - data.qvel[dof_drive])
        data.ctrl[actuator_ids] = requested_tau[i] / torque_scale
        # Evaluate forces and contacts at the logged state before integration.
        # mj_step then advances the free torso and every hinge.
        mujoco.mj_forward(model, data)
        qpos[i], qvel[i], qacc[i] = data.qpos, data.qvel, data.qacc
        actual_tau[i] = data.qfrc_actuator[dof_joint]
        if not np.isfinite(np.r_[qpos[i], qvel[i], qacc[i], actual_tau[i]]).all():
            raise ValueError(f"MuJoCo produced a nonfinite state or force at {instant:.6f} s")
        normal[i], slip[i], other = ground_contacts(model, data, floor, wheel_geoms)
        if lock_ids:
            wheel_locked[i] = data.eq_active[lock_ids]
            equality_rows = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            equality_forces = dict(zip(data.efc_id[equality_rows], data.efc_force[equality_rows]))
            wheel_lock_torque[i] = [equality_forces.get(eq_id, 0.) for eq_id in lock_ids]
        hardware_normal[i] = sum(other.values())
        for name, force in other.items():
            hardware_peak[name] = max(hardware_peak.get(name, 0.0), force)
        for geom, index in wheel_geoms.items():
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
            angular_y[i, index] = velocity[1]
        if i < steps:
            mujoco.mj_step(model, data)

    if np.any(data.warning.number):
        warning_names = [mujoco.mjtWarning(int(index)).name for index in np.flatnonzero(data.warning.number)]
        raise ValueError(f"MuJoCo warnings during simulation: {', '.join(warning_names)}")

    base_pos = qpos[:, q_base:q_base + 7]
    wheel_roll = np.vstack([np.zeros(len(wheel_geoms)),
                            np.cumsum((angular_y[1:] + angular_y[:-1]) * (dt / 2), axis=0)])
    active_torques = actual_tau[:, :len(JOINTS)]
    columns = {"time": time}
    for index, name in enumerate(BASE_FIELDS):
        columns[name] = base_pos[:, index]
    for index, axis in enumerate(("vx", "vy", "vz", "wx", "wy", "wz")):
        columns[f"torso_{axis}"] = qvel[:, dof_base + index]
    for index, joint in enumerate((*JOINTS, *WHEELS)):
        columns[f"{joint}_q_rad"] = qpos[:, q_joint[index]]
        columns[f"{joint}_qd_rad_s"] = qvel[:, dof_joint[index]]
        columns[f"{joint}_qdd_rad_s2"] = qacc[:, dof_joint[index]]
        columns[f"{joint}_tau_applied_nm"] = actual_tau[:, index]
    for index, joint in enumerate(JOINTS):
        for order, field in enumerate(REFERENCE_FIELDS):
            columns[f"{joint}_{field}"] = targets[:, order, index]
        columns[f"{joint}_tau_pd_nm"] = requested_tau[:, index]
    for index, leg in enumerate(LEGS):
        columns[f"{leg}_wheel_normal_n"] = normal[:, index]
        columns[f"{leg}_wheel_slip_m_s"] = slip[:, index]
        columns[f"{leg}_wheel_world_y_roll_rad"] = wheel_roll[:, index]
    columns["hardware_ground_normal_n"] = hardware_normal
    for field in GEOMETRY_FIELDS:
        if field in reference:
            columns[field] = np.interp(target_time, knot_time, reference[field])

    pitch = columns["torso_pitch_up_deg"] = pitch_up_deg(base_pos[:, 3:])
    if base_ref is not None:
        for name, samples in zip(BASE_FIELDS, base_ref.T):
            columns[f"{name}_ref"] = samples
        pitch_ref = columns["torso_pitch_up_deg_ref"] = pitch_up_deg(base_ref[:, 3:])
    signed_tracking_error = np.rad2deg(qpos[:, q_drive] - targets[:, 0])
    tracking_error = np.abs(signed_tracking_error)
    for index, joint in enumerate(JOINTS):
        columns[f"{joint}_tracking_error_deg"] = signed_tracking_error[:, index]
    for index, wheel in enumerate(WHEELS):
        columns[f"{wheel}_locked"] = wheel_locked[:, index]
        columns[f"{wheel}_lock_torque_nm"] = wheel_lock_torque[:, index]
    reference_end = int(np.searchsorted(time, duration - 1e-9))
    report = {
        "mujoco_version": mujoco.__version__,
        "mass_kg": float(mujoco.mj_getTotalmass(model)),
        "gravity_m_s2": model.opt.gravity.tolist(),
        "reference_duration_s": duration,
        "simulated_duration_s": float(time[-1]),
        "step_s": dt,
        "steps": steps,
        "initial_keyframe": "crouched" if mode == "legacy" else None,
        "initial_state_source": "scene_keyframe" if mode == "legacy" else "reference_first_row",
        "reference_mode": mode,
        "reference_samples": len(knot_time),
        "wheel_mode": wheel_mode,
        "four_wheels_loaded_fraction": float(np.mean(np.all(normal >= LOADED_WHEEL_N, axis=1))),
        "initial_torso_z_m": float(base_pos[0, 2]),
        "final_torso_z_m": float(base_pos[-1, 2]),
        "torso_displacement_x_m": float(base_pos[-1, 0] - base_pos[0, 0]),
        "kp_nm_per_rad_j1_j2_j3": kp[:3].tolist(),
        "kd_nm_s_per_rad_j1_j2_j3": kd[:3].tolist(),
        "hardware_floor_contact": {
            "peak_normal_n": float(hardware_normal.max()),
            "time_at_or_above_1_n_s": float(np.count_nonzero(hardware_normal[:-1] >= 1.0) * dt),
            "peak_normal_by_geom_n": hardware_peak,
        },
        "joints": {},
        "wheels": {},
    }
    if mode == "legacy":
        report["standing_keyframe_torso_z_m"] = float(model.key_qpos[standing, q_base + 2])
    if base_ref is not None:
        report["reference_end"] = {
            "logged_time_s": float(time[reference_end]),
            "torso_xyz_m": base_pos[reference_end, :3].tolist(),
            "torso_xyz_ref_m": base_ref[reference_end, :3].tolist(),
            "torso_pitch_up_deg": float(pitch[reference_end]),
            "torso_pitch_up_deg_ref": float(pitch_ref[reference_end]),
            "max_joint_tracking_error_deg": float(tracking_error[reference_end].max()),
        }
    if "torso_x_geometry_ref_m" in columns:
        x_ref = columns["torso_x_geometry_ref_m"]
        report["geometry_reference_torso_displacement_x_m"] = float(x_ref[-1] - x_ref[0])
    for index, joint in enumerate(JOINTS):
        torque = active_torques[:, index]
        peak = np.argmax(np.abs(torque))
        report["joints"][joint] = {
            "peak_abs_torque_nm": float(abs(torque[peak])),
            "signed_peak_torque_nm": float(torque[peak]),
            "peak_time_s": float(time[peak]),
            "final_torque_nm": float(torque[-1]),
            "max_tracking_error_deg": float(tracking_error[:, index].max()),
            "final_tracking_error_deg": float(tracking_error[-1, index]),
            "limited_steps": int(np.count_nonzero(np.abs(requested_tau[:-1, index] - torque[:-1]) > 1e-6)),
        }
        numeric = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"{joint}_continuous_torque")
        if numeric >= 0:
            report["joints"][joint]["continuous_rating_nm"] = float(
                model.numeric_data[model.numeric_adr[numeric]])

    for index, leg in enumerate(LEGS):
        loaded_slip = slip[np.isfinite(slip[:, index]), index]
        wheel = report["wheels"][leg] = {
            "peak_normal_n": float(normal[:, index].max()),
            "final_normal_n": float(normal[-1, index]),
            "peak_loaded_slip_m_s": float(loaded_slip.max()) if loaded_slip.size else None,
            "rms_loaded_slip_m_s": float(np.sqrt(np.mean(loaded_slip**2))) if loaded_slip.size else None,
            "final_j4_angle_rad": float(qpos[-1, q_joint[len(JOINTS) + index]]),
            "initial_j4_angle_rad": float(initial_wheel_angles[index]),
            "max_j4_angle_change_rad": float(np.max(np.abs(qpos[:, q_wheel[index]] - initial_wheel_angles[index]))),
            "locked": bool(wheel_locked[-1, index]),
            "peak_abs_lock_torque_nm": float(np.abs(wheel_lock_torque[:, index]).max()),
            "peak_abs_actuator_torque_nm": float(np.abs(actual_tau[:, len(JOINTS) + index]).max()),
            "final_world_y_roll_rad": float(wheel_roll[-1, index]),
        }
        field = f"{leg}_j4_roll_ref"
        if field in columns:
            wheel["final_world_y_geometry_ref_rad"] = float(columns[field][-1])
    return columns, report


def plot_torques(path: Path, columns: dict, duration: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.09, top=.875, hspace=.12)
    time = columns["time"]
    for role, ax in enumerate(axes, start=1):
        for leg, color, style in zip(LEGS, ("#147d86", "#57b9a3", "#433b93", "#ee8e4e"),
                                     ("-", "--", "-", "--")):
            ax.plot(time, columns[f"{leg}_j{role}_tau_applied_nm"], label=leg.upper(),
                    color=color, linestyle=style, linewidth=1.5)
        ax.axvspan(duration, time[-1], color="#e7eff5", zorder=0)
        ax.axhline(0, color="#9aa2ad", linewidth=.7)
        ax.grid(axis="y", color="#e1e6eb", linewidth=.7)
        ax.set_ylabel(f"J{role}  (N·m)")
        ax.set_xlim(0, time[-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="upper center", bbox_to_anchor=(.53, .931),
               frameon=False)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle("Galileo X stand-up | applied motor output torque", y=.977, fontsize=15)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_base_tracking(path: Path, columns: dict, duration: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True, layout="constrained")
    time = columns["time"]
    labels = ("X (m)", "Y (m)", "Z (m)", "Pitch up (deg)")
    for ax, field, label in zip(axes, (*BASE_FIELDS[:3], "torso_pitch_up_deg"), labels):
        ax.plot(time, columns[f"{field}_ref"], "--", color="#b46c34", label="MATLAB reference")
        ax.plot(time, columns[field], color="#147d86", label="MuJoCo actual")
        ax.axvspan(duration, time[-1], color="#e7eff5", zorder=0)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle("Galileo X stand-up · floating base")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Draft scene.xml or its generated directory")
    parser.add_argument("reference", type=Path, help="MATLAB reference CSV")
    parser.add_argument("--mode", choices=("legacy", "reference"), default="legacy",
                        help="initialize from crouched keyframe or from the first CSV row")
    parser.add_argument("--wheel-mode", choices=("passive", "locked"), default="passive",
                        help="passive rolling or joint equality locks at the initial J4 angles")
    parser.add_argument("--matlab-design", type=Path, help="MATLAB design JSON for model checks "
                        "(reference mode defaults to galileo_x_override.json beside scene.xml)")
    parser.add_argument("--output-dir", type=Path, help="directory for the new simulation outputs")
    parser.add_argument("--hold-sec", type=float, default=1.0, help="seconds at the final joint reference")
    parser.add_argument("--kp", type=float, nargs=3, default=DEFAULT_KP, metavar=("J1", "J2", "J3"),
                        help="position gains in N m/rad (default: %(default)s)")
    parser.add_argument("--kd", type=float, nargs=3, default=DEFAULT_KD, metavar=("J1", "J2", "J3"),
                        help="velocity gains in N m s/rad (default: %(default)s)")
    args = parser.parse_args()

    scene = (args.scene / "scene.xml" if args.scene.is_dir() else args.scene).resolve()
    reference = args.reference.resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir or evaluation_dir("galileo_x", scene.parent) / "standup" / stamp
    output = output.resolve()
    log = output / "standup_dynamics.csv"
    figure = output / "motor_torques.png"
    summary = output / "standup_summary.json"
    base_figure = output / "base_tracking.png"
    try:
        if any(path.exists() for path in (log, figure, summary, base_figure)):
            raise ValueError(f"Simulation output already exists in {output}")
        generic = args.mode == "reference"
        knots = read_reference(reference, require_base=generic)
        model = load_scene(scene, args.wheel_mode)
        if generic:
            design_path = (args.matlab_design or scene.parent / "galileo_x_override.json").resolve()
            design = json.loads(design_path.read_text(encoding="utf-8-sig"))
            params = yaml.safe_load((scene.parent / "parameters_resolved.yaml").read_text(encoding="utf-8"))
            consistency = check_reference_model(model, params, design)
            if not consistency["valid"]:
                raise ValueError("Model consistency check failed: " + "; ".join(consistency["errors"]))
        columns, report = simulate_standup(model, *knots, args.kp, args.kd, args.hold_sec,
                                          mode=args.mode, wheel_mode=args.wheel_mode)
        report.update(scene=str(scene), reference=str(reference))
        if generic:
            report.update(matlab_design=str(design_path), model_consistency=consistency)
        output.mkdir(parents=True, exist_ok=True)
        np.savetxt(log, np.column_stack(list(columns.values())), delimiter=",", fmt="%.12g",
                   header=",".join(columns), comments="")
        plot_torques(figure, columns, report["reference_duration_s"])
        if generic:
            plot_base_tracking(base_figure, columns, report["reference_duration_s"])
        summary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(2, f"ERROR {exc}\n")

    print(f"Simulated {report['steps']} steps through {report['simulated_duration_s']:.3f} s")
    for role in (1, 2, 3):
        peak = max(report["joints"][f"{leg}_j{role}"]["peak_abs_torque_nm"] for leg in LEGS)
        print(f"J{role} peak applied torque: {peak:.3f} N m")
    print(f"Outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
