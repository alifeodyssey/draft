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
from scipy.interpolate import BPoly

from draft.paths import evaluation_dir


LEGS = ("fl", "fr", "rl", "rr")
JOINTS = tuple(f"{leg}_j{joint}" for leg in LEGS for joint in (1, 2, 3))
WHEELS = tuple(f"{leg}_j4" for leg in LEGS)
REFERENCE_FIELDS = ("q_ref", "qd_ref", "qdd_ref")
GEOMETRY_FIELDS = ("torso_x_geometry_ref_m", *(f"{joint}_roll_ref" for joint in WHEELS))
# Simulation gains tuned for the current Galileo X scene at 2 ms.
DEFAULT_KP = (1100.0, 450.0, 4500.0)  # J1, J2, J3, N m/rad
DEFAULT_KD = (20.0, 12.0, 42.0)  # J1, J2, J3, N m s/rad
LOADED_WHEEL_N = 1.0


def read_reference(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        required = ["time", *(f"{joint}_{field}" for field in REFERENCE_FIELDS for joint in JOINTS)]
        if len(set(fields)) != len(fields):
            raise ValueError("Reference column names must be unique")
        missing = sorted(set(required) - set(fields))
        if missing:
            raise ValueError(f"Missing reference columns: {', '.join(missing)}")
        optional = [field for field in GEOMETRY_FIELDS if field in fields]
        rows = list(reader)
        if len(rows) != 100:
            raise ValueError(f"Expected 100 MATLAB samples, got {len(rows)}")
        try:
            values = np.array([[float(row[field]) for field in required + optional] for row in rows])
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected numeric MATLAB reference fields on every row") from exc

    time = values[:, 0]
    if not np.isfinite(values).all() or time[0] != 0 or np.any(np.diff(time) <= 0):
        raise ValueError("Reference values must be finite and time must start at zero and increase")
    knots = values[:, 1:len(required)].reshape(len(time), len(REFERENCE_FIELDS), len(JOINTS))
    if not np.allclose(knots[[0, -1], 1:], 0, rtol=0, atol=1e-8):
        raise ValueError("Crouched and standing reference endpoints must be at rest")
    geometry = {field: values[:, len(required) + i] for i, field in enumerate(optional)}
    return time, knots, geometry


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


def simulate_standup(model, knot_time, knots, geometry, kp, kd, hold_sec):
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
    q_drive = model.jnt_qposadr[joints]
    dof_drive = model.jnt_dofadr[joints]
    crouched, standing = model.key("crouched").id, model.key("standing").id
    if not np.allclose(knots[[0, -1], 0], model.key_qpos[[crouched, standing]][:, q_drive],
                       rtol=0, atol=1e-5):
        raise ValueError("Reference endpoints differ from the scene's crouched/standing keyframes")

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
    mujoco.mj_resetDataKeyframe(model, data, crouched)
    # Time in the reference is relative to the initial crouched pose.
    data.time = 0
    count = len(time)
    qpos = np.empty((count, model.nq))
    qvel = np.empty((count, model.nv))
    qacc = np.empty_like(qvel)
    actual_tau = np.empty((count, len(all_hinges)))
    requested_tau = np.empty((count, len(joints)))
    normal = np.empty((count, len(wheel_geoms)))
    slip = np.empty_like(normal)
    angular_y = np.empty_like(normal)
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
    for index, name in enumerate(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")):
        columns[f"torso_{name}"] = base_pos[:, index]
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
    for field, samples in geometry.items():
        columns[field] = np.interp(target_time, knot_time, samples)

    tracking_error = np.abs(np.rad2deg(qpos[:, q_drive] - targets[:, 0]))
    report = {
        "mujoco_version": mujoco.__version__,
        "mass_kg": float(mujoco.mj_getTotalmass(model)),
        "gravity_m_s2": model.opt.gravity.tolist(),
        "reference_duration_s": duration,
        "simulated_duration_s": float(time[-1]),
        "step_s": dt,
        "steps": steps,
        "initial_keyframe": "crouched",
        "four_wheels_loaded_fraction": float(np.mean(np.all(normal >= LOADED_WHEEL_N, axis=1))),
        "initial_torso_z_m": float(base_pos[0, 2]),
        "final_torso_z_m": float(base_pos[-1, 2]),
        "standing_keyframe_torso_z_m": float(model.key_qpos[standing, q_base + 2]),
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Draft scene.xml or its generated directory")
    parser.add_argument("reference", type=Path, help="MATLAB standup_reference.csv")
    parser.add_argument("--output-dir", type=Path, help="directory for the new simulation outputs")
    parser.add_argument("--hold-sec", type=float, default=1.0, help="seconds at standing reference")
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
    destinations = [output / name for name in ("standup_dynamics.csv", "motor_torques.png", "standup_summary.json")]
    try:
        if any(path.exists() for path in destinations):
            raise ValueError(f"Simulation output already exists in {output}")
        knots = read_reference(reference)
        model = mujoco.MjModel.from_xml_path(str(scene))
        columns, report = simulate_standup(model, *knots, args.kp, args.kd, args.hold_sec)
        report.update(scene=str(scene), reference=str(reference))
        output.mkdir(parents=True, exist_ok=True)
        log, figure, summary = destinations
        np.savetxt(log, np.column_stack(list(columns.values())), delimiter=",", fmt="%.12g",
                   header=",".join(columns), comments="")
        plot_torques(figure, columns, report["reference_duration_s"])
        summary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"ERROR {exc}\n")

    print(f"Simulated {report['steps']} steps through {report['simulated_duration_s']:.3f} s")
    for role in (1, 2, 3):
        peak = max(report["joints"][f"{leg}_j{role}"]["peak_abs_torque_nm"] for leg in LEGS)
        print(f"J{role} peak applied torque: {peak:.3f} N m")
    print(f"Outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
