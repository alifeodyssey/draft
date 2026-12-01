"""Regression for the timed control and the diagnostic-only geometry columns."""

import runpy

import mujoco
import numpy as np
import pytest

from draft.generation.generator import RobotGenerator
from draft.paths import repo_root
from draft.robots import robot_dir


def test_standup_uses_only_j1_j2_j3_references_for_control(tmp_path):
    script = runpy.run_path(str(repo_root() / "scripts" / "simulate_galileo_standup.py"))
    joints = script["JOINTS"]
    overrides = {"matlab_exchange_version": 1, "j1_motor_inner_clearance_m": .18}
    RobotGenerator(robot_dir("galileo_x")).generate(tmp_path, params_override=overrides)
    model = mujoco.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    qpos_ids = [model.joint(name).qposadr[0] for name in joints]
    initial = model.key("crouched").qpos[qpos_ids]
    travel = model.key("standing").qpos[qpos_ids] - initial
    time = np.linspace(0, 1, 100)
    data = {
        f"{joint}_{name}": values[:, i]
        for name, values in (
            ("q_ref", initial + (10*time**3 - 15*time**4 + 6*time**5)[:, None] * travel),
            ("qd_ref", (30*time**2 - 60*time**3 + 30*time**4)[:, None] * travel),
            ("qdd_ref", (60*time - 180*time**2 + 120*time**3)[:, None] * travel),
        )
        for i, joint in enumerate(joints)
    }
    reference = tmp_path / "standup_reference.csv"
    # Reverse the column order to check that the reader maps by joint name.
    data["time"] = time
    data["fl_j4_roll_ref"] = 100 * time
    data["torso_x_geometry_ref_m"] = -100 * time
    headers = list(reversed(data))
    np.savetxt(reference, np.column_stack([data[name] for name in headers]), delimiter=",",
               header=",".join(headers), comments="")
    knots, samples, geometry = script["read_reference"](reference)
    run = script["simulate_standup"]
    gains = (script["DEFAULT_KP"], script["DEFAULT_KD"])
    actual, report = run(model, knots, samples, geometry, *gains, .1)
    control, _ = run(model, knots, samples, {}, *gains, .1)
    for name, values in control.items():
        np.testing.assert_array_equal(actual[name], values)

    assert report["initial_keyframe"] == "crouched"
    assert actual["time"][-1] == pytest.approx(1.1)
    assert np.ptp(actual["torso_x_m"]) > .001
    assert np.ptp(actual["fl_j4_q_rad"]) > .001
    np.testing.assert_array_equal(actual["fl_j4_tau_applied_nm"], 0)
    assert report["joints"]["fl_j3"]["peak_abs_torque_nm"] > 0
    for index, joint in enumerate(joints):
        t = np.minimum(actual["time"], 1)
        expected = initial[index] + (10*t**3 - 15*t**4 + 6*t**5) * travel[index]
        np.testing.assert_allclose(actual[f"{joint}_q_ref"], expected, rtol=0, atol=1e-12)
