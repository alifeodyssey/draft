"""Regression for timed stand-up control and exact dynamics-log replay."""

import runpy
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

import draft.paths
from draft.generation.generator import RobotGenerator
from draft.paths import repo_root
from draft.robots import robot_dir


def test_standup_uses_only_j1_j2_j3_references_for_control(tmp_path, monkeypatch):
    script = runpy.run_path(str(repo_root() / "scripts" / "simulate_galileo_standup.py"))
    joints = script["JOINTS"]
    overrides = {"matlab_exchange_version": 1, "j1_motor_inner_clearance_m": .18}
    design = tmp_path / "generated" / "galileo_x_matlab" / "test_design"
    RobotGenerator(robot_dir("galileo_x")).generate(design, params_override=overrides)
    model = mujoco.MjModel.from_xml_path(str(design / "scene.xml"))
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

    before = set(design.iterdir())
    main = script["main"]
    monkeypatch.setattr(draft.paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["simulate_galileo_standup.py", str(design), str(reference)])
    monkeypatch.setitem(main.__globals__, "plot_torques", lambda path, *_: path.touch())
    assert main() == 0
    results = tmp_path / "eval_results" / "galileo_x" / "galileo_x_matlab" / "test_design"
    (summary,) = results.glob("standup/*/standup_summary.json")
    assert (summary.parent / "standup_dynamics.csv").is_file()
    assert set(design.iterdir()) == before


def test_reference_mode_starts_without_keyframes_and_locks_nonzero_wheel_angles(tmp_path):
    script = runpy.run_path(str(repo_root() / "scripts" / "simulate_galileo_standup.py"))
    RobotGenerator(robot_dir("galileo_x")).generate(tmp_path, params_override={
        "matlab_exchange_version": 1, "j1_motor_inner_clearance_m": .18, "payload_mass_kg": 0,
    })
    scene = tmp_path / "scene.xml"
    original = mujoco.MjModel.from_xml_path(str(scene))
    stand = original.key("standing").qpos
    robot_xml = tmp_path / "galileo_x.xml"
    tree = ET.parse(robot_xml)
    root = tree.getroot()
    root.remove(root.find("keyframe"))
    root.find("size").attrib.pop("nkey", None)
    tree.write(robot_xml, encoding="utf-8")

    start_xyz = [.012, -.034, .6]
    start_quat = [np.cos(.15), 0, -np.sin(.15), 0]
    wheel_angles = [.27, -.41, .54, -.62]
    columns = dict(zip(script["BASE_FIELDS"], np.array([
        [*start_xyz, *start_quat], [3., 4., 5., 1., 0., 0., 0.],
    ]).T))
    for name, angle in zip(script["WHEEL_INITIAL_FIELDS"], wheel_angles):
        columns[name] = [angle, angle]
    for joint in script["JOINTS"]:
        start = stand[original.joint(joint).qposadr[0]] + .03
        columns[f"{joint}_q_ref"] = [start, start + .02]
        columns[f"{joint}_qd_ref"] = [0., 0.]
        columns[f"{joint}_qdd_ref"] = [0., 0.]
    columns["time"] = [0., .1]
    reference = tmp_path / "two_samples.csv"

    def write_reference():
        headers = list(reversed(columns))
        np.savetxt(reference, np.column_stack([columns[name] for name in headers]),
                   delimiter=",", header=",".join(headers), comments="")

    write_reference()
    motion = script["read_reference"](reference, require_base=True)
    for wheel_mode in ("passive", "locked"):
        model = script["load_scene"](scene, wheel_mode)
        assert model.nkey == 0 and model.nu == 12
        result, report = script["simulate_standup"](
            model, *motion, script["DEFAULT_KP"], script["DEFAULT_KD"], .02,
            mode="reference", wheel_mode=wheel_mode,
        )
        assert report["initial_state_source"] == "reference_first_row"
        assert report["reference_samples"] == 2
        assert report["reference_end"]["torso_xyz_ref_m"] == [3., 4., 5.]
        np.testing.assert_allclose([result[name][0] for name in script["BASE_FIELDS"]],
                                   [*start_xyz, *start_quat], atol=1e-12)
        assert result["torso_x_m"][-1] < .1
        for wheel, angle in zip(script["WHEELS"], wheel_angles):
            assert result[f"{wheel}_q_rad"][0] == angle
            np.testing.assert_array_equal(result[f"{wheel}_tau_applied_nm"], 0)
            np.testing.assert_array_equal(result[f"{wheel}_locked"], wheel_mode == "locked")
            if wheel_mode == "locked":
                np.testing.assert_allclose(result[f"{wheel}_q_rad"], angle, atol=1e-3)

    for field, invalid, message in (
        ("time", [0., 0.], "time must start"),
        ("fl_j1_qdd_ref", [0., .1], "zero velocity and acceleration"),
        ("fl_j1_qd_ref", [0., float("nan")], "must be finite"),
        ("torso_qw", [0., 1.], "unit wxyz"),
    ):
        original_values = columns[field]
        columns[field] = invalid
        write_reference()
        with pytest.raises(ValueError, match=message):
            script["read_reference"](reference, require_base=True)
        columns[field] = original_values


def test_replay_reads_all_coordinates_by_name_and_keeps_endpoints(tmp_path):
    replay = runpy.run_path(str(repo_root() / "scripts" / "render_galileo_standup.py"))
    legs = ("fl", "fr", "rl", "rr")
    names = [f"{leg}_j{role}" for leg in reversed(legs) for role in (4, 3, 2, 1)]
    bodies = "".join(f'<body><joint name="{name}"/><geom size=".01"/></body>' for name in names)
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="torso_link"><freejoint name="torso_link_freejoint"/>'
        f'<geom size=".1"/>{bodies}</body></worldbody></mujoco>'
    )
    time = np.array([0, .002, .004, .006, .008, .009])
    expected_pose = np.arange(len(time) * model.nq).reshape(-1, model.nq) / 10
    quaternion = expected_pose[:, 3:7]
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    expected_torque = np.arange(len(time) * 12).reshape(-1, 4, 3) / 10
    fields = {"time": time}
    for i, name in enumerate(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")):
        fields[f"torso_{name}"] = expected_pose[:, i]
    for name in names:
        fields[f"{name}_q_rad"] = expected_pose[:, model.joint(name).qposadr[0]]
    for i, leg in enumerate(legs):
        for role in range(1, 4):
            fields[f"{leg}_j{role}_tau_applied_nm"] = expected_torque[:, i, role - 1]
            fields[f"{leg}_j{role}_tau_pd_nm"] = -1 - expected_torque[:, i, role - 1]

    log = tmp_path / "standup_dynamics.csv"
    headers = list(reversed(fields))
    np.savetxt(log, np.column_stack([fields[name] for name in headers]),
               delimiter=",", header=",".join(headers), comments="")
    actual_time, pose, torque = replay["read_dynamics"](model, log)
    np.testing.assert_array_equal(actual_time, time)
    np.testing.assert_array_equal(pose, expected_pose)
    np.testing.assert_array_equal(torque, expected_torque)
    np.testing.assert_array_equal(replay["video_indices"](actual_time, 250), [0, 2, 4, 5])
