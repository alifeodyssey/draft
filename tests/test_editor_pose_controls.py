"""Integration coverage for the editor's free base, pose files and payload switch."""

import asyncio
import json
import math
import os
import threading
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


@pytest.fixture
def editor(tmp_path, monkeypatch):
    pytest.importorskip("viser")
    pytest.importorskip("mjviser")
    pytest.importorskip("websockets")
    from draft.editor import viewer as viewer_module
    from draft.editor.web.server import WebEditor
    from draft.paths import repo_root

    scene = SimpleNamespace(update_from_mjdata=lambda data: None)
    monkeypatch.setattr(viewer_module, "ViserMujocoScene", lambda *a, **kw: scene)
    viewer = viewer_module.Viewer3D.__new__(viewer_module.Viewer3D)
    viewer.server = SimpleNamespace(scene=SimpleNamespace(reset=lambda: None))
    viewer.port = 0
    viewer._scene_lock = threading.Lock()
    viewer._simulate = False
    viewer._mj_model = viewer._mj_data = viewer._scene = None
    viewer._scan_joints()

    editor = WebEditor(viewer, repo_root(), generated_base=tmp_path)
    editor.robot = "galileo_x"
    editor.session.set("payload_mass_kg", 37.25)
    asyncio.run(editor.handle({"type": "generate"}))
    assert editor.status["kind"] == "ok", editor.status
    return editor


def test_pitch_rotates_the_free_base_and_leaves_other_qpos_intact(editor):
    viewer = editor.viewer
    model, data = viewer._mj_model, viewer._mj_data
    base = int(model.joint("torso_link_freejoint").qposadr[0])
    knee = int(model.joint("fl_j3").qposadr[0])
    viewer.set_joint(knee, -0.7)
    data.qpos[base:base + 2] = [0.17, -0.05]
    before = data.qpos.copy()
    for angle, reported in [(89.8, 90), (-89.8, -90), (180, 180), (-180, -180), (14.25, 14.5)]:
        viewer.set_torso_pitch(angle)
        assert viewer.pose_state()["torso_pitch"]["degrees"] == pytest.approx(reported)
        pitch = math.radians(reported)
        forward = data.body("torso_link").xmat.reshape(3, 3)[:, 0]
        np.testing.assert_allclose(forward, [math.cos(pitch), 0, -math.sin(pitch)], atol=1e-12)
        np.testing.assert_array_equal(data.qpos[:base + 3], before[:base + 3])
        np.testing.assert_array_equal(data.qpos[base + 7:], before[base + 7:])
    asyncio.run(editor.handle({"type": "reset_pitch"}))
    np.testing.assert_allclose(data.qpos, before, atol=1e-12)

    data.qpos[base + 3:base + 7] *= -1
    viewer.set_torso_pitch(180)
    assert viewer.pose_state()["torso_pitch"]["degrees"] == 180

    # A loaded pose with a residual rotation keeps it through a pitch edit/reset.
    swing = [math.cos(math.pi / 12), math.sin(math.pi / 12), 0, 0]
    data.qpos[base + 3:base + 7] = swing
    viewer.set_torso_pitch(55.5)
    asyncio.run(editor.handle({"type": "reset_pitch"}))
    np.testing.assert_allclose(data.qpos[base + 3:base + 7], swing, atol=1e-12)

    with pytest.raises(ValueError, match="between"):
        viewer.set_torso_pitch(180.5)
    viewer.set_simulate(True)
    with pytest.raises(ValueError, match="Stop physics"):
        viewer.set_torso_pitch(15)


def test_saved_pose_round_trip_and_stale_edits(editor):
    viewer = editor.viewer
    folder = editor.session.folders.selected_dir
    model, data = viewer._mj_model, viewer._mj_data
    name = "起立 03"
    knee = int(model.joint("rr_j3").qposadr[0])
    wheel = int(model.joint("rr_j4").qposadr[0])
    viewer.set_torso_pitch(-24.5)
    viewer.set_joint(knee, -1.1)
    viewer.set_joint(wheel, 9 * math.pi)
    data.qpos[2] += 0.03
    saved = data.qpos.copy()

    async def exercise():
        await editor.handle({"type": "save_pose", "name": name})
        assert editor.state()["saved_poses"] == [name]
        with pytest.raises(ValueError, match="already exists"):
            await editor.handle({"type": "save_pose", "name": name})
        revision = editor.state()["pose_revision"]
        await editor.handle({"type": "select_folder", "folder": folder.name})
        await editor.handle({"type": "load_pose", "source": "keyframe", "name": "standing"})
        np.testing.assert_array_equal(viewer._mj_data.qpos, viewer._mj_model.key("standing").qpos)
        viewer.set_preview_velocity("rr_j4", 3)
        await editor.handle({"type": "load_pose", "source": "saved", "name": name})
        await editor.handle({"type": "set_joint", "pose_revision": revision, "qadr": knee, "value": 0.2})
        np.testing.assert_allclose(viewer._mj_data.qpos, saved, atol=1e-12)
        np.testing.assert_array_equal(viewer._mj_data.qvel, 0)
        assert not any(j["preview_velocity"] for j in viewer.joints())

        path = folder / "poses.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored["poses"][name]["rr_j3"]["qpos"] = [9.0]
        path.write_text(json.dumps(stored), encoding="utf-8")
        with pytest.raises(ValueError, match="rr_j3.*outside"):
            await editor.handle({"type": "load_pose", "source": "saved", "name": name})
        np.testing.assert_allclose(viewer._mj_data.qpos, saved, atol=1e-12)

    asyncio.run(exercise())


def test_payload_switch_runs_unloaded_model_and_restores_saved_mass(editor):
    viewer = editor.viewer
    loaded = viewer._mj_model
    total = mujoco.mj_getTotalmass(loaded)
    folder = editor.session.folders.selected_dir
    torso_inertia = loaded.body("torso_link").inertia.copy()
    viewer.set_torso_pitch(7.5)
    position = viewer._mj_data.qpos.copy()

    async def exercise():
        await editor.handle({"type": "save_pose", "name": "Pitch 7.5"})
        await editor.handle({"type": "set_top_payload", "enabled": False})
        assert editor.status["kind"] == "ok", editor.status
        unloaded = viewer._mj_model
        assert unloaded is not loaded
        assert mujoco.mj_name2id(unloaded, mujoco.mjtObj.mjOBJ_BODY, "top_payload") < 0
        assert mujoco.mj_getTotalmass(unloaded) == pytest.approx(total - 37.25)
        np.testing.assert_array_equal(unloaded.body("torso_link").inertia, torso_inertia)
        np.testing.assert_allclose(viewer._mj_data.qpos, position, atol=1e-12)
        assert editor.state()["saved_poses"] == ["Pitch 7.5"]
        assert editor.state()["top_payload"]["mass_kg"] == 0

        await editor.handle({"type": "simulate", "on": True})
        assert viewer.simulate and viewer._mj_model is unloaded
        mujoco.mj_step(viewer._mj_model, viewer._mj_data)
        assert viewer._mj_data.time > 0
        with pytest.raises(ValueError, match="Stop physics"):
            await editor.handle({"type": "set_top_payload", "enabled": True})
        await editor.handle({"type": "simulate", "on": False})

        # Reconstruct the editor's design session from disk with the payload off.
        editor._sessions.pop("galileo_x")
        await editor.handle({"type": "select_folder", "folder": folder.name})
        await editor.handle({"type": "set_top_payload", "enabled": True})
        assert editor.status["kind"] == "ok", editor.status
        assert editor.state()["top_payload"]["mass_kg"] == pytest.approx(37.25)
        assert mujoco.mj_getTotalmass(viewer._mj_model) == pytest.approx(total)

    asyncio.run(exercise())


def test_payload_install_failure_keeps_current_model_and_files(editor, monkeypatch):
    viewer = editor.viewer
    model = viewer._mj_model
    folder = editor.session.folders.selected_dir
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}

    def fail_install(*args):
        raise RuntimeError("viewer install failed")

    monkeypatch.setattr(viewer, "install_model", fail_install)
    asyncio.run(editor.handle({"type": "set_top_payload", "enabled": False}))
    assert editor.status["kind"] == "error"
    assert "viewer install failed" in editor.status["text"]
    assert viewer._mj_model is model
    assert editor.session.get("payload_mass_kg") == pytest.approx(37.25)
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before


def test_base_z_updates_only_height_and_survives_pose_save(editor):
    viewer = editor.viewer
    model, data = viewer._mj_model, viewer._mj_data
    addr = int(model.joint("torso_link_freejoint").qposadr[0])
    data.qpos[addr:addr + 2] = [0.03, -0.09]
    viewer.set_torso_pitch(18.5)
    viewer.set_joint(int(model.joint("fl_j2").qposadr[0]), 0.32)
    expected = data.qpos.copy()
    expected[addr + 2] = 0.325125

    async def exercise():
        await editor.handle({"type": "set_base_z", "z_m": expected[addr + 2]})
        np.testing.assert_array_equal(data.qpos, expected)
        assert data.body("torso_link").xpos[2] == pytest.approx(0.325125)
        assert editor.state()["base_z_m"] == pytest.approx(0.325125)
        await editor.handle({"type": "save_pose", "name": "Base height"})
        await editor.handle({"type": "reset_pose"})
        assert editor.state()["base_z_m"] != 0.325125
        await editor.handle({"type": "load_pose", "source": "saved", "name": "Base height"})
        np.testing.assert_allclose(data.qpos, expected, atol=1e-12)

    asyncio.run(exercise())


def test_ground_checks_torso_and_collidable_wheels(editor):
    viewer = editor.viewer
    standing_z = viewer.pose_state()["base_z_m"]
    assert not viewer.pose_state()["ground_check"]["depths_m"]
    viewer.set_base_z(standing_z - 0.001)
    check = viewer.pose_state()["ground_check"]
    assert all(depth < check["threshold_m"] for depth in check["depths_m"].values())

    viewer.set_base_z(standing_z - 0.018)
    depths = viewer.pose_state()["ground_check"]["depths_m"]
    assert depths == pytest.approx({f"{leg}_wheel": 0.018 for leg in ("fl", "fr", "rl", "rr")}, abs=2e-6)
    viewer.set_base_z(0.075)
    assert viewer.pose_state()["ground_check"]["depths_m"]["torso"] == pytest.approx(0.025, abs=2e-6)


def test_folder_recovery_is_per_robot_and_pose_libraries_are_independent(editor):
    from draft.editor.core.session import EditorSession, build_robot
    from draft.editor.web.server import WebEditor

    base = editor.generated_base
    original = editor.session.folders.selected_dir
    latest = base / "galileo_x_matlab_fixture"
    overrides = {**editor.session.collect(), "matlab_exchange_version": 1,
                 "j1_motor_inner_clearance_m": .18}
    result = build_robot(editor.configs["galileo_x"], overrides, latest)
    assert result.ok, result.error
    config = editor.configs["quadruped"]
    result = build_robot(config, EditorSession(config, base).collect(), base / "quadruped_fixture")
    assert result.ok, result.error

    async def exercise():
        editor.viewer.set_base_z(.37)
        await editor.handle({"type": "save_pose", "name": "Shared name"})
        await editor.handle({"type": "refresh_folders"})
        assert editor.session.folders.selected_dir == original
        assert editor.state()["base_z_m"] == pytest.approx(.37)
        await editor.handle({"type": "select_folder", "folder": latest.name})
        assert editor.state()["saved_poses"] == []
        assert set(editor.state()["keyframes"]) == {"standing", "crouched"}
        await editor.handle({"type": "load_pose", "source": "keyframe", "name": "crouched"})
        model = editor.viewer._mj_model
        crouched = model.key("crouched").qpos.copy()
        np.testing.assert_array_equal(editor.viewer._mj_data.qpos, crouched)
        await editor.handle({"type": "save_pose", "name": "Shared name"})
        await editor.handle({"type": "select_folder", "folder": original.name})
        await editor.handle({"type": "load_pose", "source": "saved", "name": "Shared name"})
        assert editor.state()["base_z_m"] == pytest.approx(.37)

        await editor.handle({"type": "select_robot", "robot": "quadruped"})
        restarted = WebEditor(editor.viewer, editor.repo_root, generated_base=base)
        restarted._show_selected()
        assert restarted.robot == "quadruped"
        assert restarted.session.folders.selected == "quadruped_fixture"
        await restarted.handle({"type": "select_robot", "robot": "galileo_x"})
        assert restarted.session.folders.selected_dir == original

        original.rename(base / "archived")
        (base / "archived" / "galileo_x.xml").rename(base / "archived" / "not-a-design.xml")
        corrupt = base / "galileo_x_20990101_000000"
        corrupt.mkdir()
        invalid = corrupt / "galileo_x.xml"
        invalid.write_text("<broken", encoding="utf-8")
        os.utime(invalid, (2_000_000_000, 2_000_000_000))
        startup = WebEditor(editor.viewer, editor.repo_root, generated_base=base)
        startup._show_selected()
        assert startup.session.folders.selected_dir == latest
        await startup.handle({"type": "load_pose", "source": "saved", "name": "Shared name"})
        np.testing.assert_allclose(startup.viewer._mj_data.qpos, crouched, atol=1e-12)
        assert startup.state()["folders"].count(latest.name) == 1

    asyncio.run(exercise())


def test_start_with_no_project_never_generates_until_requested(editor, tmp_path):
    from draft.editor.web.server import WebEditor

    empty = tmp_path / "new_generated_root"
    first = WebEditor(editor.viewer, editor.repo_root, generated_base=empty)
    first._show_selected()
    assert not empty.exists()
    assert first.state()["folders"] == ["(none)"]
    asyncio.run(first.handle({"type": "new_from_defaults"}))
    assert first.session.folders.mjcf().is_file()
    assert first.status["kind"] == "ok"
