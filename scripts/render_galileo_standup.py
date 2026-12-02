#!/usr/bin/env python
"""Replay a Galileo X dynamics log as a synchronized robot and torque video."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import webbrowser
from pathlib import Path

import mujoco
import numpy as np

from draft.paths import evaluation_dir, repo_root


LEGS = ("fl", "fr", "rl", "rr")
JOINTS = tuple(f"{leg}_j{role}" for leg in LEGS for role in (1, 2, 3, 4))
DRIVES = tuple(f"{leg}_j{role}" for leg in LEGS for role in (1, 2, 3))
TORSO_COLUMNS = tuple(f"torso_{name}" for name in ("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"))
WIDTH, HEIGHT, SCENE_HEIGHT = 1280, 960, 608
VIDEO = "standup_replay.mp4"
PLAYER = "standup_replay.html"


def read_dynamics(model: mujoco.MjModel, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover every logged qpos in the compiled model's coordinate order."""
    if model.nq != 23:
        raise ValueError(f"Expected 23 generalized positions, got {model.nq}")
    base = model.joint("torso_link_freejoint").id
    hinges = np.array([model.joint(name).id for name in JOINTS])
    if (model.jnt_type[base] != mujoco.mjtJoint.mjJNT_FREE
            or np.any(model.jnt_type[hinges] != mujoco.mjtJoint.mjJNT_HINGE)):
        raise ValueError("Expected a free torso and sixteen J1–J4 hinge joints")
    base_adr = model.jnt_qposadr[base]
    addresses = np.r_[np.arange(base_adr, base_adr + 7), model.jnt_qposadr[hinges]]
    if not np.array_equal(np.sort(addresses), np.arange(model.nq)):
        raise ValueError("Named torso and leg coordinates do not cover the model's qpos")

    fields = ("time", *TORSO_COLUMNS, *(f"{joint}_q_rad" for joint in JOINTS),
              *(f"{joint}_tau_applied_nm" for joint in DRIVES))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError("Dynamics CSV contains duplicate column names")
        missing = sorted(set(fields) - set(headers))
        if missing:
            raise ValueError(f"Missing dynamics CSV columns: {', '.join(missing)}")
        try:
            table = np.array([[float(row[field]) for field in fields] for row in reader])
        except (TypeError, ValueError) as exc:
            raise ValueError("Dynamics CSV contains an invalid pose or applied torque value") from exc
    if len(table) < 2 or not np.isfinite(table).all() or np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError("Expected two or more finite dynamics samples with increasing time")
    qpos = np.empty((len(table), model.nq))
    qpos[:, addresses] = table[:, 1:1 + model.nq]
    quaternion = qpos[:, base_adr + 3:base_adr + 7]
    if not np.allclose(np.linalg.norm(quaternion, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Torso orientation must contain unit quaternions in wxyz order")
    torques = table[:, 1 + model.nq:].reshape(len(table), len(LEGS), 3)
    return table[:, 0], qpos, torques


def video_indices(time: np.ndarray, fps: int) -> np.ndarray:
    """Select the nearest logged sample for each video tick, including both endpoints."""
    intervals = max(1, math.ceil((time[-1] - time[0]) * fps - 1e-9))
    ticks = np.minimum(time[0] + np.arange(intervals + 1) / fps, time[-1])
    after = np.clip(np.searchsorted(time, ticks), 1, len(time) - 1)
    before = after - 1
    return np.where(ticks - time[before] <= time[after] - ticks, before, after)


def frame_camera(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> mujoco.MjvCamera:
    """Fit a fixed orthographic camera to the moving robot across the replay."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 130, -23
    azimuth, elevation = np.deg2rad([camera.azimuth, camera.elevation])
    forward = np.array([np.cos(azimuth) * np.cos(elevation),
                        np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
    right = np.array([np.sin(azimuth), -np.cos(azimuth), 0])
    view = np.stack((right, np.cross(right, forward), forward))
    torso = model.body("torso_link").id
    geoms = model.body_rootid[model.geom_bodyid] == torso
    local_center, half_size = np.split(model.geom_aabb[geoms], 2, axis=1)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        rotation = view @ data.geom_xmat[geoms].reshape(-1, 3, 3)
        center = data.geom_xpos[geoms] @ view.T + (rotation @ local_center[..., None])[..., 0]
        extent = (np.abs(rotation) @ half_size[..., None])[..., 0]
        lo = np.minimum(lo, np.min(center - extent, axis=0))
        hi = np.maximum(hi, np.max(center + extent, axis=0))
    span = hi - lo
    camera.lookat[:] = ((lo + hi) / 2) @ view
    camera.distance = 2.5 * float(np.max(span))
    model.vis.global_.orthographic = 1
    model.vis.global_.fovy = 1.14 * max(span[1], span[0] * SCENE_HEIGHT / WIDTH)
    return camera


def render_video(path: Path, model: mujoco.MjModel, time: np.ndarray, qpos: np.ndarray,
                 torque: np.ndarray, frames: np.ndarray, fps: int, ffmpeg: str) -> None:
    from matplotlib import rc_context
    from matplotlib.animation import FFMpegWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    fig = Figure(figsize=(WIDTH / dpi, HEIGHT / dpi), dpi=dpi, facecolor="#f4f6f9")
    FigureCanvasAgg(fig)
    scene_ax = fig.add_axes((0, 1 - SCENE_HEIGHT / HEIGHT, 1, SCENE_HEIGHT / HEIGHT))
    scene_ax.set_axis_off()
    scene_image = scene_ax.imshow(np.zeros((SCENE_HEIGHT, WIDTH, 3), dtype=np.uint8))
    panels = fig.add_gridspec(1, 3, left=.06, right=.97, bottom=.078, top=.273, wspace=.34)
    colors = ("#087e80", "#4dc2aa", "#484198", "#e27b42")
    styles = ("-", "--", "-", "--")
    curves, cursors = [], []
    for role in range(3):
        ax = fig.add_subplot(panels[role])
        ax.plot(time, torque[:, :, role], color="#d5dce5", linewidth=1.1)
        lines = [ax.plot([], [], color=color, linestyle=style, linewidth=2, label=leg.upper())[0]
                 for leg, color, style in zip(LEGS, colors, styles)]
        curves.append(lines)
        cursors.append(ax.axvline(time[0], color="#526279", linewidth=1.1, linestyle=":"))
        ax.set(title=f"J{role + 1} (N·m)", xlabel="Time (s)", xlim=(time[0], time[-1]))
        ax.margins(y=.12)
        ax.grid(axis="y", color="#e3e8ee", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(curves[0], [leg.upper() for leg in LEGS], ncols=len(LEGS),
               loc="center", bbox_to_anchor=(.51, .329), frameon=False)
    fig.text(.052, .329, "APPLIED JOINT TORQUE", va="center", color="#1e3046", weight="semibold")
    clock = fig.text(.966, .329, "", ha="right", va="center", family="monospace",
                     fontsize=14, color="#1e3046")

    data = mujoco.MjData(model)
    camera = frame_camera(model, data, qpos)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, SCENE_HEIGHT)
    model.vis.headlight.ambient[:] = [.45] * 3
    model.vis.headlight.diffuse[:] = [.8] * 3
    writer = FFMpegWriter(fps=fps, codec="libx264", metadata={"title": "Galileo X stand-up replay"},
                         extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                     "-preset", "fast", "-crf", "18"])
    with rc_context({"animation.ffmpeg_path": ffmpeg}), \
            mujoco.Renderer(model, height=SCENE_HEIGHT, width=WIDTH) as renderer, \
            writer.saving(fig, str(path), dpi=dpi):
        for index in frames:
            instant = time[index]
            data.time = instant
            data.qpos[:] = qpos[index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            scene_image.set_data(renderer.render())
            for role, cursor in enumerate(cursors):
                cursor.set_xdata([instant, instant])
                for leg, line in enumerate(curves[role]):
                    line.set_data(time[:index + 1], torque[:index + 1, leg, role])
            clock.set_text(f"{instant:0.3f} s")
            writer.grab_frame()


def get_ffmpeg(explicit: Path | None) -> str:
    if explicit is not None:
        if not explicit.is_file():
            raise ValueError(f"FFmpeg executable does not exist: {explicit}")
        return str(explicit.resolve())
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Provide --ffmpeg, put FFmpeg on PATH, or install imageio-ffmpeg") from exc


def write_player(path: Path) -> None:
    path.write_text(f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Galileo X 起立回放</title>
<style>
html, body {{ margin: 0; background: #15202d; min-height: 100%; }}
main {{ min-height: 100vh; display: grid; place-items: center; }}
video {{ display: block; max-width: 100%; max-height: 100vh; width: min(100%, 1280px); }}
</style>
<main>
  <video controls playsinline preload="metadata" aria-label="Galileo X 起立和关节力矩同步回放">
    <source src="{VIDEO}" type="video/mp4">
    <a href="{VIDEO}">打开起立回放视频</a>
  </video>
</main>
</html>
""", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Draft scene.xml or its generated directory")
    parser.add_argument("dynamics", type=Path, help="standup_dynamics.csv from the simulation")
    parser.add_argument("--output-dir", type=Path, help="new directory for the MP4 and player")
    parser.add_argument("--fps", type=int, default=60, help="video frame rate (default: 60)")
    parser.add_argument("--ffmpeg", type=Path, help="path to the FFmpeg executable")
    parser.add_argument("--play", action="store_true", help="open the finished player in a browser")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")

    scene = args.scene / "scene.xml" if args.scene.is_dir() else args.scene
    run_dir = args.dynamics.resolve().parent
    design_dir = scene.resolve().parent
    if run_dir.is_relative_to(design_dir) or run_dir.is_relative_to(repo_root() / "generated"):
        run_dir = evaluation_dir("galileo_x", design_dir) / "standup" / run_dir.name
    output = (args.output_dir or run_dir / "replay").resolve()
    video, player = output / VIDEO, output / PLAYER
    try:
        ffmpeg = get_ffmpeg(args.ffmpeg)
        model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
        time, qpos, torque = read_dynamics(model, args.dynamics)
        frames = video_indices(time, args.fps)
        output.mkdir(parents=True)
        print(f"Restored {len(time)} logged poses; rendering {len(frames)} frames at {args.fps} fps",
              flush=True)
        try:
            render_video(video, model, time, qpos, torque, frames, args.fps, ffmpeg)
            write_player(player)
        except (Exception, KeyboardInterrupt):
            video.unlink(missing_ok=True)
            player.unlink(missing_ok=True)
            output.rmdir()
            raise
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"ERROR {exc}\n")
    print(f"Video: {video}\nPlayer: {player}")
    if args.play:
        webbrowser.open(player.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
