"""One port serving the editor page (from `static/`) and its websocket state channel.

The page computes nothing: it sends edits and receives the whole re-solved
state, so the fitted trends are solved in one place.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import mimetypes
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import websockets
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from draft.paths import repo_root
_REPO_ROOT = repo_root()
from draft.trends import motor_solve
from draft.editor.core.schema import ParamKind
from draft.editor.core.session import (
    EditorSession, FeasibilitySummary, build_robot, publish_build, read_selection, write_selection,
)
from draft.editor.core import fits, poses
from draft.editor.shared import discover_robot_types
from draft.editor.viewer import Viewer3D


_STATIC = Path(__file__).parent / "static"
_LOG = logging.getLogger(__name__)

#: Seconds of quiet after an edit before the model is rebuilt.
REGEN_DEBOUNCE = 0.6

#: Points along the speed axis of the torque–speed plot.
_PLOT_SAMPLES = 72
_POSE_ACTIONS = frozenset({
    "set_joint", "set_torso_pitch", "reset_pitch", "set_base_z", "set_preview_velocity", "stop_preview",
    "save_pose", "load_pose", "reset_pose", "simulate", "set_top_payload",
})


def _finite(x) -> float | None:
    """JSON has no NaN. A gap in a curve is `null`, which the client skips."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class WebEditor:
    """The design being edited, as seen by any number of browser tabs.

    One :class:`~draft.editor.core.session.EditorSession` per robot type, kept
    so switching types does not lose edits.
    """

    def __init__(self, viewer: Viewer3D, repo_root: Path = _REPO_ROOT, *,
                 generated_base: Path | None = None) -> None:
        self.repo_root = repo_root
        self.viewer = viewer
        self.generated_base = generated_base if generated_base is not None else repo_root / "generated"
        self._last_robot, self._last_folders = read_selection(self.generated_base)

        self.configs = discover_robot_types(repo_root)
        if not self.configs:
            raise RuntimeError(f"No robots found under {repo_root}/src/draft/robots")
        self._sessions: dict[str, EditorSession] = {}
        self.robot = self._last_robot if self._last_robot in self.configs else sorted(self.configs)[0]
        self.status = {"text": "Ready.", "kind": "info"}
        self.report: dict | None = None

        self._clients: set[ServerConnection] = set()
        self._regen_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._loaded_mjcf: Path | None = None
        self._pose_revision = 0
        self._building = False

    # ── sessions ──────────────────────────────────────────────────────────────

    @property
    def session(self) -> EditorSession:
        if self.robot not in self._sessions:
            s = EditorSession(self.configs[self.robot], self.generated_base)
            remembered = self._last_folders.get(self.robot)
            folder = s.folders.dirs.get(remembered)
            if folder is not None and s.folders.mjcf(folder) is not None:
                s.folders.select(remembered)
            s.load_selected_folder()
            self._sessions[self.robot] = s
        return self._sessions[self.robot]

    # ── state → JSON ──────────────────────────────────────────────────────────

    def _param_json(self, spec) -> dict:
        s = self.session
        value = s.get(spec.key, spec.default)
        out: dict[str, Any] = {
            "key": spec.key,
            "kind": spec.kind.value,
            "owner": spec.owner.value,
            "hint": spec.hint,
            "value": value,
            "default": spec.default,
            "changed": _changed(value, spec.default),
        }
        if spec.kind is ParamKind.MOTOR_CLASS:
            out["options"] = list(s.schema.motor_classes)
        return out

    def _motors_json(self) -> dict:
        s = self.session
        try:
            designs = s.motors.designs()
        except Exception as exc:
            return {"error": str(exc), "classes": [], "plot": None}

        classes = []
        for d in designs:
            dens = d.densities()
            td, pd = dens["torque_density"], dens["power_density"]
            stated = s.motors.collect()
            classes.append({
                "cls": d.cls,
                "mode": d.point.mode,
                # Mode-stated inputs plus those no mode derives (aspect ratio).
                "active": ([] if d.fixed_spec else list(motor_solve.MODE_INPUTS[d.point.mode]
                               + motor_solve.FREE_INPUTS)),
                "fixed_spec": d.fixed_spec,
                "catalog_name": d.sized['anchor'],
                "tau": _finite(d.point.tau),
                "omega": _finite(d.point.omega),
                "gear": _finite(d.point.gear),
                "power": _finite(d.point.power),
                "gear_source": d.point.gear_source,
                "friction": stated.get(f"{d.cls}_motor_friction", 0.0),
                "damping": stated.get(f"{d.cls}_motor_damping", 0.0),
                "mass": _finite(d.mass),
                "r": _finite(d.sized["r"]),
                "L": _finite(d.sized["L"]),
                "aspect": _finite(d.sized["aspect"]),
                "volume": _finite(d.sized["volume"]),
                "armature": _finite(d.sized["armature"]),
                "category": dens["category"],
                "torque_density": _finite(td["value"]),
                "torque_status": td["status"],
                "torque_p90": _finite(td["p90"]),
                "torque_max": _finite(td["max"]),
                "power_density": _finite(pd["value"]),
                "power_status": pd["status"],
                "power_p90": _finite(pd["p90"]),
                "power_max": _finite(pd["max"]),
                "tau_ceiling": _finite(d.ceilings()["tau_max"]),
                "warnings": list(d.warnings),
                "errors": list(d.errors),
            })

        omegas = list(motor_solve.speed_axis(designs, n=_PLOT_SAMPLES))
        plot = {
            "omegas": [_finite(o) for o in omegas],
            "series": [{
                "cls": d.cls,
                "envelope": [_finite(v) for v in motor_solve.envelope_curve(d.point, omegas)],
                "frontier": [_finite(v) for v in motor_solve.frontier_curve(d, omegas)],
            } for d in designs],
        }
        return {
            "classes": classes,
            "plot": plot,
            "modes": [{"key": m, "label": motor_solve.MODE_LABELS[m]} for m in motor_solve.MODES],
            "total_mass": sum(d.mass for d in designs),
            "allow_hypothetical": s.allow_hypothetical,
        }

    def _densities_json(self) -> dict:
        s = self.session
        band = s.schema.link_density_band(s.values)
        return {
            "derived": s.schema.law_owned_densities,
            "band": ({"lo": band[0], "hi": band[1],
                      "value": s.get("link_rho"),
                      "population": s.values.get("mass_composition_reference")}
                     if band is not None and "link_rho" in s.values else None),
        }

    def state(self) -> dict:
        base = {
            "type": "state",
            "robots": sorted(self.configs),
            "robot": self.robot,
            "viser_url": f"http://localhost:{self.viewer.port}/?hideViserLogo",
            "status": self.status,
            "unsupported": None,
        }
        # A robot that fails to load (e.g. missing trend data) is reported on
        # the page; the other robots keep working.
        try:
            s = self.session
        except Exception as exc:
            base["unsupported"] = (f"{self.robot} could not be loaded — "
                                   f"{type(exc).__name__}: {exc}")
            return base
        # One solve feeds both the actuator table and the trend panels.
        motors = self._motors_json()
        model = self.viewer.model_info()
        folder = self._loaded_folder()
        saved, pose_error = [], None
        if folder is not None:
            try:
                saved = sorted(poses.read(folder), key=str.casefold)
            except ValueError as exc:
                pose_error = str(exc)
        payload = None
        if folder is not None and "payload_mass_kg" in s.schema.specs:
            payload = {"mass_kg": model["payload_mass"], "pending": self._regen_task is not None}
        base.update({
            "folders": s.folders.names,
            "folder": s.folders.selected,
            "groups": [{"title": g, "params": [self._param_json(sp) for sp in specs]}
                       for g, specs in s.schema.groups().items()
                       if g not in ("Actuator Design", "Density (kg/m³)")],
            "densityGroup": [self._param_json(sp)
                             for sp in s.schema.of_kind(ParamKind.DENSITY) if sp.editable],
            "motors": motors,
            # The static catalogue and curves are sent once, on connect.
            "design_fits": fits.design_points(motors),
            "densities": self._densities_json(),
            **self._pose_state(),
            "has_standing_pose": "standing" in model["keyframes"],
            "keyframes": model["keyframes"],
            "sensors": model["sensors"],
            "saved_poses": saved,
            "pose_file_error": pose_error,
            "can_save_pose": bool(folder is not None and model["can_save_pose"] and not pose_error),
            "top_payload": payload,
            "building": self._building,
            "preset": self.configs[self.robot].preset_name,
            "report": self.report,
        })
        return base

    # ── broadcast ─────────────────────────────────────────────────────────────

    def _safe_state(self) -> dict:
        """`state()`, but a failure becomes an error message, not a dropped connection."""
        try:
            return self.state()
        except Exception as exc:
            return {"type": "state", "robots": sorted(self.configs), "robot": self.robot,
            "viser_url": f"http://localhost:{self.viewer.port}/?hideViserLogo",
                    "status": {"text": f"{type(exc).__name__}: {exc}", "kind": "error"},
                    "unsupported": f"The editor could not describe this robot — {exc}"}

    async def broadcast(self) -> None:
        if not self._clients:
            return
        await self._broadcast_data(self._safe_state())

    async def _broadcast_data(self, data: dict) -> None:
        payload = json.dumps(data)
        await asyncio.gather(*(c.send(payload) for c in list(self._clients)),
                             return_exceptions=True)

    def _set_status(self, text: str, kind: str = "info") -> None:
        self.status = {"text": text, "kind": kind}

    # ── actions ───────────────────────────────────────────────────────────────

    async def handle(self, msg: dict) -> None:
        if msg.get("type") == "get_pose":
            await self._broadcast_data({"type": "pose", **self._pose_state()})
            return
        # Serialize selections and all writes alongside the debounced generator.
        async with self._lock:
            await self._handle(msg)

    async def _handle(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind in _POSE_ACTIONS and msg.get("pose_revision", self._pose_revision) != self._pose_revision:
            if kind == "set_top_payload":
                await self.broadcast()  # release the switch in a stale tab
            return  # a drag or action queued against a pose that has been replaced

        if kind == "hello":
            pass

        elif kind == "select_robot":
            if msg["robot"] in self.configs:
                self.robot = msg["robot"]
                self._cancel_regen()
                self.report = None
                self._set_status(f"{self.robot} selected.")
                self._refresh_selection()
                self._show_selected()

        elif kind == "select_folder":
            self._cancel_regen()
            self._select_folder(msg["folder"])
            self.report = None
            self._set_status(f"Selected {self.session.folders.selected}.")
            self._show_selected(recover=False)

        elif kind == "refresh_folders":
            if self._refresh_selection() or (
                    self._loaded_mjcf is not None and self.session.folders.mjcf() is None):
                self._cancel_regen()
                self._show_selected()

        elif kind == "patch":
            self.session.set(msg["key"], msg["value"])
            self._schedule_regen()

        elif kind == "motor_patch":
            cls, field = msg["cls"], msg["field"]
            value = msg["value"] if field == "mode" else float(msg["value"])
            self.session.motors.set({f"{cls}_motor_{field}": value})
            self._schedule_regen()

        elif kind == "new_from_defaults":
            self._cancel_regen()
            s = self.session
            s.folders.new_folder()
            s.reset_to_defaults()
            self._set_status(f"New {self.robot} from defaults — generating…")
            await self._generate()
            return

        elif kind == "reset_defaults":
            self.session.reset_to_defaults()
            self._set_status("Reset to the robot's shipped parameters.")
            self._schedule_regen()

        elif kind == "generate":
            self._cancel_regen()
            await self._generate()
            return

        elif kind == "save_as":
            name = str(msg.get("name") or "").strip()
            if not name:
                self._set_status("Saving needs a name.", "error")
            else:
                self._cancel_regen()
                await self._generate(save_as=name)
                return

        elif kind == "set_joint":
            # No broadcast: a drag sends one per frame.
            self.viewer.set_joint(int(msg["qadr"]), float(msg["value"]))
            return

        elif kind == "set_torso_pitch":
            value = _finite(msg.get("degrees"))
            if value is None:
                raise ValueError("Enter a finite Torso Pitch angle in degrees.")
            self.viewer.set_torso_pitch(value)
            return

        elif kind == "reset_pitch":
            self.viewer.set_torso_pitch(0.0)
            self._pose_revision += 1

        elif kind == "set_base_z":
            value = _finite(msg.get("z_m"))
            if value is None:
                raise ValueError("Enter a finite Base Z height.")
            self.viewer.set_base_z(value)
            return

        elif kind == "save_pose":
            folder = self._require_loaded_folder()
            name = str(msg.get("name") or "").strip()
            poses.save(folder, name, self.viewer.capture_pose(), overwrite=msg.get("overwrite") is True)
            self._set_status(f"Saved pose: {name}", "ok")

        elif kind == "load_pose":
            name = str(msg.get("name") or "")
            if msg.get("source") == "keyframe":
                self.viewer.load_pose(keyframe=name)
            elif msg.get("source") == "saved":
                stored = poses.read(self._require_loaded_folder())
                if name not in stored:
                    raise ValueError(f'Unknown saved pose "{name}".')
                self.viewer.load_pose(pose=stored[name])
            else:
                raise ValueError("Select a saved pose or keyframe.")
            self._pose_revision += 1
            self._set_status(f"Loaded pose: {name}", "ok")

        elif kind == "set_top_payload":
            if not isinstance(msg.get("enabled"), bool):
                raise ValueError("Top Payload expects an on/off value.")
            await self._set_top_payload(msg["enabled"])
            return

        elif kind == "set_preview_velocity":
            self.viewer.set_preview_velocity(str(msg['joint']), float(msg['velocity']))

        elif kind == "stop_preview":
            self.viewer.stop_preview()

        elif kind == "simulate":
            self.viewer.set_simulate(bool(msg.get("on")))
            self._pose_revision += 1
            self._set_status("Simulating." if self.viewer.simulate
                             else "Physics stopped; pose reset.")

        elif kind == "reset_pose":
            self.viewer.reset_pose(zero=bool(msg.get("zero", False)))
            self._pose_revision += 1
            self._set_status("Pose reset.")

        elif kind == "view":
            self._show_selected()

        await self.broadcast()

    def _pose_state(self) -> dict:
        return {**self.viewer.pose_state(), "pose_revision": self._pose_revision}

    def _loaded_folder(self) -> Path | None:
        mjcf = self.session.folders.mjcf()
        if mjcf is not None and mjcf.resolve() == self._loaded_mjcf:
            return self._loaded_mjcf.parent
        return None

    def _require_loaded_folder(self) -> Path:
        folder = self._loaded_folder()
        if folder is None:
            raise ValueError("Load the selected design before using this action.")
        return folder

    def _mark_loaded(self, mjcf: Path) -> None:
        self._loaded_mjcf = mjcf.resolve()
        self._pose_revision += 1
        folder = mjcf.parent.name
        self.viewer.set_status(f"Viewing: **{folder}**")
        if self._last_robot == self.robot and self._last_folders.get(self.robot) == folder:
            return
        folders = {**self._last_folders, self.robot: folder}
        try:
            write_selection(self.generated_base, self.robot, folders)
        except OSError as exc:
            _LOG.warning("Could not save editor folder selection: %s", exc)
        else:
            self._last_robot = self.robot
            self._last_folders = folders

    def _clear_model(self) -> None:
        self._loaded_mjcf = None
        self._pose_revision += 1
        self.viewer.clear_model()

    def _select_folder(self, name: str) -> None:
        s = self.session
        s.folders.select(name)
        s.reset_to_defaults()
        s.load_selected_folder()

    def _refresh_selection(self) -> bool:
        folders = self.session.folders
        before = folders.selected
        folders.refresh()
        if folders.selected == before:
            return False
        self._select_folder(folders.selected)
        return True

    def _show_selected(self, *, recover: bool = True) -> None:
        try:
            folders = self.session.folders
        except Exception:
            self._clear_model()
            return  # state() reports why the robot could not be described
        names = [folders.selected]
        if recover:
            names.extend(name for name in folders.model_names() if name != folders.selected)
        failed = None
        for name in names:
            directory = folders.dirs.get(name)
            mjcf = folders.mjcf(directory) if directory is not None else None
            if mjcf is None:
                continue
            if not self.viewer.load_model(mjcf):
                failed = name
                continue
            if name != folders.selected:
                self._select_folder(name)
            self._set_status(f"Loaded {name}.", "ok")
            self._mark_loaded(mjcf)
            self._set_report(FeasibilitySummary.read(mjcf.parent))
            return
        self._clear_model()
        self._set_report(None)
        if recover and folders.selected_dir is not None:
            self._select_folder("(none)")
        if failed is not None:
            self._set_status(f"Could not load the model in {failed}.", "error")
        elif recover:
            self._set_status(f"No generated {self.robot} designs to load.")

    # ── generation ────────────────────────────────────────────────────────────

    def _cancel_regen(self) -> None:
        if self._regen_task is not None and not self._regen_task.done():
            self._regen_task.cancel()
        self._regen_task = None

    def _schedule_regen(self) -> None:
        self._cancel_regen()
        self._set_status("Parameters changed — regenerating…")
        self._regen_task = asyncio.create_task(self._debounced())

    async def _debounced(self) -> None:
        try:
            await asyncio.sleep(REGEN_DEBOUNCE)
            async with self._lock:
                # Cancel a waiting timer only. A running build owns its files
                # until the worker has actually finished.
                self._regen_task = None
                await self._generate()
        except asyncio.CancelledError:
            return

    def _set_report(self, report: FeasibilitySummary | None) -> None:
        self.report = ({
            "total_mass_kg": report.total_mass_kg, "mass_kg": report.mass_kg,
            "checks": report.checks, "warnings": report.warnings,
        } if report is not None else None)

    async def _generate(self, *, save_as: str | None = None) -> None:
        """Build the current design under the editor's lock."""
        s = self.session
        self._building = True
        self._set_status(f"Saving {save_as}…" if save_as else f"Generating {self.robot}…", "busy")
        try:
            await self.broadcast()
            result = await (asyncio.to_thread(s.generate) if save_as is None
                            else asyncio.to_thread(s.build_named_design, save_as))
            if not result.ok:
                self.report = {"refused": str(result.error)}
                if self._loaded_folder() is None:
                    self._clear_model()
                self._set_status(f"Generation failed: {result.error}", "error")
            elif not self.viewer.load_model(result.mjcf_path):
                self._clear_model()
                self._set_status(f"Could not load the model in {result.output_dir.name}.", "error")
            else:
                self._mark_loaded(result.mjcf_path)
                self._set_report(result.report)
                action = "Saved" if save_as else "Generated"
                self._set_status(f"{action} {result.output_dir.name}.", "ok")
        finally:
            self._building = False
            await self.broadcast()

    async def _set_top_payload(self, enabled: bool) -> None:
        if self.viewer.simulate:
            raise ValueError("Stop physics before changing the top payload.")
        if self._regen_task is not None:
            raise ValueError("Wait for the current parameter update before changing the top payload.")
        s, folder = self.session, self._require_loaded_folder()
        mass = self.viewer.model_info()["payload_mass"]
        if enabled == (mass > 0):
            await self.broadcast()
            return
        params = s.payload_params(enabled=enabled, current_mass=mass)
        pose = self.viewer.capture_pose()
        target = params["payload_mass_kg"]
        self._building = True
        self._set_status("Updating top payload…", "busy")
        try:
            await self.broadcast()
            # The candidate lives inside this design so it is not a selectable
            # design of its own. The active files are replaced only after checks.
            with TemporaryDirectory(prefix=".payload-", dir=folder) as temporary:
                staged = Path(temporary) / "model"
                result = await asyncio.to_thread(build_robot, s.config, params, staged)
                if not result.ok:
                    raise ValueError(result.error)
                candidate = await asyncio.to_thread(self.viewer.prepare_model, result.mjcf_path, pose=pose)
                self.viewer.check_payload_candidate(candidate[0], target)
                with publish_build(staged, folder):
                    self.viewer.install_model(*candidate)
            s.accept_payload(params)
            self._mark_loaded(folder / s.config.mjcf_filename)
            self._set_report(result.report)
            self._set_status(f"Top payload on ({target:g} kg)." if enabled else "Top payload off.", "ok")
        except (ValueError, OSError, RuntimeError) as exc:
            self._set_status(f"Top payload could not be changed: {exc}", "error")
        finally:
            self._building = False
            await self.broadcast()

    # ── serving ───────────────────────────────────────────────────────────────

    async def _connection(self, ws: ServerConnection) -> None:
        self._clients.add(ws)
        try:
            first = self._safe_state()
            try:
                first["fits"] = fits.catalogue()
            except Exception as exc:
                first["fits"] = {"error": f"{type(exc).__name__}: {exc}"}
            await ws.send(json.dumps(first))
            async for raw in ws:
                try:
                    await self.handle(json.loads(raw))
                except Exception as exc:          # one bad message must not
                    self._set_status(f"{type(exc).__name__}: {exc}", "error")
                    await self.broadcast()        # stop the editor
        except websockets.ConnectionClosed:
            pass
        finally:
            self._clients.discard(ws)

    @staticmethod
    def _static(_conn: ServerConnection, request) -> Response | None:
        """Answer a plain GET from `static/`; let an upgrade through to the socket."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path = request.path.split("?")[0]
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (_STATIC / name).resolve()
        if not target.is_file() or _STATIC.resolve() not in target.parents:
            return Response(404, "Not Found", Headers({"Content-Length": "0"}), b"")
        body = target.read_bytes()
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return Response(200, "OK", Headers({
            "Content-Type": ctype,
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
        }), body)

    async def serve(self, port: int = 8081, tries: int = 16) -> None:
        for attempt in range(tries):
            try:
                await self._serve_on(port + attempt)
                return
            except OSError as exc:
                if exc.errno not in (48, 98) or attempt == tries - 1:  # EADDRINUSE
                    raise
                print(f"[web] port {port + attempt} in use, trying {port + attempt + 1}",
                      flush=True)

    async def _serve_on(self, port: int) -> None:
        async with serve(self._connection, "localhost", port,
                         process_request=self._static) as server:
            actual = next(iter(server.sockets)).getsockname()[1]
            print(f"[draft] editor    http://localhost:{actual}   <- open this",
                  flush=True)
            print(f"[draft] 3D scene  http://localhost:{self.viewer.port}   "
                  "(embedded in the page)", flush=True)
            await asyncio.get_running_loop().create_future()   # run forever


def _changed(value, default) -> bool:
    """Is this value different from what the robot ships with?"""
    if isinstance(value, float) and isinstance(default, (int, float)):
        return abs(value - float(default)) > 1e-12
    return value != default
