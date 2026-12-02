/* The editor page renders the server's design and pose. Rebuild controls only
 * when the model or the fields they represent change.
 */
"use strict";

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
const seriesColor = (i) => css(`--series-${(i % 8) + 1}`);
const viewer = $("#viewer");
const viewerFrame = $("#viewer-frame");

let ws = null;
let state = null;
let signature = "";
const inputs = new Map();      // param key → <input|select>
let motorRows = new Map();     // class → {cells}
let chart = null;
let fitData = null;        // the catalogue + curves, sent once on connect
let fitCanvases = [];      // the four panels, rebuilt with the board
const poseRows = new Map();
let pitchFields = null;
let baseZFields = null;
let poseLibrary = null;
const panels = new Map();

/* ── connection ─────────────────────────────────────────────────────────── */

function connect() {
  ws = new WebSocket(`ws://${location.host}/`);
  ws.onopen = () => send({ type: "hello" });
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "pose") {
      if (state && msg.pose_revision === state.pose_revision) applyPose(msg);
    } else {
      onState(msg);
    }
  };
  ws.onclose = () => {
    pending.clear();
    setStatus({ text: "Disconnected — is the server still running?", kind: "error" });
    setTimeout(connect, 1500);
  };
}
const send = (msg) => ws && ws.readyState === 1 && ws.send(JSON.stringify(msg));
setInterval(() => {
  if (!document.hidden && (state?.torso_pitch || state?.joints?.some((j) => j.continuous))) {
    send({ type: "get_pose" });
  }
}, 250);

/* Coalesce drags to one message per frame. */
const pending = new Map();
let flushQueued = false;
function sendCoalesced(id, msg) {
  pending.set(id, msg);
  if (flushQueued) return;
  flushQueued = true;
  requestAnimationFrame(() => {
    flushQueued = false;
    flushEdits();
  });
}

function flushEdits() {
  for (const msg of pending.values()) send(msg);
  pending.clear();
}

function discardPoseEdits(match = () => true) {
  for (const [id, msg] of pending) {
    if ("pose_revision" in msg && match(msg)) pending.delete(id);
  }
}

function poseMessage(type, values = {}) {
  return { type, ...values, pose_revision: state.pose_revision };
}

function selectDesign(msg) {
  discardPoseEdits();
  flushEdits();
  send(msg);
}

/* ── state → screen ─────────────────────────────────────────────────────── */

function onState(s) {
  const poseChanged = state?.pose_revision !== s.pose_revision;
  if (poseChanged) discardPoseEdits();
  state = s;
  if (s.fits && !s.fits.error) fitData = s.fits;
  $("#viser").href = s.viser_url;
  renderViewer();
  renderRobots(s);
  setStatus(s.status);
  renderPayload(s);

  $("#unsupported").hidden = !s.unsupported;
  $("#board").hidden = !!s.unsupported;
  if (s.unsupported) {
    $("#unsupported").textContent = s.unsupported;
    return;
  }

  const sig = JSON.stringify([
    s.robot,
    s.groups.map((g) => [g.title, g.params.map((p) => p.key)]),
    (s.joints || []).map((j) => [j.name, j.continuous, j.lo, j.hi, j.velocity_limit]),
    !!s.simulate,
    !!s.torso_pitch,
    !!s.has_standing_pose,
    s.sensors,
    !!fitData?.points,
    s.densityGroup.map((p) => p.key),
    (s.motors.classes || []).map((c) => c.cls),
  ]);
  if (sig !== signature) {
    signature = sig;
    buildBoard(s);
  }
  applyValues(s, poseChanged);
  drawFits(s.design_fits || []);
}

function setStatus(st) {
  const n = $("#status");
  n.textContent = st.text;
  n.dataset.kind = /generating|regenerating/i.test(st.text) ? "busy" : st.kind;
}

function renderRobots(s) {
  const nav = $("#robots");
  if (nav.dataset.list !== s.robots.join(",")) {
    nav.dataset.list = s.robots.join(",");
    nav.replaceChildren(...s.robots.map((r) => {
      const b = el("button", null, r.replace(/_/g, " "));
      b.onclick = () => selectDesign({ type: "select_robot", robot: r });
      b.dataset.robot = r;
      return b;
    }));
  }
  for (const b of nav.children) b.ariaPressed = String(b.dataset.robot === s.robot);

  const sel = $("#folder");
  const opts = (s.folders || []).join("\u0000");
  if (sel.dataset.opts !== opts) {
    sel.dataset.opts = opts;
    sel.replaceChildren(...(s.folders || []).map((f) => new Option(f, f)));
  }
  if (s.folder && sel.value !== s.folder) sel.value = s.folder;
}

/* ── structure ──────────────────────────────────────────────────────────── */

function card(title, wide) {
  const node = $("#tpl-card").content.firstElementChild.cloneNode(true);
  node.querySelector("h2").textContent = title;
  if (wide) node.classList.add("wide");
  return [node, node.querySelector(".card-body")];
}

function buildBoard(s) {
  inputs.clear();
  poseRows.clear();
  panels.clear();
  motorRows = new Map();
  chart = null;
  fitCanvases = [];
  const board = $("#board");
  board.replaceChildren();
  const pose = managedPanel("pose", board);
  buildPose(s, pose);
  const simulation = managedPanel("simulation", board);
  buildSimulation(s, simulation);
  const structure = managedPanel("structure", board, true);
  const motors = managedPanel("motors", board, true);
  const material = managedPanel("material", board, true);
  const contact = managedPanel("contact", board, true);
  managedPanel("debug", board).append(reportCard());

  if (fitData?.points) motors.append(fitsCard());
  if (s.motors.classes?.length) motors.append(actuatorCard(s));
  if (s.densityGroup.length || Object.keys(s.densities.derived).length) {
    material.append(densityCard(s));
  }
  const [sensorCard, sensorBody] = card("Model sensors");
  if (s.sensors.length) {
    const list = el("ul", "sensor-list");
    for (const sensor of s.sensors) {
      list.append(el("li", null, sensor.name + " · " + sensor.size));
    }
    sensorBody.append(list);
  } else {
    sensorBody.append(el("p", "hint", "No sensors in the loaded model."));
  }
  contact.append(sensorCard);

  for (const group of s.groups) {
    const contactParams = group.params.filter((p) =>
      /(?:^|_)(sensor|contact|solref|solimp|condim|friction)(?:_|$)/i.test(p.key));
    const otherParams = group.params.filter((p) => !contactParams.includes(p));
    if (contactParams.length) {
      contact.append(groupCard({ title: "Contact parameters", params: contactParams }));
    }
    if (otherParams.length) {
      const target = group.title === "Motor Classes" ? motors
        : ["Link Lengths", "Switches"].includes(group.title) ? structure : material;
      target.append(groupCard({ ...group, params: otherParams }));
    }
  }
  applyLayout();
}

function groupCard(g) {
  const [node, body] = card(g.title, g.params.length > 10);
  for (const p of g.params) body.append(paramField(p));
  if (g.title === "Calibrated (datasets/robot_descriptions)") {
    body.append(el("p", "hint",
      "Solved by a datasets/robot_descriptions calibration stage against the measured structural " +
      "laws — re-run that stage rather than editing here."));
  }
  return node;
}

function paramField(p) {
  const wrap = el("label", "field");
  const label = el("span");
  label.append(el("i", "dot"), document.createTextNode(p.key));
  if (p.owner === "calibrated") label.append(el("i", "owner", "calibrated"));
  wrap.append(label);

  let input;
  if (p.kind === "flag") {
    input = el("input"); input.type = "checkbox";
  } else if (p.kind === "motor_class") {
    input = el("select");
    input.replaceChildren(...p.options.map((o) => new Option(o, o)));
  } else if (p.kind === "text") {
    input = el("input"); input.type = "text";
  } else if (p.kind === "color") {
    input = el("input"); input.type = "color";
  } else {
    input = el("input"); input.type = "number"; input.step = "any";
  }
  input.title = p.hint || p.key;
  const emit = () => sendCoalesced(p.key, { type: "patch", key: p.key, value: readInput(input, p.kind) });
  input.addEventListener(p.kind === "text" ? "change" : "input", emit);
  wrap.append(input);
  inputs.set(p.key, { input, kind: p.kind, label });
  return wrap;
}

const readInput = (input, kind) =>
  kind === "flag" ? input.checked
  : kind === "color" ? hexToRgba(input.value)
  : kind === "text" || kind === "motor_class" ? input.value
  : Number(input.value);

/* "r g b a" floats <-> #rrggbb; alpha is preserved, not edited. */
let alphas = new Map();
const rgbaToHex = (s) => {
  const p = String(s).trim().split(/\s+/).map(Number);
  const h = (v) => Math.max(0, Math.min(255, Math.round((v || 0) * 255))).toString(16).padStart(2, "0");
  return `#${h(p[0])}${h(p[1])}${h(p[2])}`;
};
function hexToRgba(hex) {
  const n = parseInt(hex.slice(1), 16);
  const f = (v) => (v / 255).toFixed(3);
  const a = alphas.get(hex) ?? 1.0;
  return `${f((n >> 16) & 255)} ${f((n >> 8) & 255)} ${f(n & 255)} ${a.toFixed(1)}`;
}

/* ── actuator card ──────────────────────────────────────────────────────── */

// [class JSON key, header, parameter field]. `aspect` is never solved by a mode.
const COLS = [
  ["tau", "τ (N·m)", "effort"], ["omega", "ω (rad/s)", "velocity"],
  ["gear", "N", "gear"], ["power", "P (W)", "power"],
  ["aspect", "L/D", "aspect"],
];

function actuatorCard(s) {
  const [node, body] = card("Actuator design", true);
  body.append(el("p", "hint",
    "Parametric motors use the fitted laws. Supplied hardware keeps its stated mass, " +
    "dimensions and digitized curve. Greyed fields are derived or fixed supplier values; " +
    "change the motor name to select another supplied part."));

  const table = el("table");
  const head = el("tr");
  head.append(el("th", null, "Class"), el("th", null, "Designed from"),
    ...COLS.map(([, label]) => el("th", null, label)),
    el("th", null, "Mass"), el("th", null, "⌀ × L"), el("th", null, "Armature"),
    el("th", null, "τ/m"), el("th", null, "P/m"), el("th", null, "Verdict"));
  const thead = el("thead");
  thead.append(head);
  table.append(thead);

  const tbody = el("tbody");
  s.motors.classes.forEach((c, i) => {
    const tr = el("tr");
    const name = el("td");
    const sw = el("i", "swatch");
    sw.style.background = seriesColor(i);
    const label = el("span", null, c.cls);
    name.append(sw, label);
    tr.append(name);

    const modeCell = el("td");
    const mode = el("select");
    mode.replaceChildren(...s.motors.modes.map((m) => new Option(m.label, m.key)));
    mode.onchange = () => send({ type: "motor_patch", cls: c.cls, field: "mode", value: mode.value });
    modeCell.append(mode);
    tr.append(modeCell);

    const fields = {};
    for (const [key, , field] of COLS) {
      const td = el("td");
      const inp = el("input");
      inp.type = "number"; inp.step = "any";
      inp.addEventListener("input", () => sendCoalesced(`${c.cls}.${field}`,
        { type: "motor_patch", cls: c.cls, field, value: Number(inp.value) }));
      td.append(inp);
      tr.append(td);
      fields[key] = inp;
    }
    const out = {};
    for (const k of ["mass", "env", "armature", "td", "pd", "verdict"]) {
      out[k] = el("td");
      if (k === "verdict") out[k].className = "verdict";
      tr.append(out[k]);
    }
    tbody.append(tr);
    motorRows.set(c.cls, { mode, fields, out, label });
  });
  table.append(tbody);
  body.append(table);

  body.append(chartBlock());
  return node;
}

/* The paper's four fitted actuator relations (log-log), with this design's
 * actuators on them. */
const FIT_ORDER = ["a", "b", "c", "d"];
const CAT_COLOUR = { QDD: "--series-1", MidGear: "--series-2", Harmonic: "--series-3" };

function fitsCard() {
  const [node, body] = card("Where its actuators land on the fitted trends", true);
  const grid = el("div", "fits-grid");
  fitCanvases = FIT_ORDER.map((k) => {
    const c = document.createElement("canvas");
    c.dataset.panel = k;
    c.setAttribute("aria-label", fitData.panels[k].title);
    grid.append(c);
    return c;
  });
  body.append(grid);
  const legend = el("div", "fits-legend");
  for (const [name, v] of Object.entries(CAT_COLOUR)) {
    const sw = el("span", null, name === "Harmonic" ? "High GR" : name);
    sw.prepend(Object.assign(document.createElement("i"), { style: `--c:var(${v})` }));
    legend.append(sw);
  }
  const mine = el("span", null, "this design");
  mine.prepend(el("i", "this"));
  legend.append(mine);
  body.append(legend);
  body.append(el("p", "hint",
    `Dots are the ${fitData.n} surveyed modules; the line is the trend fitted to them. ` +
    "Panel (c) is drawn at the catalogue's median reduction, so a high-reduction " +
    "actuator sits below it without being wrong."));
  return node;
}

const logPad = (vals, pad = 1.35) => {
  const lo = Math.min(...vals), hi = Math.max(...vals);
  return [Math.log10(lo / pad), Math.log10(hi * pad)];
};

function tickLabel(e) {
  const v = Math.pow(10, e);
  if (e >= 0 && e <= 4) return String(v);
  if (e < 0 && e >= -3) return v.toFixed(-e);
  return `1e${e}`;
}

function drawFits(design) {
  if (!fitData || !fitCanvases.length) return;
  for (const canvas of fitCanvases) drawFitPanel(canvas, canvas.dataset.panel, design);
}

function drawFitPanel(canvas, key, design) {
  const pts = fitData.points[key] || [];
  const law = fitData.laws[key] || [];
  const mine = design.map((d) => [d[key], d.cls]).filter(([p]) => p);
  if (!pts.length) return;

  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const xs = [...pts.map((p) => p[0]), ...mine.map((m) => m[0][0])];
  const ys = [...pts.map((p) => p[1]), ...mine.map((m) => m[0][1])];
  const [x0, x1] = logPad(xs), [y0, y1] = logPad(ys);
  const pad = { l: 44, r: 8, t: 22, b: 28 };
  const X = (v) => pad.l + ((Math.log10(v) - x0) / (x1 - x0)) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((Math.log10(v) - y0) / (y1 - y0)) * (h - pad.t - pad.b);

  const P = fitData.panels[key];
  ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
  ctx.fillStyle = css("--ink");
  ctx.textAlign = "left";
  ctx.fillText(`(${key}) ${P.title}`, pad.l, 12);

  // decade grid
  ctx.font = "9px ui-sans-serif, system-ui, sans-serif";
  ctx.strokeStyle = css("--grid");
  ctx.fillStyle = css("--muted");
  ctx.lineWidth = 1;
  for (let e = Math.ceil(x0); e <= Math.floor(x1); e++) {
    const x = X(Math.pow(10, e));
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(tickLabel(e), x, h - pad.b + 11);
  }
  for (let e = Math.ceil(y0); e <= Math.floor(y1); e++) {
    const y = Y(Math.pow(10, e));
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(tickLabel(e), pad.l - 4, y + 3);
  }

  // the surveyed catalogue
  for (const [px, py, cat] of pts) {
    ctx.fillStyle = css(CAT_COLOUR[cat] || "--muted");
    ctx.globalAlpha = 0.5;
    ctx.beginPath(); ctx.arc(X(px), Y(py), 2.1, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.globalAlpha = 1;

  // the trend fitted through it
  if (law.length) {
    ctx.strokeStyle = css("--ink");
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    law.forEach(([lx, ly], i) => (i ? ctx.lineTo(X(lx), Y(ly)) : ctx.moveTo(X(lx), Y(ly))));
    ctx.stroke();
  }

  // this design's actuators
  for (const [[px, py], cls] of mine) {
    ctx.fillStyle = css("--accent");
    ctx.strokeStyle = css("--surface");
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(px), Y(py), 5, 0, 2 * Math.PI);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = css("--ink");
    ctx.font = "600 10px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(cls, X(px) + 7, Y(py) + 3);
  }

  ctx.fillStyle = css("--muted");
  ctx.font = "9px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(P.x, pad.l + (w - pad.l - pad.r) / 2, h - 2);
}

function chartBlock() {
  const wrap = el("div", "chart-wrap");
  const canvas = el("canvas");
  const tip = el("div", "tip");
  tip.hidden = true;
  const legend = el("div", "legend");
  wrap.append(canvas, tip);
  chart = { canvas, tip, legend, ctx: canvas.getContext("2d"), data: null, box: null };

  canvas.addEventListener("mousemove", (e) => hover(e));
  canvas.addEventListener("mouseleave", () => { chart.tip.hidden = true; draw(); });
  const frag = document.createDocumentFragment();
  frag.append(el("h3", "hint", "Torque–speed envelope"), wrap, legend);
  return frag;
}

/* ── density card ───────────────────────────────────────────────────────── */

function densityCard(s) {
  const [node, body] = card("Density (kg/m³)");
  for (const p of s.densityGroup) body.append(paramField(p));

  const band = el("div");
  band.id = "rho-band";
  body.append(band);

  const derived = Object.entries(s.densities.derived);
  if (derived.length) {
    body.append(el("p", "hint", "Derived by the fits — not editable:"));
    const ul = el("ul", "warnings");
    for (const [k, why] of derived.sort()) ul.append(el("li", null, `${k} — ${why}`));
    body.append(ul);
  } else {
    body.append(el("p", "hint", "No density on this design is law-derived."));
  }
  return node;
}

/* ── pose editor ────────────────────────────────────────────────────────── */

const LEGS = [
  ["fl", "Front left"], ["fr", "Front right"],
  ["rl", "Rear left"], ["rr", "Rear right"],
];

function buildPose(s, body) {
  pitchFields = null;
  baseZFields = null;
  poseLibrary = null;
  if (!s.joints.length && !s.torso_pitch && !s.keyframes.length) {
    body.append(el("p", "hint", "Load or generate a model to edit its pose."));
    return;
  }
  const row = el("div", "pose-actions");
  const rst = el("button", "btn", "Reset pose");
  rst.dataset.poseAction = "always";
  rst.onclick = () => replacePose("reset_pose");
  row.append(rst);
  if (s.has_standing_pose) {
    const zero = el("button", "btn", "Zero pose");
    zero.dataset.poseAction = "paused";
    zero.onclick = () => replacePose("reset_pose", { zero: true });
    row.append(zero);
  }
  const save = el("button", "btn", "Save Pose");
  save.onclick = () => {
    const name = prompt("Name this pose:", "")?.trim();
    if (!name) return;
    const overwrite = state.saved_poses.includes(name);
    if (overwrite && !confirm('Replace saved pose "' + name + '"?')) return;
    flushEdits();
    send(poseMessage("save_pose", { name, overwrite }));
  };
  row.append(save);
  const select = el("select");
  select.id = "pose-source";
  select.setAttribute("aria-label", "Pose to load");
  const selectField = el("div", "field inline");
  selectField.append(select);
  const load = el("button", "btn", "Load Pose");
  load.onclick = () => {
    const [source, name] = JSON.parse(select.value);
    replacePose("load_pose", { source, name });
  };
  row.append(selectField, load);
  const error = el("p", "hint pose-error");
  poseLibrary = { save, select, load, error };
  body.append(row);
  body.append(error);
  if (s.simulate) body.append(el("p", "hint", "Stop physics to edit or save the pose."));
  if (s.torso_pitch) body.append(buildPitch());

  const joints = s.joints.filter((j) => !j.continuous);
  const legs = el("div", "pose-legs");
  const grouped = new Set();
  for (const [prefix, label] of LEGS) {
    const members = joints.filter((j) =>
      j.name.startsWith(prefix + "_") && /_j[123]$/.test(j.name));
    if (!members.length) continue;
    const field = el("fieldset", "leg-field");
    field.append(el("legend", null, label),
      jointGrid(members, (j) => j.name.slice(-2).toUpperCase()));
    legs.append(field);
    members.forEach((j) => grouped.add(j));
  }
  if (legs.children.length) body.append(el("h3", "pose-section", "Leg Joints"), legs);
  const other = joints.filter((j) => !grouped.has(j));
  if (other.length) {
    body.append(el("h3", "pose-section", grouped.size ? "Other joints" : "Joint positions"),
      jointGrid(other));
  }
}

function replacePose(type, values) {
  discardPoseEdits();
  flushEdits();
  send(poseMessage(type, values));
}

function buildPitch() {
  const field = el("fieldset", "pitch-field");
  field.append(el("legend", null, "Torso Pitch"));
  const controls = el("div", "pitch-controls");
  const slider = el("input");
  const number = el("input");
  slider.type = "range";
  slider.id = "pitch-slider";
  slider.setAttribute("aria-label", "Torso Pitch slider");
  number.type = "number";
  number.id = "pitch-degrees";
  for (const input of [slider, number]) {
    input.min = "-180";
    input.max = "180";
    input.step = "0.5";
  }
  const emit = (degrees) =>
    sendCoalesced("torso-pitch", poseMessage("set_torso_pitch", { degrees }));
  slider.oninput = () => {
    number.setCustomValidity("");
    number.value = slider.value;
    emit(slider.valueAsNumber);
  };
  const commit = () => {
    const value = number.valueAsNumber;
    if (!Number.isFinite(value) || Math.abs(value) > 180) {
      number.setCustomValidity("Enter a pitch from −180° to +180°.");
      number.reportValidity();
      return;
    }
    number.setCustomValidity("");
    const degrees = Math.sign(value) * Math.round(Math.abs(value) * 2) / 2;
    number.value = slider.value = String(degrees);
    emit(degrees);
  };
  number.oninput = () => number.setCustomValidity("");
  number.onchange = commit;
  number.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    }
  };
  const reset = el("button", "btn", "Pitch Reset");
  reset.onclick = () => {
    discardPoseEdits((msg) => msg.type === "set_torso_pitch");
    flushEdits();
    send(poseMessage("reset_pitch"));
  };
  const label = el("label", "field inline");
  label.htmlFor = number.id;
  label.append(el("span", null, "Pitch (°)"), number);
  controls.append(slider, label, reset);
  const hint = el("p", "hint");
  field.append(controls, hint);
  pitchFields = { slider, number, reset, hint };
  buildBaseZ(field);
  return field;
}

function buildBaseZ(field) {
  const controls = el("div", "pitch-controls base-z-controls");
  const slider = el("input");
  slider.type = "range";
  slider.id = "base-z-slider";
  slider.step = "1";
  slider.setAttribute("aria-label", "Base Z slider in millimetres");
  const number = el("input");
  number.type = "number";
  number.id = "base-z-mm";
  number.step = "any";
  const label = el("label", "field inline");
  label.append(el("span", null, "Base Z (mm)"), number);
  controls.append(slider, label);
  const ground = el("output", "hint ground-check");
  ground.id = "ground-check";
  ground.setAttribute("aria-live", "polite");
  field.append(controls, ground);
  baseZFields = { slider, number, ground };

  const emit = (mm) => sendCoalesced("base-z", poseMessage("set_base_z", { z_m: mm / 1000 }));
  slider.oninput = () => {
    number.setCustomValidity("");
    number.value = slider.value;
    emit(slider.valueAsNumber);
  };
  const commit = () => {
    const mm = number.valueAsNumber;
    if (!Number.isFinite(mm)) {
      number.setCustomValidity("Enter a finite height in millimetres.");
      number.reportValidity();
      return;
    }
    number.setCustomValidity("");
    showBaseZ(mm);
    emit(mm);
  };
  number.oninput = () => number.setCustomValidity("");
  number.onchange = commit;
  number.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    }
  };
}

function showBaseZ(mm) {
  const { slider, number } = baseZFields;
  // Keep a usable slider range while accepting heights outside it by typing.
  slider.min = String(Math.min(-100, Math.floor(mm)));
  slider.max = String(Math.max(1000, Math.ceil(mm)));
  slider.value = String(mm);
  number.value = String(Number(mm.toFixed(3)));
}

function applyBaseZ(s, active, force) {
  if (!baseZFields) return;
  const { slider, number, ground } = baseZFields;
  slider.disabled = number.disabled = !!state.simulate || !!state.building;
  if (Number.isFinite(s.base_z_m) && (force || (active !== slider && active !== number))) {
    number.setCustomValidity("");
    showBaseZ(s.base_z_m * 1000);
  }
  ground.hidden = !!state.simulate;
  const check = s.ground_check;
  const parts = Object.entries(check?.depths_m || {})
    .filter(([, depth]) => depth > check.threshold_m)
    .map(([name, depth]) => {
      const part = name === "torso" ? "Torso" : name.slice(0, 2).toUpperCase() + " wheel";
      return part + " " + (depth * 1000).toFixed(1) + " mm";
    });
  const message = parts.length ? "Ground penetration — " + parts.join(", ")
    : check ? "No ground penetration over " + check.threshold_m * 1000 + " mm."
    : "Ground check unavailable.";
  ground.dataset.kind = parts.length ? "warning" : "info";
  if (ground.textContent !== message) ground.textContent = message;
}

function buildSimulation(s, body) {
  const sim = el("button", "btn", s.simulate ? "Stop physics" : "Simulate");
  sim.id = "simulate";
  sim.dataset.poseAction = "always";
  sim.ariaPressed = String(!!s.simulate);
  sim.onclick = () => {
    flushEdits();
    send(poseMessage("simulate", { on: !state.simulate }));
  };
  if (!s.joints.length && !s.torso_pitch) sim.disabled = true;
  const row = el("div", "pose-actions");
  row.append(sim);
  const wheels = s.joints.filter((j) => j.continuous);
  if (wheels.length) {
    const stop = el("button", "btn", "Stop wheel preview");
    stop.dataset.poseAction = "paused";
    stop.onclick = () => {
      discardPoseEdits((msg) => msg.type === "set_preview_velocity");
      send(poseMessage("stop_preview"));
    };
    row.append(stop);
  }
  body.append(row);
  if (wheels.length) {
    body.append(el("h3", "pose-section", "Wheel speed preview"), jointGrid(wheels));
  }
}

function jointGrid(joints, name = (j) => j.name) {
  const grid = el("div", "pose-grid");
  for (const j of joints) {
    const wrap = el(j.continuous ? "div" : "label", "pose-joint");
    const head = el("span", "pose-name", name(j));
    const out = el("output", "pose-val", j.value.toFixed(3));
    head.append(out);
    const r = el("input");
    r.type = "range";
    r.setAttribute("aria-label", j.name);
    if (j.continuous) {
      r.min = String(-(j.velocity_limit || 0));
      r.max = String(j.velocity_limit || 0);
      r.step = "0.1";
      r.value = String(j.preview_velocity || 0);
      const speed = el("output", "pose-val");
      const zero = el("button", "btn", "Stop");
      zero.type = "button";
      zero.dataset.poseAction = "paused";
      const id = "preview:" + j.name;
      zero.onclick = () => {
        pending.delete(id);
        send(poseMessage("set_preview_velocity", { joint: j.name, velocity: 0 }));
      };
      r.oninput = () => {
        speed.textContent = Number(r.value).toFixed(1) + " rad/s · preview";
        sendCoalesced(id, poseMessage("set_preview_velocity", {
          joint: j.name, velocity: Number(r.value),
        }));
      };
      poseRows.set(j.name, { input: r, out, speed });
      wrap.append(head, r, speed, zero);
      grid.append(wrap);
      continue;
    }
    r.min = String(j.lo);
    r.max = String(j.hi);
    r.step = String(Math.max(1e-4, (j.hi - j.lo) / 200));
    r.value = String(j.value);
    r.oninput = () => {
      out.textContent = Number(r.value).toFixed(3);
      sendCoalesced("joint:" + j.qadr,
        poseMessage("set_joint", { qadr: j.qadr, value: Number(r.value) }));
    };
    wrap.append(head, r);
    poseRows.set(j.name, { input: r, out });
    grid.append(wrap);
  }
  return grid;
}

function applyPose(s, force = false) {
  state.joints = s.joints;
  state.torso_pitch = s.torso_pitch;
  state.base_z_m = s.base_z_m;
  state.ground_check = s.ground_check;
  const active = document.activeElement;
  if (pitchFields) {
    const { slider, number, reset, hint } = pitchFields;
    const degrees = s.torso_pitch?.degrees;
    const usable = Number.isFinite(degrees);
    const disabled = !!state.simulate || !!state.building || !usable;
    slider.disabled = number.disabled = reset.disabled = disabled;
    hint.textContent = usable ? "Positive pitch lowers the nose."
      : "Pitch is undefined at this orientation. Reset or load a pose.";
    if (force || (active !== number && active !== slider)) {
      number.setCustomValidity("");
      number.value = usable ? String(Math.round(degrees * 1e6) / 1e6) : "";
      slider.value = usable ? String(degrees) : "0";
    }
  }
  applyBaseZ(s, active, force);
  for (const j of s.joints || []) {
    const row = poseRows.get(j.name);
    if (!row) continue;
    row.input.disabled = !!state.simulate || !!state.building
      || (j.continuous && !j.velocity_limit);
    const updateInput = force || row.input !== active;
    if (j.continuous) {
      const phase = ((j.value % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      row.out.textContent = `${phase.toFixed(3)} rad · ${(j.value / (2 * Math.PI)).toFixed(2)} turns`;
      if (updateInput) {
        row.speed.textContent = (j.preview_velocity || 0).toFixed(1) + " rad/s · preview";
        row.input.value = String(j.preview_velocity || 0);
      }
    } else if (updateInput) {
      row.out.textContent = j.value.toFixed(3);
      row.input.value = String(j.value);
    }
  }
}

function applyPoseActions(s) {
  for (const button of document.querySelectorAll("[data-pose-action]")) {
    button.disabled = !!s.building || (s.simulate && button.dataset.poseAction === "paused");
    if (button.id === "simulate" && !s.joints.length && !s.torso_pitch) button.disabled = true;
  }
  if (!poseLibrary) return;
  const { save, select, load, error } = poseLibrary;
  const options = JSON.stringify([s.keyframes, s.saved_poses]);
  if (select.dataset.options !== options) {
    const selected = select.value;
    select.dataset.options = options;
    select.replaceChildren();
    for (const [source, label, names] of [
      ["keyframe", "Model keyframes", s.keyframes],
      ["saved", "Saved poses", s.saved_poses],
    ]) {
      if (!names.length) continue;
      const group = el("optgroup");
      group.label = label;
      group.append(...names.map((name) => new Option(name, JSON.stringify([source, name]))));
      select.append(group);
    }
    if (Array.from(select.options).some((option) => option.value === selected)) {
      select.value = selected;
    }
  }
  const paused = !s.simulate && !s.building;
  save.disabled = !paused || !s.can_save_pose;
  select.disabled = load.disabled = !paused || !select.options.length;
  error.hidden = !s.pose_file_error;
  error.textContent = s.pose_file_error || "";
}

/* ── feasibility report ─────────────────────────────────────────────────── */

function reportCard() {
  const [node, body] = card("Feasibility report", true);
  body.id = "report-body";
  return node;
}

/* The report: a mass bar, and each feasibility check as a band (the surveyed
 * range with this design's value marked). */
const CHECK_LABEL = {
  actuator_mass_fraction: ["actuator mass fraction", "pct"],
  trunk_mass_fraction: ["trunk mass fraction", "pct"],
  total_mass_vs_size_kg: ["total mass for this size", "kg"],
};

function massBar(r) {
  const box = el("div", "report-block");
  const parts = Object.entries(r.mass_kg).filter(([, v]) => v > 0).sort();
  const total = r.total_mass_kg || parts.reduce((a, [, v]) => a + v, 0);

  const hero = el("div", "hero", `${(r.total_mass_kg || 0).toFixed(2)} kg`);
  hero.append(el("small", null, "total mass"));
  box.append(hero);

  const bar = el("div", "massbar");
  parts.forEach(([, v], i) => {
    const seg = el("span");
    seg.style.flex = String(v);
    seg.style.background = seriesColor(i);
    bar.append(seg);
  });
  box.append(bar);

  const legend = el("div", "massbar-legend");
  parts.forEach(([k, v], i) => {
    const item = el("span", null, null);
    const dot = el("i");
    dot.style.background = seriesColor(i);
    item.append(dot, el("b", null, k), document.createTextNode(
      ` ${v.toFixed(2)} kg · ${Math.round((100 * v) / (total || 1))}%`));
    legend.append(item);
  });
  box.append(legend);
  return box;
}

function checkBand(c) {
  const [label, unit] = CHECK_LABEL[c.quantity]
    || [c.quantity.replace(/_/g, " "), ""];
  const show = (v) => (unit === "pct" ? `${Math.round(v * 100)}%`
    : unit === "kg" ? `${v.toFixed(1)} kg` : v.toFixed(3));

  // p10-p90 for a fraction; the 2-sigma interval for mass-versus-size.
  const lo = c.p10 ?? c.lo_2sigma;
  const hi = c.p90 ?? c.hi_2sigma;
  const ok = c.status === "ok";

  const wrap = el("div", "check");
  const head = el("div", "check-head");
  head.append(el("span", null, label));
  const val = el("b", ok ? "ok" : "warn", show(c.value));
  head.append(val);
  wrap.append(head);

  if (lo != null && hi != null) {
    const spanLo = Math.min(lo, c.value), spanHi = Math.max(hi, c.value);
    const range = spanHi - spanLo || 1;
    const a = spanLo - 0.15 * range, b = spanHi + 0.15 * range;
    const at = (v) => `${(100 * (v - a)) / (b - a)}%`;

    const band = el("div", "band");
    const inner = el("span", "band-in");
    inner.style.left = at(lo);
    inner.style.right = `calc(100% - ${at(hi)})`;
    const mark = el("span", ok ? "band-mark" : "band-mark warn");
    mark.style.left = at(c.value);
    band.append(inner, mark);
    wrap.append(band);

    const foot = el("div", "check-foot");
    foot.append(el("span", null, `surveyed ${show(lo)}–${show(hi)}`));
    if (!ok) foot.append(el("span", "warn", c.status.replace(/_/g, " ")));
    if (c.extrapolated) foot.append(el("span", null, "extrapolated"));
    wrap.append(foot);
  }
  return wrap;
}

function renderReport(r) {
  const body = $("#report-body");
  if (!body) return;
  body.replaceChildren();
  if (!r) {
    body.append(el("p", "hint", "Generate to see the feasibility report."));
    return;
  }
  if (r.refused) {
    body.append(el("p", "refused-head", "Refused by the feasibility gate — nothing was written."),
      el("pre", "refused", r.refused));
    return;
  }

  body.append(massBar(r));

  if (r.checks && r.checks.length) {
    const box = el("div", "report-block");
    box.append(el("h3", "block-title", "Feasibility checks"));
    for (const c of r.checks) box.append(checkBand(c));
    body.append(box);
  }

  const n = r.warnings.length;
  const det = document.createElement("details");
  const sum = document.createElement("summary");
  sum.append(document.createTextNode("Warnings "), el("span", "count", String(n)));
  det.append(sum);
  const ul = el("ul", "warnings");
  for (const w of r.warnings) ul.append(el("li", null, w));
  det.append(ul);
  body.append(det);
}

function applyValues(s, poseChanged) {
  applyPose(s, poseChanged);
  applyPoseActions(s);
  const active = document.activeElement;
  for (const g of [...s.groups.map((x) => x.params), s.densityGroup].flat()) {
    const ref = inputs.get(g.key);
    if (!ref) continue;
    if (ref.input !== active) {
      if (g.kind === "flag") ref.input.checked = !!g.value;
      else if (g.kind === "color") {
        const hex = rgbaToHex(g.value);
        alphas.set(hex, parseFloat(String(g.value).trim().split(/\s+/)[3] ?? 1));
        ref.input.value = hex;
      } else ref.input.value = g.value;
    }
    ref.label.firstChild.style.visibility = g.changed ? "visible" : "hidden";
    ref.label.title = g.changed ? "changed from the robot's shipped value" : "";
  }

  applyMotors(s.motors, active);
  applyBand(s.densities.band);
  renderReport(s.report);
}

function applyMotors(m, active) {
  for (const c of m.classes || []) {
    const row = motorRows.get(c.cls);
    if (!row) continue;
    row.label.textContent = c.cls + (c.catalog_name ? ` · ${c.catalog_name}` : "");
    if (row.mode !== active) row.mode.value = c.mode;
    row.mode.disabled = !!c.fixed_spec;
    for (const [key, , field] of COLS) {
      const inp = row.fields[key];
      const derived = !c.active.includes(field);
      inp.disabled = derived;
      inp.title = derived ? (c.fixed_spec ? "fixed supplier specification; change the motor name to select another part"
        : "solved by the fitted laws from this mode's two inputs") : "";
      if (inp !== active) inp.value = fmt(c[key]);
    }
    row.out.mass.textContent = c.mass == null ? "—" : `${(c.mass * 1e3).toFixed(0)} g`;
    row.out.env.textContent = `⌀${(c.r * 2e3).toFixed(0)}×${(c.L * 1e3).toFixed(0)} mm`;
    row.out.env.title = c.volume == null ? "" :
      `${(c.volume * 1e6).toFixed(0)} cm³ — ` + (c.fixed_spec ? "supplier-stated physical envelope"
        : "set by the mass law; L/D moves r and L inside it");
    row.out.armature.textContent = c.armature?.toPrecision(3) ?? "—";
    row.out.td.textContent = `${c.torque_density?.toFixed(0)}`;
    row.out.pd.textContent = `${c.power_density?.toFixed(0)}`;
    // Report the worse of the two density verdicts.
    const rank = { ok: 0, above_p90: 1, beyond_frontier: 2, supplier_spec: 0 };
    const worst = rank[c.power_status] > rank[c.torque_status] ? c.power_status : c.torque_status;
    row.out.verdict.dataset.s = worst;
    row.out.verdict.textContent =
      `${{ ok: "✓", above_p90: "▲", beyond_frontier: "✕", supplier_spec: "spec" }[worst]} τ≤${c.tau_ceiling?.toFixed(0)}`;
    row.out.verdict.title =
      `τ/m ${c.torque_density?.toFixed(0)} Nm/kg (${c.torque_status}), ` +
      `P/m ${c.power_density?.toFixed(0)} W/kg (${c.power_status}); ` +
      `ceiling ${c.tau_ceiling?.toFixed(0)} N·m at N=${c.gear?.toFixed(0)}` +
      (c.fixed_spec ? " — supplied 10s peak; digitized curve; duration not enforced"
        : m.allow_hypothetical ? " — beyond-frontier is a warning (allow_hypothetical)"
        : " — beyond-frontier refuses generation");
  }
  if (chart) {
    chart.data = m.plot;
    renderLegend(m);
    draw();
  }
}

const fmt = (v) => (v == null ? "" : Math.abs(v) >= 100 ? v.toFixed(1)
  : Math.abs(v) >= 1 ? v.toFixed(3) : v.toPrecision(4));

function applyBand(b) {
  const node = document.getElementById("rho-band");
  if (!node) return;
  node.replaceChildren();
  if (!b) return;
  const lo = b.lo, hi = b.hi, v = b.value;
  const span = Math.max(hi - lo, 1e-9);
  const min = Math.min(lo, v) - span * 0.35, max = Math.max(hi, v) + span * 0.35;
  const pct = (x) => `${((x - min) / (max - min)) * 100}%`;
  const bar = el("div", "band");
  const inside = el("div", "in");
  inside.style.left = pct(lo);
  inside.style.width = `${((hi - lo) / (max - min)) * 100}%`;
  const mark = el("div", "mark");
  mark.style.left = pct(v);
  bar.append(inside, mark);
  const ok = v >= lo && v <= hi;
  node.append(bar, el("p", "hint",
    `${ok ? "✓" : "✕"} link_rho ${v.toFixed(0)} against the measured ${b.population} ` +
    `structural band ${lo.toFixed(0)}–${hi.toFixed(0)} kg/m³ — solved by the ` +
    `datasets/robot_descriptions calibration stage, not picked.`));
}

/* ── chart ──────────────────────────────────────────────────────────────── */

function renderLegend(m) {
  chart.legend.replaceChildren();
  (m.classes || []).forEach((c, i) => {
    const s = el("span");
    const line = el("i");
    line.style.borderTopColor = seriesColor(i);
    s.append(line, document.createTextNode(`class ${c.cls}`));
    chart.legend.append(s);
  });
  const s = el("span");
  const line = el("i");
  line.style.borderTopColor = css("--muted");
  line.style.borderTopStyle = "dashed";
  s.append(line, document.createTextNode("reference survey frontier"));
  chart.legend.append(s);
}

function draw(hoverX) {
  if (!chart || !chart.data) return;
  const { canvas, ctx, data } = chart;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = 210;
  if (!W) return;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.height = `${H}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 46, r: 46, t: 8, b: 26 };
  const xs = data.omegas.filter((v) => v != null);
  const all = data.series.flatMap((s) => [...s.envelope, ...s.frontier]).filter((v) => v != null);
  if (!xs.length || !all.length) return;
  const x0 = 0, x1 = Math.max(...xs);
  const y0 = 0, y1 = Math.max(...all) * 1.06;
  const X = (v) => pad.l + ((v - x0) / (x1 - x0 || 1)) * (W - pad.l - pad.r);
  const Y = (v) => H - pad.b - ((v - y0) / (y1 - y0 || 1)) * (H - pad.t - pad.b);
  chart.box = { X, Y, x0, x1, y0, y1, pad, W, H };

  // Recessive grid and axis; ink stays on text tokens, never on a series colour.
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  ctx.fillStyle = css("--muted");
  ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4, y = Math.round(Y(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(v.toFixed(v < 10 ? 1 : 0), pad.l - 6, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let i = 0; i <= 4; i++) {
    const v = x0 + ((x1 - x0) * i) / 4;
    ctx.fillText(v.toFixed(0), X(v), H - pad.b + 6);
  }
  ctx.strokeStyle = css("--axis");
  ctx.beginPath();
  ctx.moveTo(pad.l, H - pad.b + 0.5); ctx.lineTo(W - pad.r, H - pad.b + 0.5); ctx.stroke();
  ctx.textAlign = "left";
  ctx.fillText("ω (rad/s)", pad.l, H - 11);
  ctx.save(); ctx.translate(11, pad.t + 4); ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "right"; ctx.fillText("τ (N·m)", 0, 0); ctx.restore();

  const line = (ys, color, dash) => {
    ctx.beginPath();
    ctx.setLineDash(dash ? [5, 4] : []);
    ctx.strokeStyle = color;
    ctx.lineWidth = dash ? 1.5 : 2;
    ctx.globalAlpha = dash ? 0.6 : 1;
    let started = false;
    ys.forEach((v, i) => {
      if (v == null || data.omegas[i] == null) { started = false; return; }
      const px = X(data.omegas[i]), py = Y(v);
      started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      started = true;
    });
    ctx.stroke();
    ctx.globalAlpha = 1; ctx.setLineDash([]);
  };

  data.series.forEach((s, i) => line(s.frontier, css("--muted"), true));
  data.series.forEach((s, i) => line(s.envelope, seriesColor(i), false));

  // Direct labels at each envelope's last drawn point (≤ 4 series here).
  data.series.forEach((s, i) => {
    let last = -1;
    s.envelope.forEach((v, j) => { if (v != null) last = j; });
    if (last < 0) return;
    ctx.fillStyle = css("--ink-2");
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(s.cls, X(data.omegas[last]) + 5, Y(s.envelope[last]));
  });

  if (hoverX != null) {
    ctx.strokeStyle = css("--axis");
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hoverX, pad.t); ctx.lineTo(hoverX, H - pad.b); ctx.stroke();
    ctx.setLineDash([]);
  }
}

function hover(e) {
  if (!chart?.box || !chart.data) return;
  const rect = chart.canvas.getBoundingClientRect();
  const px = e.clientX - rect.left;
  const { X, pad, W } = chart.box;
  if (px < pad.l || px > W - pad.r) { chart.tip.hidden = true; draw(); return; }
  let best = 0, bestD = Infinity;
  chart.data.omegas.forEach((o, i) => {
    if (o == null) return;
    const d = Math.abs(X(o) - px);
    if (d < bestD) { bestD = d; best = i; }
  });
  const omega = chart.data.omegas[best];
  const rows = chart.data.series
    .map((s) => s.envelope[best] == null ? null : `${s.cls} ${s.envelope[best].toFixed(1)} N·m`)
    .filter(Boolean);
  chart.tip.textContent = `ω ${omega.toFixed(0)} rad/s — ${rows.join(" · ")}`;
  chart.tip.hidden = false;
  chart.tip.style.left = `${Math.min(px + 10, rect.width - chart.tip.offsetWidth - 4)}px`;
  chart.tip.style.top = "6px";
  draw(X(omega));
}

function redrawCharts() {
  draw();
  drawFits(state?.design_fits || []);
}

window.addEventListener("resize", redrawCharts);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawCharts);

/* ── controls ───────────────────────────────────────────────────────────── */

$("#folder").onchange = (e) => selectDesign({ type: "select_folder", folder: e.target.value });
$("#refresh").onclick = () => selectDesign({ type: "refresh_folders" });
$("#generate").onclick = () => selectDesign({ type: "generate" });
$("#new").onclick = () => selectDesign({ type: "new_from_defaults" });
$("#reset").onclick = () => {
  pending.clear();
  send({ type: "reset_defaults" });
};
/* Save builds this design into its own folder; Generate reuses the live one. */
$("#save").onclick = () => {
  const name = prompt("Save this design as:", suggestName());
  if (name) selectDesign({ type: "save_as", name });
};

function suggestName() {
  const n = (state && state.robot) || "design";
  return `${n}-${new Date().toISOString().slice(0, 10)}`;
}

/* ── panel layout ───────────────────────────────────────────────────────── */

const PANEL_TITLES = {
  viewer: "3D Viewport",
  structure: "Robot Structure",
  pose: "Pose Editor",
  motors: "Motor Configuration",
  material: "Material / Geometry",
  contact: "Sensor / Contact",
  simulation: "Simulation Settings",
  debug: "Console / Debug",
};
const LAYOUT_KEY = "draft.layout.v1";
const viewMenu = $("#view-menu");
const recovery = $("#layout-recovery");
const modeButtons = viewMenu.querySelectorAll("[data-mode]");
const viewToggles = new Map();
const layout = loadLayout();

function defaultLayout(mode) {
  return Object.fromEntries(Object.keys(PANEL_TITLES).map((id) => [id, {
    visible: mode === "full" || id === "viewer" || id === "pose",
    collapsed: false,
  }]));
}

function loadLayout() {
  const current = { mode: "compact", compact: defaultLayout("compact"), full: defaultLayout("full") };
  try {
    const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY));
    if (saved?.mode === "full") current.mode = "full";
    for (const mode of ["compact", "full"]) {
      for (const [id, panel] of Object.entries(current[mode])) {
        const entry = saved?.[mode]?.[id];
        if (typeof entry?.visible === "boolean") panel.visible = entry.visible;
        if (typeof entry?.collapsed === "boolean") panel.collapsed = entry.collapsed;
      }
    }
  } catch { /* A fresh layout also works without local storage. */ }
  return current;
}

function saveLayout() {
  try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); } catch { /* private mode */ }
  applyLayout();
}

function setPanelVisible(id, visible) {
  layout[layout.mode][id].visible = visible;
  saveLayout();
}

function renderViewer() {
  if (viewer.hidden) return;
  const url = state?.viser_url;
  if (url && viewerFrame.getAttribute("src") !== url) viewerFrame.src = url;
  if (!viewerFrame.isConnected) viewer.append(viewerFrame);
}

function restoreCompactLayout() {
  layout.mode = "compact";
  layout.compact = defaultLayout("compact");
  saveLayout();
}

function focusPosePanel() {
  const heading = panels.get("pose")?.toggle;
  (heading || viewMenu.querySelector("summary")).focus();
}

function managedPanel(id, board, groups = false) {
  const title = PANEL_TITLES[id];
  const [node, body] = card(title);
  node.classList.add("panel");
  node.dataset.panel = id;
  if (groups) body.classList.add("panel-groups");
  body.id = "panel-" + id;
  const heading = node.querySelector("h2");
  const header = el("div", "panel-heading");
  const toggle = el("button", "panel-title", title);
  toggle.setAttribute("aria-controls", body.id);
  toggle.onclick = () => {
    const panel = layout[layout.mode][id];
    panel.collapsed = !panel.collapsed;
    saveLayout();
  };
  const hide = el("button", "btn", "Hide");
  hide.setAttribute("aria-label", "Hide " + title);
  hide.onclick = () => {
    setPanelVisible(id, false);
    (recovery.hidden ? viewMenu.querySelector("summary") : $("#show-pose")).focus();
  };
  heading.replaceChildren(toggle);
  heading.replaceWith(header);
  header.append(heading, hide);
  panels.set(id, { node, body, toggle });
  board.append(node);
  return body;
}

function applyLayout() {
  const mode = layout[layout.mode];
  for (const [id, panel] of panels) {
    panel.node.hidden = !mode[id].visible;
    panel.body.hidden = mode[id].collapsed;
    panel.toggle.ariaExpanded = String(!mode[id].collapsed);
  }
  for (const [id, toggle] of viewToggles) toggle.checked = mode[id].visible;
  for (const button of modeButtons) button.ariaPressed = String(button.dataset.mode === layout.mode);

  const show = mode.viewer.visible;
  const editorHidden = Object.entries(mode).every(([id, panel]) => id === "viewer" || !panel.visible);
  recovery.hidden = !editorHidden;
  if (!show && viewerFrame.isConnected) {
    viewerFrame.remove();
    viewerFrame.removeAttribute("src");
  }
  viewer.hidden = !show;
  const shell = $("#shell");
  shell.dataset.mode = layout.mode;
  shell.classList.toggle("no-viewer", !show);
  shell.classList.toggle("no-editor-panels", editorHidden);
  $("#embed").ariaPressed = String(show);
  renderViewer();
  redrawCharts();
}

for (const [id, title] of Object.entries(PANEL_TITLES)) {
  const label = el("label", "view-toggle");
  const toggle = el("input");
  toggle.type = "checkbox";
  toggle.onchange = () => setPanelVisible(id, toggle.checked);
  viewToggles.set(id, toggle);
  label.append(toggle, el("span", null, title));
  $("#panel-toggles").append(label);
}
for (const button of modeButtons) {
  button.onclick = () => {
    layout.mode = button.dataset.mode;
    saveLayout();
  };
}
$("#embed").onclick = () => setPanelVisible("viewer", !layout[layout.mode].viewer.visible);
$("#restore-compact").onclick = restoreCompactLayout;
$("#show-pose").onclick = () => {
  layout[layout.mode].pose.collapsed = false;
  setPanelVisible("pose", true);
  focusPosePanel();
};
$("#recover-layout").onclick = () => {
  restoreCompactLayout();
  focusPosePanel();
};
document.addEventListener("click", (e) => {
  if (!viewMenu.contains(e.target)) viewMenu.open = false;
});
viewMenu.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && viewMenu.open) {
    viewMenu.open = false;
    viewMenu.querySelector("summary").focus();
  }
});

function renderPayload(s) {
  const mass = s.top_payload?.mass_kg;
  const supported = Number.isFinite(mass);
  $("#top-payload-row").hidden = !supported;
  const input = $("#top-payload");
  input.checked = supported && mass > 0;
  input.disabled = !supported || s.simulate || s.building || s.top_payload.pending;
  $("#payload-mass").textContent = mass > 0 ? String(mass) + " kg" : "Unloaded";
}

$("#top-payload").onchange = (e) => {
  const enabled = e.target.checked;
  e.target.checked = state.top_payload.mass_kg > 0;
  e.target.disabled = true;
  flushEdits();
  send(poseMessage("set_top_payload", { enabled }));
};

/* The bar wraps, so measure its height for the split pane. */
function measureBar() {
  document.documentElement.style.setProperty(
    "--bar-h", `${document.querySelector(".bar").offsetHeight}px`);
}
window.addEventListener("resize", measureBar);
measureBar();

applyLayout();
connect();
