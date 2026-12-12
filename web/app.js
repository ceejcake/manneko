import { removals } from "./remove.js";
import { turnBox } from "./orientation.js";
import { qualityControls } from "./quality.js";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  HEAD, LOOMIS, STYLES, GHOST_ROLES, FIT_COLOR, TAU,
  matVec, matTVec, add, sub, scale, dot,
  norm, cross, anglesToR, project, loop, buildSphere,
  buildLoomis, FLIP, makeHead3D, rToMatrix4,
} from "./head.js";


// ---------------------------------------------------------------------------
// State & settings
// ---------------------------------------------------------------------------

const state = {
  image: null,       // HTMLImageElement
  filename: "",
  result: null,      // server response
  faceIndex: 0,
  predicted: null,   // {yaw, pitch, roll} or null
  adjusted: { yaw: 0, pitch: 0, roll: 0 },
  baseR: null,       // rotation used to anchor the overlay position
  baseT: null,
  offset: [0, 0, 0], // manual move of the head (camera space), added to the fitted position
  jaw: null,         // contour landmarks lifted to 3D (see fitJaw), or null
};

const settings = loadSettings();
let construction = null;

function loadSettings() {
  const defaults = { style: "sphere", loomisSize: 1, loomisOffset: 0, imageOpacity: 1, fitJaw: true, queueMode: "hard", autoFit: true };
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem("poseCheckerSettings") || "{}") };
  } catch {
    return defaults;
  }
}
function saveSettings() {
  try { localStorage.setItem("poseCheckerSettings", JSON.stringify(settings)); } catch { /* ignore */ }
}

function rebuildConstruction() {
  construction = settings.style === "loomis"
    ? buildLoomis(settings.loomisSize, settings.loomisOffset, settings.fitJaw ? state.jaw : null)
    : buildSphere();
  rebuild3D();
}

// Lift the detector's 5 contour landmarks (0-4, 2 = chin) into head coordinates.
// Each landmark's camera ray is intersected with a head plane: x = 0 for the chin,
// x = +-width for the jaw/cheek points. Any depth along the ray projects to the same
// pixel, so the curve passes exactly through the landmarks at the predicted pose;
// the plane choice only matters for how the jaw turns when the pose is adjusted.
const JAW_WIDTHS = [0.95, 0.7, 0]; // cheek, jaw, chin (template units)

function fitJaw(face) {
  const kp = face.keypoints;
  if ([0, 1, 2, 3, 4].some((i) => kp[i][2] < 0.3)) return null;
  const K = state.result.K;
  const R = state.baseR;
  const t = state.baseT;
  const tHead = matTVec(R, t);
  const pivotDepth = add(matVec(R, LOOMIS.center), t)[2];

  const [lCheek, rCheek] = kp[0][0] <= kp[4][0] ? [0, 4] : [4, 0];
  const [lJaw, rJaw] = kp[1][0] <= kp[3][0] ? [1, 3] : [3, 1];
  const targets = [[lCheek, -JAW_WIDTHS[0]], [lJaw, -JAW_WIDTHS[1]], [2, 0], [rJaw, JAW_WIDTHS[1]], [rCheek, JAW_WIDTHS[0]]];

  return targets.map(([i, X]) => {
    const d = [(kp[i][0] - K[0][2]) / K[0][0], (kp[i][1] - K[1][2]) / K[1][1], 1];
    const dHead = matTVec(R, d);
    let lambda = Math.abs(dHead[0]) / norm(dHead) > 0.25 ? (X + tHead[0]) / dHead[0] : -1;
    // Ray nearly parallel to the plane, or a silly depth: use the head's depth instead.
    if (!(lambda > 0) || Math.abs(lambda - pivotDepth) > 2.5) lambda = pivotDepth;
    return {
      p: sub(scale(dHead, lambda), tHead),
      n: scale(dHead, -1 / norm(dHead)), // faces the camera at the predicted pose
    };
  });
}

const $ = (id) => document.getElementById(id);
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

// ---------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

let generation = 0;

async function analyzeImage(blob, filename) {
  if (!blob.type.startsWith("image/")) throw new Error("That file is not an image.");
  const res = await fetch("/api/estimate", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(filename) },
    body: blob,
  });
  const result = await res.json();
  if (!res.ok) throw new Error(result.error || res.statusText);
  const img = new Image();
  img.src = URL.createObjectURL(blob);
  try {
    await img.decode();
  } finally {
    URL.revokeObjectURL(img.src);
  }
  return { img, filename, result };
}

async function loadImageBlob(blob, filename = "pasted.png") {
  const token = ++generation;
  setStatus(`Analyzing ${filename} ...`);
  try {
    const data = await analyzeImage(blob, filename);
    if (generation === token) return displayImage(data);
  } catch (err) {
    if (generation === token) setStatus(`Error: ${err.message}`, true);
  }
  return false;
}

let original = null, turns = 0;
let orientations = new Map();

function turnPose(a, steps) {
  if (!a || !steps) return a;
  // Image rotation acts on the camera side, before YXZ decomposition.
  const matrix = new THREE.Matrix4().makeRotationZ(steps * Math.PI / 2)
    .multiply(rToMatrix4(anglesToR(a)));
  const e = new THREE.Euler().setFromRotationMatrix(matrix, "YXZ");
  const degrees = 180 / Math.PI;
  return {yaw: -e.y * degrees, pitch: -e.x * degrees, roll: e.z * degrees};
}

function originalBox(face) {
  return turnBox(face.bbox, state.result.width, state.result.height, -turns);
}

async function detectTurn(data, steps) {
  const {width:w, height:h} = data.result;
  const c = document.createElement("canvas");
  c.width = steps % 2 ? h : w;
  c.height = steps % 2 ? w : h;
  const ctx = c.getContext("2d");
  ctx.translate(c.width/2, c.height/2);
  ctx.rotate(steps * Math.PI/2);
  ctx.drawImage(data.img, -w/2, -h/2, w, h);
  const blob = await new Promise(resolve => c.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Unable to rotate this image.");
  return analyzeImage(blob, "rotated.png");
}

async function rotateImage(delta) {
  if (!state.result || saving || queue.loading || quality.busy) return;
  const target = delta ? (turns + delta + 4) % 4 : 0;
  if (target === turns) return;
  const token = generation;
  const box = queue.current?.bbox ?? (currentFace() && originalBox(currentFace()));
  const savedNote = $("note").value;
  const previous = orientations.get(turns);
  previous.adjusted = currentFace() ? {...state.adjusted} : null;
  previous.selected = state.faceIndex;
  previous.confidence = humanConfidence;
  queue.loading = true;
  renderQueue();
  $("turn-status").textContent = "Detecting…";
  try {
    const data = orientations.get(target) ?? await detectTurn(original, target);
    if (generation !== token) return;
    orientations.set(target, data);
    let selected = box ? -1 : 0;
    let best = queue.current ? .5 : .25;
    data.result.faces.forEach((face, i) => {
      const overlap = box && iou(box, turnBox(face.bbox, data.result.width, data.result.height, -target));
      if (overlap > best) { best = overlap; selected = i; }
    });
    if (selected < 0 && !queue.current && data.result.faces.length) selected = 0;
    turns = target;
    displayImage(data, selected, true);
    if (queue.current) {
      queue.index = selected;
      queue.matched = selected >= 0;
      quality.show(queue.matched ? queue.current.key : null, queue.current.quality);
      if (!queue.matched) setStatus("No reliable face match. Try another rotation or Original.", true);
    }
    if (currentFace() && data.selected === selected && data.adjusted) {
      setAdjusted(data.adjusted);
      setConfidence(data.confidence);
    }
    $("note").value = savedNote;
  } catch (error) {
    if (generation === token) setStatus(error.message, true);
  } finally {
    if (generation === token) {
      queue.loading = false;
      renderQueue();
      $("turn-status").textContent = turns ? "Saving in original coordinates" : "";
    }
  }
}

$("orientation").onclick = e => {
  const button = e.target.closest("[data-turn]");
  if (button) { button.blur(); rotateImage(Number(button.dataset.turn)); }
};

function displayImage(data, index = 0, rotated = false) {
  const { img, filename, result } = data;
  if (!rotated) {
    original = data;
    orientations = new Map([[0, data]]);
    turns = 0;
    $("turn-status").textContent = "";
  }
  $("orientation").hidden = false;
  $("orientation").querySelector('[data-turn="0"]').disabled = turns === 0;
  state.image = img;
  state.filename = original.filename;
  state.result = result;
  $("empty").hidden = true;
  $("stage-tools").hidden = false;
  const n = result.faces.length;
  setStatus(n ? `${original.filename}: ${n} face${n > 1 ? "s" : ""} detected.` : `${original.filename}: no faces detected.`, !n);
  renderFaceList();
  selectFace(index);
  return true;
}
window.loadImageBlob = loadImageBlob; // handy for debugging from the console

$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) { leaveQueue(); loadImageBlob(f, f.name); }
  e.target.value = "";
});

const stage = $("stage");
stage.addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("dragover"); });
stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
stage.addEventListener("drop", (e) => {
  e.preventDefault();
  stage.classList.remove("dragover");
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) { leaveQueue(); loadImageBlob(f, f.name); }
});
window.addEventListener("paste", (e) => {
  if (e.target.matches("input[type=text], input[type=number]")) return;
  const item = [...e.clipboardData.items].find((x) => x.type.startsWith("image/"));
  if (item) { leaveQueue(); loadImageBlob(item.getAsFile(), "pasted.png"); }
});

// ---------------------------------------------------------------------------
// Face selection & pose state
// ---------------------------------------------------------------------------

function renderFaceList() {
  const faces = state.result?.faces ?? [];
  $("faces-panel").hidden = faces.length < 2 || Boolean(queue.current);
  $("faces").innerHTML = "";
  faces.forEach((f, i) => {
    const b = document.createElement("button");
    b.className = "btn small";
    b.textContent = f.pose ? `Face ${i + 1} (Y${f.pose.yaw.toFixed(0)} P${f.pose.pitch.toFixed(0)})` : `Face ${i + 1} (no pose)`;
    b.onclick = () => selectFace(i);
    $("faces").appendChild(b);
  });
}

function currentFace() {
  return state.result?.faces[state.faceIndex] ?? null;
}

let humanConfidence = null;
const scaleEl = $("confidence-scale");
for (let n = 1; n <= 10; n++) {
  const button = document.createElement("button");
  button.className = "btn small";
  button.textContent = n;
  button.title = `Shift + ${n % 10} · ${n}/10`;
  button.onclick = () => { button.blur(); setConfidence(n); };
  scaleEl.appendChild(button);
}
$("clear-confidence").onclick = e => { e.currentTarget.blur(); setConfidence(null); };
function setConfidence(value) {
  humanConfidence = value ?? null;
  [...scaleEl.children].forEach((button,i) => button.setAttribute("aria-pressed", String(i+1 === humanConfidence)));
  $("clear-confidence").disabled = humanConfidence === null;
  $("confidence-value").textContent = humanConfidence ? `${humanConfidence}/10 · saves with pose` : "Optional";
}

function selectFace(i) {
  setConfidence(null);
  const face = state.result?.faces[i];
  $("angle-confidence").hidden = !face;
  state.faceIndex = i;
  [...$("faces").children].forEach((b, j) => b.classList.toggle("active", j === i));
  $("result-panel").hidden = !face;
  $("adjust-panel").hidden = !face;
  $("label-status").textContent = "";
  $("note").value = "";
  if (!face) {
    state.predicted = null;
    state.jaw = null;
    rebuildConstruction();
    redraw();
    return;
  }

  state.predicted = face.pose ? { yaw: face.pose.yaw, pitch: face.pose.pitch, roll: face.pose.roll } : null;
  if (face.pose?.R) {
    state.baseR = face.pose.R;
    state.baseT = face.pose.t;
  } else {
    // No landmark pose: place the head over the face box so it can still be labeled,
    // turned to the pose network's estimate when there is one, frontal otherwise.
    const K = state.result.K;
    const [x0, y0, x1, y1] = face.bbox;
    const z = (K[0][0] * HEAD.radius) / ((x1 - x0) * 0.6);
    const c = [(((x0 + x1) / 2 - K[0][2]) * z) / K[0][0], (((y0 + y1) / 2 - K[1][2]) * z) / K[1][1], z];
    state.baseR = anglesToR(state.predicted ?? { yaw: 0, pitch: 0, roll: 0 });
    state.baseT = sub(c, matVec(state.baseR, HEAD.center));
  }
  state.offset = [0, 0, 0];
  state.jaw = fitJaw(face);
  rebuildConstruction();
  setAdjusted(state.predicted ?? { yaw: 0, pitch: 0, roll: 0 });
  updateReadout();
}

function setAdjusted(a) {
  state.adjusted = { ...a };
  for (const k of ["yaw", "pitch", "roll"]) {
    $(`s-${k}`).value = a[k];
    $(`n-${k}`).value = (+a[k]).toFixed(1);
  }
  updateReadout();
  redraw();
}

for (const k of ["yaw", "pitch", "roll"]) {
  $(`s-${k}`).addEventListener("input", (e) => setAdjusted({ ...state.adjusted, [k]: +e.target.value }));
  $(`n-${k}`).addEventListener("change", (e) => setAdjusted({ ...state.adjusted, [k]: +e.target.value || 0 }));
}
function resetPose() {
  state.offset = [0, 0, 0];
  setAdjusted(state.predicted ?? { yaw: 0, pitch: 0, roll: 0 });
}
$("reset-pose").onclick = resetPose;

// Rotation + translation for a pose. With auto-position on, the head is placed where its
// template points best match the detected landmarks at this rotation, so the face guides
// land on the features at the right angle even when the predicted position was off.
// Otherwise it turns around the pivot the prediction put it at. The manual move
// (right-drag / Ctrl+drag) is added on top either way.
function poseTransform(angles) {
  const R = anglesToR(angles);
  const pivotCam = add(matVec(state.baseR, HEAD.center), state.baseT);
  const t = (settings.autoFit && fitTranslation(R, pivotCam[2])) || sub(pivotCam, matVec(R, HEAD.center));
  return { R, t: add(t, state.offset) };
}

// Least-squares translation for a fixed rotation: for each landmark with normalised image
// coords (u, v), (R p + t) must lie on its camera ray, which is linear in t:
//   tx - u tz = u (Rp)z - (Rp)x,   ty - v tz = v (Rp)z - (Rp)y
// Depth is kept within a sane range of the predicted one; if the free solve leaves it,
// depth is fixed and only tx, ty are solved.
function fitTranslation(R, baseZ) {
  const face = currentFace();
  const K = state.result?.K, tmpl = face?.template ?? state.result?.template;
  if (!face || !K || !tmpl) return null;
  const rows = [];
  for (const [name, [x, y]] of Object.entries(face.points)) {
    if (!tmpl[name]) continue;
    const q = matVec(R, tmpl[name]);
    const u = (x - K[0][2]) / K[0][0], v = (y - K[1][2]) / K[1][1];
    const w = face.weights?.[name] ?? 1;
    if (w > 0) rows.push({ a: [1, 0, -u], b: u * q[2] - q[0], w }, { a: [0, 1, -v], b: v * q[2] - q[1], w });
  }
  if (rows.length < 8) return null; // fewer than 4 points: keep the pivot
  const t = solve3(rows);
  if (t && t[2] > 0.7 * baseZ && t[2] < 1.4 * baseZ) return t;
  const z = t ? Math.max(0.7 * baseZ, Math.min(1.4 * baseZ, t[2])) : baseZ;
  // tx, ty with tz fixed: each row is independent per axis, so the solution is a mean.
  let sx = 0, nx = 0, sy = 0, ny = 0;
  for (const { a, b, w } of rows) {
    if (a[0]) { sx += w * (b - a[2] * z); nx += w; } else { sy += w * (b - a[2] * z); ny += w; }
  }
  return [sx / nx, sy / ny, z];
}

function solve3(rows) {
  // Normal equations A^T A t = A^T b, solved by Cramer's rule.
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r = [0, 0, 0];
  for (const { a, b, w } of rows) {
    for (let i = 0; i < 3; i++) {
      r[i] += w * a[i] * b;
      for (let j = 0; j < 3; j++) M[i][j] += w * a[i] * a[j];
    }
  }
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const d = det(M);
  if (Math.abs(d) < 1e-12) return null;
  return [0, 1, 2].map((k) => det(M.map((row, i) => row.map((v, j) => (j === k ? r[i] : v)))) / d);
}

const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;
const fmt = (v) => (v == null ? "–" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}°`);
const poseMoved = () => state.predicted &&
  ["yaw", "pitch", "roll"].some((k) => Math.abs(wrap(state.adjusted[k] - state.predicted[k])) > 0.25);

function updateReadout() {
  const face = currentFace();
  if (!face) return;
  const p = state.predicted;
  const a = state.adjusted;
  for (const k of ["yaw", "pitch", "roll"]) {
    $(`p-${k}`).textContent = p ? fmt(p[k]) : "–";
    $(`a-${k}`).textContent = fmt(a[k]);
    $(`d-${k}`).textContent = p ? fmt(wrap(a[k] - p[k])) : "–";
  }
  $("h-yaw").textContent = fmt(face.heuristic.yaw);
  $("h-roll").textContent = fmt(face.heuristic.roll);

  const chips = [];
  if (face.height) chips.push(`<span class="chip">Face height ${Math.round(face.height * 100)}%</span>`);
  else if (face.robust) chips.push('<span class="chip">Robust fit</span>');
  else if (Object.keys(face.weights ?? {}).length) chips.push('<span class="chip">Confidence weighted</span>');
  if (face.pose && face.pose.rel_error != null) {
    const e = face.pose.rel_error;
    const cls = e < 0.08 ? "good" : e < 0.15 ? "ok" : "bad";
    chips.push(`<span class="chip ${cls}">fit error ${e.toFixed(3)}</span>`);
    chips.push(`<span class="chip">${face.pose.n_points} points</span>`);
    if (face.pose.ambiguous) chips.push(`<span class="chip ok">ambiguous (another pose fits similarly)</span>`);
  } else if (face.pose) {
    chips.push(`<span class="chip ok">no landmark pose: network estimate only</span>`);
  } else {
    chips.push(`<span class="chip bad">no pose: too few confident landmarks</span>`);
  }
  if (face.combined) {
    // Two estimators: the landmark solver and the pose network. Predicted is their combination.
    const ang = (a) => `Y${fmt(a.yaw)} P${fmt(a.pitch)} R${fmt(a.roll)}`;
    const { conf, gap } = face.combined;
    chips.push(`<span class="chip ${conf >= 80 ? "good" : conf >= 60 ? "ok" : "bad"}" title="A rank, not a probability">confidence ${conf}/100</span>`);
    if (face.solver) chips.push(`<span class="chip">solver ${ang(face.solver)}</span>`);
    chips.push(`<span class="chip">network ${ang(face.network)}</span>`);
    if (gap != null) chips.push(`<span class="chip ${gap <= 20 ? "good" : "bad"}">${gap <= 20 ? "they agree within" : "they differ by"} ${gap.toFixed(0)}°</span>`);
  }
  chips.push(`<span class="chip">face score ${face.det_score.toFixed(2)}</span>`);
  $("pose-quality").innerHTML = chips.join("");
}

// ---------------------------------------------------------------------------
// 2D overlay
// ---------------------------------------------------------------------------

function viewRect() {
  const { width: W, height: H } = state.result;
  const face = currentFace();
  if (!$("t-zoom").checked || !face) return [0, 0, W, H];
  const [x0, y0, x1, y1] = face.bbox;
  const size = Math.max(x1 - x0, y1 - y0) * (settings.style === "loomis" ? 3.2 * settings.loomisSize : 2.4);
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  return [cx - size / 2, cy - size / 2 - (settings.style === "loomis" ? size * 0.08 : 0), size, size];
}

function redraw() {
  const dpr = window.devicePixelRatio || 1;
  const cw = stage.clientWidth, ch = stage.clientHeight;
  canvas.width = Math.round(cw * dpr);
  canvas.height = Math.round(ch * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  update3D();
  if (!state.image || !state.result) return;

  const [vx, vy, vw, vh] = viewRect();
  const pad = 16;
  const s = Math.min((cw - pad * 2) / vw, (ch - pad * 2) / vh);
  const ox = (cw - vw * s) / 2, oy = (ch - vh * s) / 2;
  const toScreen = ([x, y]) => [ox + (x - vx) * s, oy + (y - vy) * s];
  state.screen = { toScreen, s };

  ctx.save();
  ctx.beginPath();
  ctx.rect(ox, oy, vw * s, vh * s);
  ctx.clip();
  // Dim the drawing over a dark backdrop so the light overlay lines stand out.
  const imgX = ox - vx * s, imgY = oy - vy * s, imgW = state.result.width * s, imgH = state.result.height * s;
  ctx.fillStyle = "#0d0f12";
  ctx.fillRect(imgX, imgY, imgW, imgH);
  ctx.globalAlpha = settings.imageOpacity;
  ctx.drawImage(state.image, imgX, imgY, imgW, imgH);
  ctx.globalAlpha = 1;

  const K = state.result.K;
  const lw = Math.max(1.2, Math.min(2.5, s * 2));

  state.result.faces.forEach((face, i) => {
    const selected = i === state.faceIndex;
    const [a, b] = [toScreen(face.bbox.slice(0, 2)), toScreen(face.bbox.slice(2, 4))];
    ctx.strokeStyle = selected ? "rgba(91,140,255,.9)" : "rgba(255,255,255,.35)";
    ctx.lineWidth = selected ? 1.5 : 1;
    ctx.setLineDash(selected ? [] : [4, 4]);
    ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
    ctx.setLineDash([]);
  });

  const face = currentFace();
  if (face) {
    if ($("t-sphere").checked) {
      if (poseMoved() && $("t-ghost").checked) drawConstruction(poseTransform(state.predicted), K, toScreen, lw, true);
      drawConstruction(poseTransform(state.adjusted), K, toScreen, lw, false);
    }
    if ($("t-fit").checked) {
      const { R, t } = poseTransform(state.adjusted);
      ctx.strokeStyle = FIT_COLOR;
      ctx.lineWidth = 1.5;
      for (const name of Object.keys(face.points)) {
        const p = toScreen(project(K, add(matVec(R, (face.template ?? state.result.template)[name]), t)));
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, TAU);
        ctx.stroke();
      }
    }
    if ($("t-landmarks").checked) drawLandmarks(face, toScreen);
  }
  ctx.restore();
}

function strokeRuns(scr, include, style) {
  ctx.beginPath();
  for (let i = 1; i < scr.length; i++) {
    if (!include(i) || !include(i - 1)) continue;
    ctx.moveTo(...scr[i - 1]);
    ctx.lineTo(...scr[i]);
  }
  ctx.stroke();
}

function drawConstruction({ R, t }, K, toScreen, lw, ghost) {
  for (const line of construction.lines) {
    if (ghost && !GHOST_ROLES.has(line.role)) continue;
    const st = STYLES[line.role];
    const cam = line.pts.map((p) => (p ? add(matVec(R, p), t) : null));
    const scr = cam.map((p) => (p ? toScreen(project(K, p)) : null));
    const vis = cam.map((p, i) => (p ? dot(matVec(R, line.nrms[i]), p) < 0 : null));

    if (ghost) {
      ctx.strokeStyle = "#ffffff";
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = lw * 0.8;
      ctx.setLineDash([6, 5]);
      strokeRuns(scr, (i) => vis[i] === true, st);
      continue;
    }
    ctx.strokeStyle = st.color;
    ctx.lineWidth = lw * st.w;
    if (st.back > 0) {
      ctx.globalAlpha = st.back;
      ctx.setLineDash([3, 4]);
      strokeRuns(scr, (i) => vis[i] === false, st);
    }
    ctx.globalAlpha = st.front;
    ctx.setLineDash([]);
    strokeRuns(scr, (i) => vis[i] === true, st);
    if (line.role === "facing" && vis[vis.length - 1] !== null) {
      const end = scr[scr.length - 1];
      ctx.fillStyle = st.color;
      ctx.beginPath();
      ctx.arc(end[0], end[1], 4.5, 0, TAU);
      ctx.fill();
    }
  }
  if (construction.ball) drawBallOutline({ R, t }, K, toScreen, lw, ghost);
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}

// Silhouette of the Loomis ball, skipping where the side planes cut it off.
function drawBallOutline({ R, t }, K, toScreen, lw, ghost) {
  const { center, radius, cutX } = construction.ball;
  const c = add(matVec(R, center), t);
  const d2 = dot(c, c);
  if (d2 <= radius * radius) return;
  // Exact perspective contour: a circle on the sphere perpendicular to the view ray.
  const k = 1 - (radius * radius) / d2;
  const cc = scale(c, k);
  const rr = radius * Math.sqrt(k);
  const w = scale(c, 1 / Math.sqrt(d2));
  const u0 = Math.abs(w[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const u = scale(cross(w, u0), 1 / norm(cross(w, u0)));
  const v = cross(w, u);

  const cam = loop((a) => add(cc, add(scale(u, rr * Math.cos(a)), scale(v, rr * Math.sin(a)))));
  const keep = cam.map((p) => Math.abs(matTVec(R, sub(p, t))[0]) <= cutX);
  const scr = cam.map((p) => toScreen(project(K, p)));
  const st = STYLES.outline;
  ctx.strokeStyle = ghost ? "#ffffff" : st.color;
  ctx.globalAlpha = ghost ? 0.5 : st.front;
  ctx.lineWidth = ghost ? lw * 0.8 : lw * st.w;
  ctx.setLineDash(ghost ? [6, 5] : []);
  strokeRuns(scr, (i) => keep[i], st);
}

function drawLandmarks(face, toScreen) {
  const showIdx = $("t-indices").checked;
  ctx.font = "11px system-ui, sans-serif";
  face.keypoints.forEach(([x, y, score], i) => {
    const [px, py] = toScreen([x, y]);
    ctx.fillStyle = score >= 0.3 ? "#43e07a" : "#ef6461";
    ctx.strokeStyle = "rgba(0,0,0,.7)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(px, py, 3, 0, TAU);
    ctx.fill();
    ctx.stroke();
    if (showIdx) {
      ctx.lineWidth = 3;
      ctx.strokeText(String(i), px + 4, py - 3);
      ctx.fillStyle = "#fff";
      ctx.fillText(String(i), px + 4, py - 3);
    }
  });
}

for (const id of ["t-zoom", "t-sphere", "t-landmarks", "t-fit", "t-indices", "t-ghost"]) {
  $(id).addEventListener("change", redraw);
}
$("t-autofit").checked = settings.autoFit;
$("t-autofit").addEventListener("change", (e) => { settings.autoFit = e.target.checked; saveSettings(); redraw(); });
new ResizeObserver(redraw).observe(stage);

// Drag the head on the image to rotate it: drag inside the head turns it (left/right = yaw,
// up/down = pitch), drag outside it or with Shift twists it (roll). Each drag changes only
// its own angle(s), like the sliders. Right-drag or Ctrl+drag slides the head without
// changing any angle, for when the landmarks put it in the wrong place.
function headOnScreen() {
  // Screen centre and radius (CSS px) of the drawn ball at the adjusted pose.
  const { R, t } = poseTransform(state.adjusted);
  const ball = construction?.ball ?? HEAD;
  const c = add(matVec(R, ball.center), t);
  const [x, y] = state.screen.toScreen(project(state.result.K, c));
  return { x, y, r: (state.result.K[0][0] * ball.radius * state.screen.s) / c[2] };
}

const drag = { active: false, moved: false, mode: null, x: 0, y: 0, angle: 0 };
canvas.style.touchAction = "none";

function pointerPos(e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

canvas.addEventListener("pointerdown", (e) => {
  drag.moved = false;
  if ((e.button !== 0 && e.button !== 2) || !currentFace() || !state.screen) return;
  const [px, py] = pointerPos(e);
  const h = headOnScreen();
  drag.active = true;
  drag.mode = e.button === 2 || e.ctrlKey ? "move"
    : e.shiftKey || Math.hypot(px - h.x, py - h.y) > h.r ? "roll" : "turn";
  drag.x = px;
  drag.y = py;
  drag.angle = Math.atan2(py - h.y, px - h.x);
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add("dragging");
});

canvas.addEventListener("pointermove", (e) => {
  const [px, py] = pointerPos(e);
  if (!drag.active) {
    // Hover cursor tells which drag you'd get.
    if (currentFace() && state.screen) {
      const h = headOnScreen();
      canvas.dataset.hover = e.ctrlKey ? "move" : e.shiftKey || Math.hypot(px - h.x, py - h.y) > h.r ? "roll" : "turn";
    }
    return;
  }
  const h = headOnScreen();
  const a = state.adjusted;
  let next;
  if (drag.mode === "move") {
    // Screen pixels -> camera-space shift at the head's depth.
    const dx = px - drag.x, dy = py - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    const { R, t } = poseTransform(a);
    const z = add(matVec(R, HEAD.center), t)[2];
    const K = state.result.K, s = state.screen.s;
    state.offset = add(state.offset, [(dx / s / K[0][0]) * z, (dy / s / K[1][1]) * z, 0]);
    next = a;
  } else if (drag.mode === "turn") {
    // Turntable: horizontal = yaw, vertical = pitch, never roll. One ball radius of
    // pointer travel is ~1 radian, so the front of the ball roughly follows the cursor.
    const dx = px - drag.x, dy = py - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    const k = 57.3 / Math.max(h.r, 20);
    next = { ...a, yaw: wrap(a.yaw + dx * k), pitch: Math.max(-90, Math.min(90, a.pitch - dy * k)) };
  } else {
    // Twist around the view axis: roll by the angle the pointer sweeps around the head centre.
    const ang = Math.atan2(py - h.y, px - h.x);
    const da = Math.atan2(Math.sin(ang - drag.angle), Math.cos(ang - drag.angle));
    if (!drag.moved && Math.abs(da) < 0.01) return;
    drag.angle = ang;
    next = { ...a, roll: wrap(a.roll + (da * 180) / Math.PI) };
  }
  drag.moved = true;
  drag.x = px;
  drag.y = py;
  setAdjusted(next);
});

function endDrag(e) {
  if (!drag.active) return;
  drag.active = false;
  canvas.classList.remove("dragging");
  if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
}
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);
canvas.addEventListener("pointerleave", () => { delete canvas.dataset.hover; });
canvas.addEventListener("contextmenu", (e) => { if (currentFace()) e.preventDefault(); });

canvas.addEventListener("click", (e) => {
  // Click a face box (in full-image view) to select it.
  if (queue.current || drag.moved) return;
  if (!state.result || $("t-zoom").checked) return;
  const r = canvas.getBoundingClientRect();
  const [vx, vy, vw, vh] = viewRect();
  const pad = 16;
  const s = Math.min((r.width - pad * 2) / vw, (r.height - pad * 2) / vh);
  const ox = (r.width - vw * s) / 2, oy = (r.height - vh * s) / 2;
  const x = (e.clientX - r.left - ox) / s + vx, y = (e.clientY - r.top - oy) / s + vy;
  const i = state.result.faces.findIndex(({ bbox: [x0, y0, x1, y1] }) => x >= x0 && x <= x1 && y >= y0 && y <= y1);
  if (i >= 0 && i !== state.faceIndex) selectFace(i);
});

// Overlay style controls.
function syncStyleControls() {
  for (const style of ["sphere","loomis"]) {
    $(style+"-style").setAttribute("aria-pressed", String(settings.style === style));
  }
  $("dim").textContent = settings.imageOpacity <= .35 ? "Restore" : "Dim";
  $("loomis-tools").hidden = settings.style !== "loomis";
  $("l-size").value = settings.loomisSize;
  $("l-offset").value = settings.loomisOffset;
  $("l-size-v").textContent = `${(+settings.loomisSize).toFixed(2)}×`;
  $("l-offset-v").textContent = (+settings.loomisOffset).toFixed(2);
  $("l-fitjaw").checked = settings.fitJaw;
  $("t-opacity").value = settings.imageOpacity;
  $("t-opacity-v").textContent = `${Math.round(settings.imageOpacity * 100)}%`;
}
function onStyleChange() {
  saveSettings();
  syncStyleControls();
  rebuildConstruction();
  redraw();
}
for (const style of ["sphere","loomis"]) {
  $(style+"-style").onclick = e => {
    e.currentTarget.blur();
    settings.style = style;
    $("t-sphere").checked = true;
    onStyleChange();
    resetCamera();
  };
}
let bright = settings.imageOpacity > .35 ? settings.imageOpacity : 1;
$("dim").onclick = () => {
  $("dim").blur();
  if (settings.imageOpacity > .35) bright = settings.imageOpacity;
  $("t-opacity").value = settings.imageOpacity > .35 ? .35 : bright;
  $("t-opacity").dispatchEvent(new Event("input"));
};
$("l-size").addEventListener("input", (e) => { settings.loomisSize = +e.target.value; onStyleChange(); });
$("l-offset").addEventListener("input", (e) => { settings.loomisOffset = +e.target.value; onStyleChange(); });
$("l-fitjaw").addEventListener("change", (e) => { settings.fitJaw = e.target.checked; onStyleChange(); });
$("t-opacity").addEventListener("input", (e) => {
  settings.imageOpacity = +e.target.value;
  saveSettings();
  syncStyleControls();
  redraw();
});
$("l-reset").addEventListener("click",() => { settings.loomisSize = 1; settings.loomisOffset = 0; onStyleChange(); });

// ---------------------------------------------------------------------------
// 3D view
// ---------------------------------------------------------------------------

const view = $("view3d");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color("#0d0f12");
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;
controls.minDistance = 3;
controls.maxDistance = 20;

function resetCamera() {
  camera.position.set(0, 0, construction?.viewDistance ?? 7);
  controls.target.set(0, 0, 0);
  controls.update();
}
$("reset-view").onclick = resetCamera;

scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const light = new THREE.DirectionalLight(0xffffff, 1.6);
light.position.set(2, 3, 5);
scene.add(light);


let headMain = null;
let headGhost = null;

function disposeGroup(group) {
  if (!group) return;
  scene.remove(group);
  group.traverse((o) => {
    o.geometry?.dispose();
    o.material?.dispose();
  });
}

function rebuild3D() {
  disposeGroup(headMain);
  disposeGroup(headGhost);
  headMain = makeHead3D(construction, false);
  headGhost = makeHead3D(construction, true);
  scene.add(headMain, headGhost);
  update3D();
}


function update3D() {
  if (!headMain) return;
  const size = view.clientWidth;
  if (renderer.domElement.width !== Math.round(size * renderer.getPixelRatio())) {
    renderer.setSize(size, size);
  }
  headMain.matrix.copy(FLIP).multiply(rToMatrix4(anglesToR(state.adjusted)));
  headMain.matrixWorldNeedsUpdate = true;

  headGhost.visible = Boolean(poseMoved() && $("t-ghost").checked);
  if (state.predicted) {
    headGhost.matrix.copy(FLIP).multiply(rToMatrix4(anglesToR(state.predicted)));
    headGhost.matrixWorldNeedsUpdate = true;
  }
}

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// ---------------------------------------------------------------------------
// Save label
// ---------------------------------------------------------------------------

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const out = await res.json();
  if (!res.ok) throw new Error(out.error || res.statusText);
  return out;
}

let saving = false;
async function saveLabel(btn) {
  const face = currentFace();
  if (!face || saving || (queue.current && (!queue.matched || queue.index !== state.faceIndex))) return false;
  const token = generation;
  saving = true;
  btn.disabled = true;
  try {
    const out = await postJson("/api/label", {
      sha1: original.result.sha1,
      face: turns && queue.current ? queue.current.face : state.faceIndex,
      bbox: originalBox(face),
      predicted: turnPose(state.predicted, -turns),
      label: turnPose(state.adjusted, -turns),
      human_confidence: humanConfidence,
      note: $("note").value.trim(),
      source: queue.current && queue.matched ? queueSource(queue.current) : undefined,
    });
    if (generation !== token) return false;
    if ("BroadcastChannel" in window && queue.current) {
      const reviews = new BroadcastChannel("face-reviews");
      reviews.postMessage(queue.current.key);
      reviews.close();
    }
    $("label-status").textContent = `Saved (${out.count} total in labels/labels.jsonl)`;
    return true;
  } catch (err) {
    if (generation !== token) return false;
    setStatus(`Could not save: ${err.message}`, true);
    $("label-status").textContent = `Error: ${err.message}`;
    return false;
  } finally {
    saving = false;
    btn.disabled = false;
    renderQueue();
  }
}
$("save-label").onclick = () => saveLabel($("save-label"));

// ---------------------------------------------------------------------------
// Label queue: dataset faces served hardest-first (or in random order for a test set)
// ---------------------------------------------------------------------------

const queue = { items: [], current: null, matched: false, loading: false, pending: null, index: -1 };

const quality = qualityControls((key, rating) => {
  if (queue.current?.key === key) queue.current.quality = rating;
});

const queueSource = (item) => ({ rotation: turns * 90, key: item.key, id: item.id, face: item.face, mode: item.mode, reasons: item.reasons });

function showQueueStats(s) {
  if (!s) return;
  if (!s.total) {
    $("q-stats").textContent = "No measured dataset faces found (data/pose/results.csv).";
    $("q-start").disabled = true;
    return;
  }
  if (s.review_count != null) {
    $("q-stats").textContent = `${s.review_count.toLocaleString()} left in this filter · ${s.reviewed} low-confidence labels saved`;
    return;
  }
  $("q-stats").textContent = `Labeled ${s.hard} hard · ${s.random} test set · ${s.skipped} skipped · ` +
    `${s.remaining.toLocaleString()} of ${s.total.toLocaleString()} faces left`;
}

async function fetchQueue(n = 20) {
  const mode = settings.queueMode;
  const res = await fetch(`/api/queue?mode=${mode}&n=${n}`);
  const out = await res.json();
  if (!res.ok) throw new Error(out.error || res.statusText);
  if (mode === settings.queueMode) showQueueStats(out.stats);
  return out.items;
}

function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return (w * h) / (area(a) + area(b) - w * h);
}

// Keep only one detector request ahead, so the current upload stays in the server cache.
async function prepareItem(item) {
  const res = await fetch(`/image/${item.id}`);
  if (!res.ok) throw new Error(`image #${item.id} not found`);
  return analyzeImage(await res.blob(), item.file);
}

async function nextQueueItem(retry = false) {
  if (queue.loading || saving) return;
  const token = ++generation;
  queue.loading = true;
  queue.matched = false;
  if (!retry) queue.current = null;
  renderQueue();
  try {
    if (!retry && !queue.items.length) {
      const items = await fetchQueue();
      if (token !== generation) return;
      queue.items = items;
    }
    const item = retry ? queue.current : queue.items.shift();
    if (!item) {
      setStatus("No more faces match this queue.");
      leaveQueue();
      return;
    }
    queue.current = item;
    quality.show(null);
    state.result = state.image = null;
    renderFaceList();
    selectFace(-1);
    $("note").value = "";
    renderQueue();
    setStatus(`Loading #${item.id} ...`);
    const pending = queue.pending;
    queue.pending = null;
    const data = await (pending?.item === item ? pending.promise : prepareItem(item));
    if (token !== generation) return;
    if (data.error) throw data.error;
    let best = -1, bestIou = item.mode === "random" ? 0.3 : 0.5;
    data.result.faces.forEach((f, i) => {
      const v = iou(f.bbox, item.bbox);
      if (v > bestIou) { bestIou = v; best = i; }
    });
    queue.index = best;
    displayImage(data, best);
    queue.matched = best >= 0;
    if (queue.matched) quality.show(item.key, item.quality);
    if (queue.matched && item.correction) { setAdjusted(item.correction); setConfidence(item.human_confidence); }
    if (!queue.matched) setStatus(`#${item.id}: face match uncertain. Retry or stop.`, true);
    const next = queue.items[0];
    if (next) queue.pending = { item: next, promise: prepareItem(next).catch(error => ({ error })) };
  } catch (err) {
    if (token === generation) setStatus(`Queue error: ${err.message}. Try again.`, true);
  } finally {
    if (token === generation) {
      queue.loading = false;
      renderQueue();
    }
  }
}

function leaveQueue() {
  quality.show(null);
  generation++;
  Object.assign(queue, { current: null, matched: false, loading: false, pending: null, items: [] });
  renderFaceList();
  renderQueue();
}

function renderQueue() {
  const item = queue.current;
  $("q-mode").value = settings.queueMode;
  $("q-idle").hidden = Boolean(item);
  $("q-active").hidden = !item;
  const busy = queue.loading || saving;
  $("quality").inert = busy;
  const confidence = $("angle-confidence");
  if (item) $("queue-confidence").appendChild(confidence);
  else $("note").before(confidence);
  confidence.hidden = !currentFace() || Boolean(item && !queue.matched);
  confidence.inert = busy;
  $("orientation").inert = busy;
  $("orientation").hidden = !state.result;
  $("q-start").disabled = busy;
  $("q-stop").disabled = saving;
  const direct = item?.mode === "direct";
  $("q-mode").hidden = direct;
  $("q-stats").hidden = direct;
  $("q-mode").disabled = busy || direct;
  $("q-save").textContent = direct ? "Save review" : "Save & next";
  $("q-skip").hidden = direct;
  $("q-remove").disabled = busy;
  $("q-remove").textContent = direct ? "Remove face (X)" : "Remove & next (X)";
  $("q-effect").textContent = item?.mode === "random" ? "Test set only. These labels stay separate."
    : direct ? "Review the original, unmirrored face. Saving updates this reference in the browser."
    : "Saving updates matching browser references. Skip leaves the estimate unchanged.";
  $("q-save").disabled = busy || !queue.matched;
  $("q-skip").disabled = busy;
  $("q-retry").hidden = busy || queue.matched;
  $("save-row").hidden = Boolean(item) || busy;
  $("adjust-panel").inert = busy;
  canvas.style.pointerEvents = busy ? "none" : "";
  if (!item) return;
  const chips = item.reasons.length
    ? item.reasons.map((r) => `<span class="chip ok">${escapeHtml(r)}</span>`)
    : [`<span class="chip">${item.mode === "random" ? "random pick" : "low priority"}</span>`];
  const who = [item.artist, item.characters].filter(Boolean).join(" · ");
  $("q-item").innerHTML =
    `<a href="https://danbooru.donmai.us/posts/${item.id}" target="_blank" rel="noopener">#${item.id}</a>` +
    `<span class="hint" style="margin:0">face ${item.face + 1}</span>${chips.join("")}` +
    (who ? `<div class="who" title="${escapeHtml(who)}">${escapeHtml(who)}</div>` : "");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

const removal = removals(key => {
  $("q-saved").textContent = "Restored #" + key.split("_")[0];
  fetchQueue(0).catch(() => {});
}, message => setStatus(message, true));

async function finishItem(skip, remove = false) {
  if (!queue.current || queue.loading || saving || (!skip && !queue.matched)) return;
  const token = generation;
  const current = queue.current;
  if (skip && !remove && current.mode === "direct") return;
  queue.loading = true;
  renderQueue();
  try {
    if (quality.busy && !(await quality.wait())) return;
    if (token !== generation) return;
    if (remove) {
      if (!(await removal.change(current.key, true))) return;
    } else if (skip) {
      await postJson("/api/skip", { source: queueSource(queue.current), note: $("note").value.trim() });
    } else if (!(await saveLabel($("q-save")))) return;
    if (token !== generation) return;
    queue.loading = false;
    $("q-saved").textContent = remove ? `Removed #${current.id} · face ${current.face+1}` : skip ? `Skipped #${current.id}` : `Saved #${current.id} · face ${current.face + 1}`;
    if (current.mode === "direct") {
      state.result = state.image = null;
      selectFace(-1);
      $("empty").hidden = false;
      $("stage-tools").hidden = true;
      leaveQueue();
      setStatus(remove ? "Removed from references." : "Review saved. Return to the reference browser to see your correction.");
      history.replaceState(null, "", location.pathname);
      return;
    }
    fetchQueue(0).catch(() => {});
    await nextQueueItem();
  } catch (err) {
    if (token === generation) setStatus(`Could not ${remove ? "remove" : "skip"}: ${err.message}`, true);
  } finally {
    if (token === generation) queue.loading = false;
    renderQueue();
  }
}

$("q-start").onclick = () => nextQueueItem();
$("q-retry").onclick = () => nextQueueItem(true);
$("q-save").onclick = () => finishItem(false);
$("q-remove").onclick = () => finishItem(true, true);
$("q-skip").onclick = () => finishItem(true);
$("q-stop").onclick = leaveQueue;
$("q-mode").addEventListener("change", (e) => {
  settings.queueMode = e.target.value;
  saveSettings();
  queue.pending = null;
  queue.items = [];  // the current face stays; the next one comes from the new mode
  fetchQueue(0).catch(() => {});
});

// Keyboard: nudge the pose anywhere; Enter / S only while labeling the queue.
window.addEventListener("keydown", (e) => {
  if (queue.loading || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t.matches("input[type=text], input[type=number], input[type=search], select, textarea")) return;
  if (queue.current && e.key.toLowerCase() === "x") {
    e.preventDefault();
    if (!e.repeat) finishItem(true, true);
    return;
  }
  if (e.shiftKey && /^Digit[0-9]$/.test(e.code) && currentFace()) {
    e.preventDefault();
    if (!e.repeat) setConfidence(Number(e.code.slice(-1)) || 10);
    return;
  }
  if (state.result && ["d","l"].includes(e.key.toLowerCase())) {
    e.preventDefault();
    if (!e.repeat) $(e.key.toLowerCase() === "d" ? "dim" :
      settings.style === "loomis" ? "sphere-style" : "loomis-style").click();
    return;
  }
  if (e.key === "[" || e.key === "]") {
    e.preventDefault();
    if (!e.repeat) rotateImage(e.key === "[" ? -1 : 1);
    return;
  }
  if (queue.current && queue.matched && quality.shortcut(e)) return;
  if (t.matches("input[type=range]") && e.key.startsWith("Arrow")) return; // the slider handles it
  if (t.matches("button, a") && (e.key === "Enter" || e.key === " ")) return; // native click

  const step = e.shiftKey ? 1 : 5;
  const a = state.adjusted;
  const nudges = {
    ArrowLeft: { yaw: wrap(a.yaw - step) },
    ArrowRight: { yaw: wrap(a.yaw + step) },
    ArrowUp: { pitch: Math.min(90, a.pitch + step) },
    ArrowDown: { pitch: Math.max(-90, a.pitch - step) },
    q: { roll: wrap(a.roll - step) },
    e: { roll: wrap(a.roll + step) },
  };
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (nudges[key] && currentFace()) {
    e.preventDefault();
    setAdjusted({ ...a, ...nudges[key] });
  } else if (key === "r" && currentFace()) {
    e.preventDefault();
    resetPose();
  } else if (key === "Enter" && queue.current) {
    e.preventDefault();
    if (!e.repeat) finishItem(false);
  } else if (key === "s" && queue.current) {
    e.preventDefault();
    if (!e.repeat) finishItem(true);
  }
});

renderQueue();
fetchQueue(0).catch((err) => { $("q-stats").textContent = `Queue unavailable: ${err.message}`; });

syncStyleControls();
rebuildConstruction();
resetCamera();
redraw();

async function startReview() {
  const params = new URLSearchParams(location.search);
  const key = params.get("review");
  if (key && /^\d+_\d+$/.test(key)) {
    const token = generation;
    const response = await fetch("/api/review/" + key);
    const item = await response.json();
    if (generation !== token) return;
    if (!response.ok) throw new Error(item.error);
    queue.items = [item];
    await nextQueueItem();
  } else if (params.get("queue") === "clear") {
    settings.queueMode = "clear";
    await nextQueueItem();
  }
}
startReview().catch(err => setStatus(err.message, true));
