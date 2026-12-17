// Phone training page (hyoseong.dev/manneko/train): Keep / skip and angle review from a queue
// picked ahead of time on the PC (deploy/manneko/train_pack.py). Answers wait in localStorage
// until the Worker has them, so a dropped connection (a plane's wifi) loses nothing; the PC
// imports them later (deploy/manneko/train_import.py).
import * as THREE from "three";
import { anglesToR, buildLoomis, disposeGroup, headMeshReady, makeHead3D, matMul, rad, rotZ, setHeadPose } from "./head.js";

const $ = (id) => document.getElementById(id);
const SOURCES = { danbooru: "Danbooru", pixiv: "pixiv", osu: "osu!", twitter: "X" };
const AHEAD = 3;                         // images preloaded ahead of the one on screen
const STORE = "mkTrain";                 // localStorage: outbox, pending batch, answers, tab

// ---------------------------------------------------------------------------
// Saved state and sending
// ---------------------------------------------------------------------------

const saved = (() => {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch { return {}; }
})();
const state = {
  outbox: saved.outbox || [],            // answers not yet in a batch
  pending: saved.pending || null,        // { batch, answers }: being sent (resent as is on failure)
  answered: saved.answered || {},        // key -> what this phone answered (until the server knows)
  unsure: saved.unsure || [],            // Not sure: asked again last
  tab: saved.tab || "q",
};
const persist = () => {
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* full or private mode */ }
};

let serverDone = {};                     // key -> answer, from the Worker
let sending = false, retryTimer = 0, retryDelay = 2000;

function syncNote(error) {
  const waiting = state.outbox.length + (state.pending?.answers.length || 0);
  const el = $("sync");
  el.classList.toggle("waiting", waiting > 0);
  el.textContent = waiting ? `${waiting} waiting to send${error ? " (offline?)" : ""}` : "All sent";
}

function answer(a) {
  a.at = Date.now();
  state.outbox.push(a);
  if (a.undo) delete state.answered[a.key];
  else state.answered[a.key] = a;
  persist();
  syncNote();
  clearTimeout(retryTimer);
  retryTimer = setTimeout(flush, 1200);  // a few answers go together
}

async function flush() {
  if (sending) return;
  if (!state.pending && state.outbox.length) {
    state.pending = { batch: `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`, answers: state.outbox.splice(0) };
    persist();
  }
  if (!state.pending) return syncNote();
  sending = true;
  try {
    const res = await fetch("api/save", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify(state.pending) });
    if (res.status === 401) { showLogin(); throw new Error("signed out"); }
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
    for (const a of state.pending.answers) {
      if (a.undo) delete serverDone[a.key];
      else serverDone[a.key] = a;
    }
    state.pending = null;
    persist();
    retryDelay = 2000;
    sending = false;
    if (state.outbox.length) return flush();
    syncNote();
  } catch {
    sending = false;
    syncNote(true);
    clearTimeout(retryTimer);
    retryTimer = setTimeout(flush, retryDelay);
    retryDelay = Math.min(60000, retryDelay * 2);
  }
}
window.addEventListener("online", () => { retryDelay = 2000; flush(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) flush(); });

// ---------------------------------------------------------------------------
// Queue
// ---------------------------------------------------------------------------

let pack = null;
const queues = { q: [], a: [] };
const history = { q: [], a: [] };        // items shown, in order, for Back
const at = { q: -1, a: -1 };

const isDone = (key) => key in serverDone || key in state.answered;

function buildQueues() {
  const unsure = new Set(state.unsure);
  const q = pack.items.filter((i) => !isDone(i.key));
  queues.q = [...q.filter((i) => !unsure.has(i.key)), ...q.filter((i) => unsure.has(i.key))];
  queues.a = pack.angles.filter((i) => !isDone(i.key));
}

// When to stop and retrain (train_pack.py's opinion, in pack.progress): a pose round promotes a
// model only with enough random and held-out labels; the Keep / skip queue goes stale after
// ~100 ratings because it was picked from the model's scores when the queue was made.
const savedAngle = (key) => {
  const a = state.answered[key] || serverDone[key];
  return a === "angle" || Boolean(a?.label);
};
const rated = (key) => {
  const a = state.answered[key] || serverDone[key];
  return ["good", "poor"].includes(a?.rating ?? a);
};
function progressNotes() {
  const prog = pack.progress || {};
  const q = $("q-progress");
  if (prog.quality) {
    const n = pack.items.filter((i) => rated(i.key)).length, need = prog.quality.retrain_after;
    q.classList.toggle("stop", n >= need);
    q.innerHTML = n >= need
      ? `<b>Good place to stop:</b> ${n} new ratings. Import and retrain the quality model on the PC, then make a new queue: these faces were picked from the old scores.`
      : `Quality retrain worth it after <b>${need}</b> new ratings: <b>${n}</b> so far.`;
  }
  const a = $("a-progress"), hq = prog.pose || prog.hq;
  if (!hq) return void (a.hidden = true);
  const labeled = new Set(hq.labeled);
  const have = { ...hq.base };
  for (const i of pack.angles) if (i.split && !labeled.has(i.key) && savedAngle(i.key)) have[i.split] = (have[i.split] || 0) + 1;
  const parts = Object.entries(hq.needs).map(([k, need]) =>
    `${k === "heldout" ? "held-out" : k} <b>${Math.min(have[k] || 0, 999)}/${need}</b>${(have[k] || 0) >= need ? " ✓" : ""}`);
  const done = Object.entries(hq.needs).every(([k, need]) => (have[k] || 0) >= need);
  a.classList.toggle("stop", done);
  a.innerHTML = done
    ? `<b>Good place to stop:</b> enough for a pose retrain (${parts.join(" · ")}). Import and run hq round --also (Danbooru) on the PC; more labels can wait for the next queue.`
    : `Next pose retrain${hq.rounds ? ` (round ${hq.rounds + 1})` : ""} at ${parts.join(" · ")}`
      + ("train" in hq.needs ? "." : ` (training labels: ${have.train || 0}).`);
}

function tallies() {
  progressNotes();
  const count = (items) => items.filter((i) => isDone(i.key)).length;
  const kept = Object.values({ ...serverDone, ...state.answered }).filter((a) => a === "good" || a?.rating === "good").length;
  $("q-tally").textContent = `${count(pack.items).toLocaleString()} of ${pack.items.length.toLocaleString()} rated · ${kept} kept · queue made ${pack.made}`;
  const random = pack.angles.filter((i) => i.mode === "random");
  $("a-tally").textContent = `${count(pack.angles).toLocaleString()} of ${pack.angles.length.toLocaleString()} reviewed`
    + (random.length ? ` · random ${count(random)} of ${random.length} (test set, never trained on)` : "");
}

const preloaded = new Map();
function preload(names) {
  for (const n of names) {
    if (!n || preloaded.has(n)) continue;
    const im = new Image();
    im.decoding = "async";
    im.src = `img/${n}`;
    preloaded.set(n, im);
  }
  if (preloaded.size > 40) for (const k of [...preloaded.keys()].slice(0, preloaded.size - 40)) preloaded.delete(k);
}

function current(tab) { return history[tab][at[tab]] || null; }

function advance(tab) {
  if (at[tab] < history[tab].length - 1) at[tab]++;
  else {
    const next = queues[tab].shift();
    if (next) { history[tab].push(next); at[tab] = history[tab].length - 1; }
    else at[tab] = history[tab].length;      // past the end: nothing left
  }
  queues[tab].slice(0, AHEAD).forEach((i) => preload([i.crop, i.whole]));
  render(tab);
}

// Back shows the previous face again; answering it again replaces the earlier answer (the
// import keeps the latest answer per face).
function back(tab) {
  if (at[tab] <= 0) return;
  at[tab]--;
  shownAngle = null;
  render(tab);
}

function sourceLink(el, item) {
  el.href = item.url || "#";
  el.textContent = SOURCES[item.origin] || "Source";
  el.toggleAttribute("aria-disabled", !item.url);
  el.style.visibility = item.url ? "" : "hidden";
}

function meta(item) {
  return [SOURCES[item.origin] || item.origin, item.artist, item.characters?.replaceAll("_", " ").split(" ").slice(0, 3).join(" ")]
    .filter(Boolean).join(" · ");
}

// Fit an image into a square stage so that `box` (in the image's pixels) is centred and fills
// `fill` of the stage; whole: the whole image fits instead.
function place(stage, img, size, box, whole) {
  const W = stage.clientWidth, H = stage.clientHeight;
  let s, cx, cy;
  if (whole || !box) {
    s = Math.min(W / size[0], H / size[1]);
    cx = size[0] / 2; cy = size[1] / 2;
  } else {
    const side = Math.max(box[2] - box[0], box[3] - box[1]);
    s = Math.min(W, H) * 0.62 / side;
    s = Math.max(s, Math.min(W / size[0], H / size[1]));   // never smaller than the whole crop
    cx = (box[0] + box[2]) / 2; cy = (box[1] + box[3]) / 2;
  }
  let x = W / 2 - cx * s, y = H / 2 - cy * s;
  // Keep the image covering the stage where it can.
  if (size[0] * s >= W) x = Math.min(0, Math.max(W - size[0] * s, x)); else x = (W - size[0] * s) / 2;
  if (size[1] * s >= H) y = Math.min(0, Math.max(H - size[1] * s, y)); else y = (H - size[1] * s) / 2;
  img.style.width = `${size[0]}px`;
  img.style.height = `${size[1]}px`;
  img.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
  return { s, x, y };
}

// ---------------------------------------------------------------------------
// Keep / skip
// ---------------------------------------------------------------------------

let wholeImage = false;
const reasonButtons = [...document.querySelectorAll("#q-reasons button")];
const pickedReasons = () => reasonButtons.filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.reason);
function setReasons(list = []) {
  for (const b of reasonButtons) b.setAttribute("aria-pressed", String(list.includes(b.dataset.reason)));
}
for (const b of reasonButtons) {
  b.onclick = () => b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
}
let reasonsFor = null;   // the face the reason buttons show: they reset when the face changes

function renderQuality() {
  const item = current("q");
  const note = $("q-note");
  for (const id of ["q-skip", "q-unsure", "q-keep", "q-zoom"]) $(id).disabled = !item;
  for (const b of reasonButtons) b.disabled = !item;
  if (item?.key !== reasonsFor) {   // a new face: show the reasons given for it before, if any
    reasonsFor = item?.key ?? null;
    setReasons(state.answered[item?.key]?.reasons);
  }
  $("q-back").disabled = at.q <= 0;
  if (!item) {
    $("q-img").hidden = true; $("q-box").hidden = true; $("q-badge").hidden = true;
    note.hidden = false;
    note.textContent = "All faces in this queue are rated. Make a new queue on the PC (train_pack.py).";
    $("q-meta").textContent = "";
    return;
  }
  note.hidden = true;
  const img = $("q-img");
  const name = wholeImage ? item.whole : item.crop;
  const size = wholeImage ? item.wsize : item.size;
  const box = wholeImage ? item.wbox : item.box;
  img.hidden = false;
  if (!img.src.endsWith(`img/${name}`)) { img.removeAttribute("src"); img.src = `img/${name}`; }
  const { s, x, y } = place($("q-stage"), img, size, box, wholeImage);
  const b = $("q-box");
  b.hidden = !wholeImage;
  Object.assign(b.style, { left: `${x + box[0] * s}px`, top: `${y + box[1] * s}px`,
                           width: `${(box[2] - box[0]) * s}px`, height: `${(box[3] - box[1]) * s}px` });
  const prior = state.answered[item.key] || serverDone[item.key];
  const badge = $("q-badge");
  badge.hidden = false;
  badge.textContent = `${SOURCES[item.origin] || item.origin} · model ${item.qp == null ? "?" : Math.round(item.qp * 100)}`
    + (prior ? ` · was ${(prior.rating || prior) === "good" ? "kept" : "skipped"}` : "");
  $("q-zoom").textContent = wholeImage ? "Face" : "Whole image";
  sourceLink($("q-source"), item);
  $("q-meta").textContent = meta(item);
  tallies();
}

function rate(rating) {
  const item = current("q");
  if (!item) return;
  if (rating === "unsure") {
    if (!state.unsure.includes(item.key)) state.unsure.push(item.key);
    queues.q.push(item);
    persist();
  } else {
    const reasons = rating === "poor" ? pickedReasons() : [];
    answer({ t: "q", key: item.key, rating, ...(reasons.length ? { reasons } : {}) });
    state.unsure = state.unsure.filter((k) => k !== item.key);
  }
  wholeImage = false;
  $("q-stage").classList.remove("flash"); void $("q-stage").offsetWidth; $("q-stage").classList.add("flash");
  advance("q");
}
$("q-keep").onclick = () => rate("good");
$("q-skip").onclick = () => rate("poor");
$("q-unsure").onclick = () => rate("unsure");
$("q-back").onclick = () => { wholeImage = false; back("q"); };
$("q-zoom").onclick = () => { wholeImage = !wholeImage; renderQuality(); };

// Swipe: right keeps, left skips. The image follows the finger and a word says which.
{
  const stage = $("q-stage");
  let start = null;
  const marks = (dx) => {
    const t = Math.min(1, Math.abs(dx) / 90);
    $("q-keep-mark").style.opacity = dx > 0 ? t : 0;
    $("q-skip-mark").style.opacity = dx < 0 ? t : 0;
    $("q-img").style.translate = `${dx}px 0`;
  };
  stage.addEventListener("pointerdown", (e) => {
    if (!current("q")) return;
    start = { x: e.clientX, y: e.clientY, id: e.pointerId };
    try { stage.setPointerCapture(e.pointerId); } catch { /* already released */ }
  });
  stage.addEventListener("pointermove", (e) => {
    if (start?.id === e.pointerId) marks(e.clientX - start.x);
  });
  const end = (e) => {
    if (start?.id !== e.pointerId) return;
    const dx = e.clientX - start.x, dy = e.clientY - start.y;
    start = null;
    marks(0);
    if (Math.abs(dx) > 90 && Math.abs(dx) > 1.5 * Math.abs(dy)) rate(dx > 0 ? "good" : "poor");
    else if (Math.abs(dx) < 8 && Math.abs(dy) < 8) { wholeImage = !wholeImage; renderQuality(); }   // tap: zoom
  };
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", (e) => { start = null; marks(0); });
}

// ---------------------------------------------------------------------------
// Angles: a head over the face, turned to the model's estimate; the answer is where you turn it
// ---------------------------------------------------------------------------

const AXES = ["yaw", "pitch", "roll"];
const LIMITS = { yaw: 180, pitch: 90, roll: 180 };
const HEAD_FILL = 1.6;                   // head view side = this x the face box's long side
// The picture is shown turned by `view` degrees (clockwise) so the face stands upright on the
// screen; `pose` is the head as it looks on the screen. What is saved is the pose in the
// picture itself: the screen turn undone (a turn of the camera, before the YXZ angles).
let pose = { yaw: 0, pitch: 0, roll: 0 };
let view = 0;
let headShown = true;
let shownAngle = null;                   // the face the head and sliders were last set for
let confidence = null;                   // 1..10, optional, like the pose checker's "My angle confidence"

const scale = $("conf-scale");
for (let n = 1; n <= 10; n++) {
  const b = Object.assign(document.createElement("button"), { type: "button", textContent: n });
  b.onclick = () => setConfidence(confidence === n ? null : n);   // tap again to clear
  scale.append(b);
}
function setConfidence(n) {
  confidence = n;
  [...scale.children].forEach((b, i) => b.setAttribute("aria-pressed", i + 1 === n));
  $("conf-value").textContent = n ? `· ${n}/10` : "· optional";
}

const headView = $("head");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.setClearColor(0x000000, 0);
headView.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const light = new THREE.DirectionalLight(0xffffff, 1.6);
light.position.set(2, 3, 5);
scene.add(light);
const con = buildLoomis(1, 0, null);
const head = makeHead3D(con, false);
scene.add(head);
camera.position.set(0, 0, con.viewDistance);
camera.lookAt(0, 0, 0);
let frame = 0;
const draw = () => { frame ||= requestAnimationFrame(() => { frame = 0; setHeadPose(head, pose); renderer.render(scene, camera); }); };
headMeshReady.then(draw);

const deg = (r) => (r * 180) / Math.PI;
// Inverse of anglesToR (R = rotY(-yaw) rotX(-pitch) rotZ(roll)).
function rToAngles(R) {
  const pitch = -deg(Math.asin(Math.max(-1, Math.min(1, -R[1][2]))));
  return { yaw: -deg(Math.atan2(R[0][2], R[2][2])), pitch, roll: deg(Math.atan2(R[1][0], R[1][1])) };
}
// A picture turned clockwise by t degrees on screen turns every head in it by t as well.
const turned = (angles, t) => rToAngles(matMul(rotZ(rad(t)), anglesToR(angles)));
const toScreen = (picturePose) => turned(picturePose, view);
const toPicture = (screenPose) => turned(screenPose, -view);
window.__trainPose = { turned, rToAngles };   // for checking the conversion in a console

const wrap = (v, limit) => (limit === 180 ? ((((v + 180) % 360) + 360) % 360) - 180 : Math.max(-limit, Math.min(limit, v)));
let wasScreen = { yaw: 0, pitch: 0, roll: 0 };   // the estimate, as it looks with the picture turned
function setView(t, item) {
  view = ((((t + 180) % 360) + 360) % 360) - 180;
  if (item) wasScreen = toScreen(item.pose);
}
function setPose(p) {
  pose = { yaw: wrap(p.yaw, 180), pitch: wrap(p.pitch, 90), roll: wrap(p.roll, 180) };
  const item = current("a");
  for (const k of AXES) {
    $(`s-${k}`).value = pose[k];
    const was = item ? wasScreen[k] : null;
    $(`o-${k}`).innerHTML = `${Math.round(pose[k])}°` + (was != null && Math.round(was) !== Math.round(pose[k]) ? `<span class="was">was ${Math.round(was)}°</span>` : "");
  }
  draw();
}
for (const k of AXES) $(`s-${k}`).addEventListener("input", (e) => setPose({ ...pose, [k]: +e.target.value }));

// Face centred in the stage, the picture turned by `view` around it, the head on top.
function layoutAngles() {
  const item = current("a"), stage = $("a-stage"), img = $("a-img");
  if (!item) return;
  const W = stage.clientWidth, H = stage.clientHeight, box = item.box;
  const faceSide = Math.max(box[2] - box[0], box[3] - box[1]);
  const s = Math.min(W, H) * 0.56 / faceSide;
  const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
  Object.assign(img.style, { width: `${item.size[0]}px`, height: `${item.size[1]}px`,
    transform: `translate(${W / 2}px, ${H / 2}px) rotate(${view}deg) scale(${s}) translate(${-cx}px, ${-cy}px)` });
  const side = faceSide * HEAD_FILL * s;
  Object.assign(headView.style, { left: `${W / 2 - side / 2}px`, top: `${H / 2 - side / 2}px`, width: `${side}px`, height: `${side}px` });
  renderer.setSize(Math.round(side), Math.round(side), true);
  headView.hidden = !headShown;
  draw();
}

function renderAngles() {
  const item = current("a");
  const note = $("a-note");
  for (const id of ["a-skip", "a-reset", "a-save", "a-toggle", "turn-cw", "turn-ccw", "turn-180"]) $(id).disabled = !item;
  $("a-back").disabled = at.a <= 0;
  if (!item) {
    $("a-img").hidden = true; headView.hidden = true; $("a-badge").hidden = true;
    note.hidden = false;
    note.textContent = "All faces in this queue are reviewed. Make a new queue on the PC (train_pack.py).";
    $("a-meta").textContent = "";
    return;
  }
  note.hidden = true;
  const img = $("a-img");
  img.hidden = false;
  if (!img.src.endsWith(`img/${item.crop}`)) { img.removeAttribute("src"); img.src = `img/${item.crop}`; }
  const stage = $("a-stage");
  if (item !== shownAngle) {   // a new face: start from its estimate (or what you saved); a resize keeps your turn
    shownAngle = item;
    const prior = state.answered[item.key];
    setView(prior?.view ?? -item.pose.roll, item);   // the estimated roll undone: the face stands upright
    setPose(toScreen(prior?.label || item.pose));
    setConfidence(prior?.confidence ?? null);
  }
  layoutAngles();
  $("a-badge").hidden = false;
  $("a-badge").textContent = `${SOURCES[item.origin] || item.origin}`
    + (item.mode === "random" ? " · Random (test set)" : item.reasons?.length ? ` · ${item.reasons[0]}` : "");
  $("a-badge").classList.toggle("random", item.mode === "random");
  sourceLink($("a-source"), item);
  $("a-meta").textContent = meta(item);
  $("a-toggle").textContent = headShown ? "Hide head" : "Show head";
  tallies();
  renderer.render(scene, camera);
}

$("a-save").onclick = () => {
  const item = current("a");
  if (!item) return;
  const raw = toPicture(pose);
  const label = { yaw: wrap(raw.yaw, 180), pitch: wrap(raw.pitch, 90), roll: wrap(raw.roll, 180) };
  const changed = AXES.some((k) => Math.abs(wrap(label[k] - item.pose[k], 180)) >= 0.5);
  answer({ t: "a", key: item.key, label, predicted: item.pose, changed, view: Math.round(view * 10) / 10,
           ...(confidence ? { confidence } : {}) });
  advance("a");
};
$("a-skip").onclick = () => {
  const item = current("a");
  if (!item) return;
  answer({ t: "a", key: item.key, skip: true });
  advance("a");
};
$("a-reset").onclick = () => {
  const item = current("a");
  if (!item) return;
  setView(-item.pose.roll, item);
  setPose(toScreen(item.pose));
  layoutAngles();
};
$("a-back").onclick = () => back("a");
// Quarter turns of the picture, for a face the model saw the wrong way round: the head stays
// upright on the screen, so the saved roll changes by the turn.
const turnPicture = (t) => { const item = current("a"); if (!item) return; setView(view + t, item); setPose(pose); layoutAngles(); };
$("turn-cw").onclick = () => turnPicture(90);
$("turn-ccw").onclick = () => turnPicture(-90);
$("turn-180").onclick = () => turnPicture(180);
function toggleHead() { headShown = !headShown; headView.hidden = !headShown; $("a-toggle").textContent = headShown ? "Hide head" : "Show head"; }
$("a-toggle").onclick = toggleHead;

// One finger turns (yaw left/right, pitch up/down); two fingers twisting tilt (roll).
{
  const stage = $("a-stage");
  const pointers = new Map();
  let grab = null;
  const twist = () => {
    const [a, b] = [...pointers.values()];
    return Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI;
  };
  const regrab = () => {
    const p = [...pointers.values()][0];
    grab = { pose: { ...pose }, x: p?.x, y: p?.y, angle: pointers.size >= 2 ? twist() : null };
  };
  stage.addEventListener("pointerdown", (e) => {
    if (!current("a")) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { stage.setPointerCapture(e.pointerId); } catch { /* already released */ }
    regrab();
    if (pointers.size === 1) tap = { x: e.clientX, y: e.clientY, t: Date.now() };
    else tap = null;
  });
  stage.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId) || !grab) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size >= 2 && grab.angle != null) {
      let d = twist() - grab.angle;
      d = ((d + 540) % 360) - 180;
      setPose({ ...grab.pose, roll: grab.pose.roll + d });   // follows the fingers (roll + is clockwise)
    } else if (pointers.size === 1) {
      const p = pointers.get(e.pointerId);
      const speed = 180 / Math.max(stage.clientWidth, 260);
      setPose({ ...grab.pose, yaw: grab.pose.yaw + (p.x - grab.x) * speed, pitch: grab.pose.pitch - (p.y - grab.y) * speed });
    }
  });
  let tap = null;   // a quick touch without moving shows the face alone (or the head again)
  const up = (e) => {
    if (tap && pointers.size === 1 && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 8 && Date.now() - tap.t < 350) {
      setPose(grab.pose);
      toggleHead();
    }
    tap = null;
    pointers.delete(e.pointerId);
    if (pointers.size) regrab(); else grab = null;
  };
  stage.addEventListener("pointerup", up);
  stage.addEventListener("pointercancel", up);
}

// ---------------------------------------------------------------------------
// Tabs, sign-in, start
// ---------------------------------------------------------------------------

function render(tab) { if (tab === "q") renderQuality(); else renderAngles(); }

function showTab(tab) {
  state.tab = tab;
  persist();
  $("tab-q").setAttribute("aria-pressed", tab === "q");
  $("tab-a").setAttribute("aria-pressed", tab === "a");
  $("quality").hidden = tab !== "q";
  $("angles").hidden = tab !== "a";
  if (at[tab] < 0) advance(tab); else render(tab);
}
$("tab-q").onclick = () => pack && showTab("q");
$("tab-a").onclick = () => pack && showTab("a");

function showLogin() {
  $("login").hidden = false;
  $("quality").hidden = $("angles").hidden = true;
  $("key").focus();
}
$("login").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("login-error").textContent = "";
  const res = await fetch("api/login", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ key: $("key").value }) }).catch(() => null);
  if (!res) return void ($("login-error").textContent = "No connection. Try again when you're online.");
  if (!res.ok) return void ($("login-error").textContent = (await res.json().catch(() => ({}))).error || "Sign-in failed.");
  $("key").value = "";
  $("login").hidden = true;
  start();
});

async function start() {
  syncNote();
  let res;
  try { res = await fetch("api/pack", { cache: "no-store" }); } catch { res = null; }
  if (res?.status === 401) return showLogin();
  if (!res?.ok) {
    $("quality").hidden = false;
    $("q-note").textContent = res ? ((await res.json().catch(() => ({}))).error || res.statusText)
                                  : "No connection. The page will try again in a moment.";
    setTimeout(start, 8000);
    return;
  }
  const data = await res.json();
  pack = data.pack;
  serverDone = data.done || {};
  // Once sent, the server's record is the one that counts (so a face put back in the queue on the
  // PC comes back here too); answers still waiting to send stay.
  const waiting = new Set([...state.outbox, ...(state.pending?.answers || [])].map((a) => a.key));
  for (const k of Object.keys(state.answered)) if (!waiting.has(k)) delete state.answered[k];
  persist();
  buildQueues();
  showTab(state.tab === "a" ? "a" : "q");
  flush();
}

new ResizeObserver(() => pack && render(state.tab)).observe(document.body);
start();
