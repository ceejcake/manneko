// Phone training page (hyoseong.dev/manneko/train): Keep / skip and angle review from a queue
// picked ahead of time on the PC (deploy/manneko/train_pack.py). Answers wait in localStorage
// until the Worker has them, so a dropped connection (a plane's wifi) loses nothing; the PC
// imports them later (deploy/manneko/train_import.py).
//
// The same page is every pose correction on the PC: manneko.app answers api/pack, api/save and
// img/ itself (manneko/train_page.py), builds the queue on request and writes each answer
// straight into the label files. Such a queue says so in pack.local.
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
  if (pack?.local) flush();                    // this PC: in the label files at once
  else retryTimer = setTimeout(flush, 1200);   // a few answers go together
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
    const said = await res.json().catch(() => ({}));
    for (const a of state.pending.answers) {
      if (a.undo) delete serverDone[a.key];
      else serverDone[a.key] = a;
    }
    if (pack?.local) saidLocally(said, state.pending.answers);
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
  if (pack.local) return void ($("a-tally").textContent = pack.local.tally || "");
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

// This PC only: the queue is built on request, a few faces at a time, so ask for more before it
// runs out. Faces already shown or waiting here are left out of what comes back.
let refilling = false, drained = false;
const packUrl = () => "api/pack" + location.search;
async function refill() {
  if (refilling || drained || pack.local.queue === "direct") return;
  refilling = true;
  try {
    for (let i = 0; i < 40 && (sending || state.pending || state.outbox.length); i++) {
      await flush();   // what was answered must be in the label files before asking again
      if (sending || state.pending) await new Promise((r) => setTimeout(r, 150));
    }
    const res = await fetch(packUrl(), { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const have = new Set([...history.a, ...queues.a].map((i) => i.key));
    const fresh = data.pack.angles.filter((i) => !have.has(i.key));
    pack.local = data.pack.local;
    drained = !fresh.length;
    pack.angles.push(...fresh);
    queues.a.push(...fresh);
  } catch { /* offline: the next answer tries again */ } finally {
    refilling = false;
  }
  if (!current("a") && queues.a.length) { at.a = history.a.length - 1; advance("a"); }
  else render("a");
}

// What this PC's server said about the answers it just saved.
function saidLocally(said, answers) {
  const el = $("a-result");
  el.classList.toggle("warn", Boolean(said.left_out?.length));
  el.textContent = said.note || "";
  if (said.tally) pack.local.tally = said.tally;
  if (pack) tallies();
  if ("BroadcastChannel" in window) {   // an open reference browser shows the correction at once
    const reviews = new BroadcastChannel("face-reviews");
    for (const a of answers) reviews.postMessage(a.key.split(":").pop());
    reviews.close();
  }
}

function advance(tab) {
  if (at[tab] < history[tab].length - 1) at[tab]++;
  else {
    const next = queues[tab].shift();
    if (next) { history[tab].push(next); at[tab] = history[tab].length - 1; }
    else at[tab] = history[tab].length;      // past the end: nothing left
    if (tab === "a" && pack.local && queues.a.length <= 2) refill();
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
let askedUntouched = false;              // a blind head still facing front: probably a slip, so Save asks once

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
// A blind item (a repeat label, this PC only) carries no estimate but its roll, if that: the
// picture stands upright and the head starts facing front, so nothing on screen says which way
// the head was turned before. firstPose: where the head starts, in the picture's own angles.
const firstPose = (item) => item.pose || { yaw: 0, pitch: 0, roll: item.roll || 0 };
const still = (p) => Math.abs(p.yaw) < 0.05 && Math.abs(p.pitch) < 0.05;   // not turned yet
let wasScreen = null;   // the estimate, as it looks with the picture turned; null for a blind item
function setView(t, item) {
  view = ((((t + 180) % 360) + 360) % 360) - 180;
  if (item) wasScreen = item.pose ? toScreen(item.pose) : null;
}
function setPose(p) {
  pose = { yaw: wrap(p.yaw, 180), pitch: wrap(p.pitch, 90), roll: wrap(p.roll, 180) };
  const item = current("a");
  if (askedUntouched && !still(pose)) {   // the head moved: the question is answered
    askedUntouched = false;
    $("a-result").textContent = "";
  }
  for (const k of AXES) {
    $(`s-${k}`).value = pose[k];
    const was = item && wasScreen ? wasScreen[k] : null;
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
    note.textContent = !pack.local ? "All faces in this queue are reviewed. Make a new queue on the PC (train_pack.py)."
      : refilling ? "Loading…" : pack.local.empty;
    $("a-meta").textContent = "";
    if (pack.local) tallies();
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
    // The estimated roll undone: the face stands upright. item.start: the label a face of the
    // reference browser already has, to revise.
    setView(prior?.view ?? -firstPose(item).roll, item);
    setPose(toScreen(prior?.label || item.start || firstPose(item)));
    setConfidence(prior?.confidence ?? item.confidence ?? null);
    askedUntouched = false;
    $("a-skip").textContent = item.blind ? "Cannot tell" : "Skip";
    $("a-hint").textContent = !item.blind ? HINT : item.roll != null ? BLIND_HINT : UNTURNED_HINT;
  }
  layoutAngles();
  $("a-badge").hidden = false;
  $("a-badge").textContent = `${SOURCES[item.origin] || item.origin}`
    + (item.blind ? " · Blind repeat" : item.mode === "random" ? " · Random (test set)" : item.reasons?.length ? ` · ${item.reasons[0]}` : "");
  $("a-badge").classList.toggle("random", item.mode === "random");
  sourceLink($("a-source"), item);
  $("a-meta").textContent = meta(item);
  $("a-toggle").textContent = headShown ? "Hide head" : "Show head";
  tallies();
  renderer.render(scene, camera);
}

const HINT = $("a-hint").textContent;
const BLIND_HINT = "A second look at a face you labeled before. The picture is turned so the face should stand "
  + "upright, and the head starts facing front: your first label and the model's yaw and pitch stay hidden until you "
  + "save. If the face doesn't stand upright, turn the picture with ↺ ↻. Then turn the head to face the way the drawing does.";
const UNTURNED_HINT = "A second look at a face you labeled before. The picture is shown as it is and the head starts "
  + "facing front; your first label and the model's pose stay hidden until you save. Turn the picture with ↺ ↻ if the "
  + "face is sideways, then turn the head to face the way the drawing does.";
// mode: which queue the face came from. This PC's server needs it; the phone import reads it from its pack.
const from = (item) => ({ t: "a", key: item.key, mode: item.mode });
$("a-save").onclick = () => {
  const item = current("a");
  if (!item) return;
  if (item.blind && !askedUntouched && still(pose)) {
    askedUntouched = true;
    $("a-result").classList.add("warn");
    $("a-result").textContent = "The head still faces front. Save again to keep yaw 0° and pitch 0°, or choose Cannot tell.";
    return;
  }
  const raw = toPicture(pose);
  const label = { yaw: wrap(raw.yaw, 180), pitch: wrap(raw.pitch, 90), roll: wrap(raw.roll, 180) };
  const versus = item.pose && { predicted: item.pose, changed: AXES.some((k) => Math.abs(wrap(label[k] - item.pose[k], 180)) >= 0.5) };
  answer({ ...from(item), label, ...versus, view: Math.round(view * 10) / 10,
           ...(item.blind ? { start: item.roll != null ? "roll" : "frontal" } : {}),
           ...(pack.local && item.reasons?.length ? { reasons: item.reasons } : {}),
           ...(confidence ? { confidence } : {}) });
  advance("a");
};
$("a-skip").onclick = () => {
  const item = current("a");
  if (!item) return;
  answer({ ...from(item), skip: true });
  advance("a");
};
$("a-reset").onclick = () => {
  const item = current("a");
  if (!item) return;
  setView(-firstPose(item).roll, item);
  setPose(toScreen(firstPose(item)));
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
  // With a mouse there is one pointer: Shift+drag sweeps the tilt around the middle of the stage.
  const sweep = (p) => {
    const r = stage.getBoundingClientRect();
    return Math.atan2(p.y - (r.top + r.height / 2), p.x - (r.left + r.width / 2)) * 180 / Math.PI;
  };
  const regrab = (shift = false) => {
    const p = [...pointers.values()][0];
    grab = { pose: { ...pose }, x: p?.x, y: p?.y, angle: pointers.size >= 2 ? twist() : null,
             sweep: shift && pointers.size === 1 ? sweep(p) : null };
  };
  stage.addEventListener("wheel", (e) => {
    if (!current("a")) return;
    e.preventDefault();
    setPose({ ...pose, roll: pose.roll + Math.sign(e.deltaY) * (e.shiftKey ? 1 : 3) });
  }, { passive: false });
  stage.addEventListener("pointerdown", (e) => {
    if (!current("a")) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { stage.setPointerCapture(e.pointerId); } catch { /* already released */ }
    regrab(e.shiftKey);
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
    } else if (pointers.size === 1 && grab.sweep != null) {
      const d = ((sweep(pointers.get(e.pointerId)) - grab.sweep + 540) % 360) - 180;
      setPose({ ...grab.pose, roll: grab.pose.roll + d });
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

// A keyboard (the page on a desktop): the pose checker's keys for the head, arrows for Keep / skip.
window.addEventListener("keydown", (e) => {
  if (!pack || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t.matches("input:not([type=range]), textarea, select")) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (t.matches("button, a") && (key === "Enter" || key === " ")) return;   // the button's own click
  const press = (id) => { e.preventDefault(); if (!e.repeat && !$(id).disabled) $(id).click(); };
  if (!$("quality").hidden) {
    const reason = { 1: 0, 2: 1, 3: 2 }[key];
    if (key === "ArrowRight") press("q-keep");
    else if (key === "ArrowLeft") press("q-skip");
    else if (key === "ArrowDown") press("q-unsure");
    else if (key === "z") press("q-zoom");
    else if (key === "Backspace") press("q-back");
    else if (reason != null && current("q")) { e.preventDefault(); reasonButtons[reason].click(); }
    return;
  }
  if ($("angles").hidden || !current("a")) {
    if (key === "Backspace" && !$("angles").hidden) press("a-back");
    return;
  }
  if (e.shiftKey && /^Digit[0-9]$/.test(e.code)) {
    e.preventDefault();
    if (!e.repeat) setConfidence(Number(e.code.slice(-1)) || 10);
    return;
  }
  if (t.matches("input[type=range]") && key.startsWith("Arrow")) return;   // the slider's own keys
  const step = e.shiftKey ? 1 : 5;
  const nudge = { ArrowLeft: ["yaw", -step], ArrowRight: ["yaw", step], ArrowUp: ["pitch", step],
                  ArrowDown: ["pitch", -step], q: ["roll", -step], e: ["roll", step] }[key];
  if (nudge) { e.preventDefault(); setPose({ ...pose, [nudge[0]]: pose[nudge[0]] + nudge[1] }); }
  else if (key === "Enter") press("a-save");
  else if (key === "s") press("a-skip");
  else if (key === "r") press("a-reset");
  else if (key === "h") press("a-toggle");
  else if (key === "[") press("turn-ccw");
  else if (key === "]") press("turn-cw");
  else if (key === "Backspace") press("a-back");
});

// This PC: the header lists its queues instead of the phone's two tabs, and only angles are asked.
function showLocal() {
  const tabs = document.querySelector(".tabs");
  tabs.classList.add("local");
  tabs.setAttribute("aria-label", "Which faces to review");
  tabs.replaceChildren(...pack.local.queues.map((q) => {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: q.label });
    b.setAttribute("aria-pressed", q.id === pack.local.queue);
    b.onclick = () => { location.search = "?queue=" + q.id; };
    return b;
  }));
  $("quality").hidden = true;
  $("angles").hidden = false;
  document.title = "Review poses · Manneko";
  if (at.a < 0) advance("a"); else render("a");
}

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
  try { res = await fetch(packUrl(), { cache: "no-store" }); } catch { res = null; }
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
  if (pack.local) showLocal();
  else showTab(state.tab === "a" ? "a" : "q");
  flush();
}

new ResizeObserver(() => pack && render(pack.local ? "a" : state.tab)).observe(document.body);
start();
