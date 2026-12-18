import "./welcome.js";
import "./tabs.js";
import "./board.js";
import "./report.js";
import { visitorView } from "./visitor-view.js";
import { removals } from "./remove.js";
import { turnBox } from "./orientation.js";
import { qualityControls } from "./quality.js";
import { setupPractice } from "./practice.js";
import { setupTagFilters } from "./tag-filters.js";
import { setupFilterLabels } from "./filter-labels.js";
import { setupTagSearch, tagKey, tagLabel } from "./tag-search.js";
import * as THREE from "three";
import { anglesToR, buildLoomis, buildSphere, disposeGroup, headMeshReady, makeHead3D, setHeadPose } from "./head.js";

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

const DEFAULT_TOLERANCE = { yaw: 10, pitch: 10, roll: 15 };
const DEFAULTS = {
  pose: { yaw: 30, pitch: 0, roll: 0 },
  tol: { ...DEFAULT_TOLERANCE },
  ignoreRoll: true,
  straighten: true,    // turn crops upright by roll (display only)
  rollDefaults: 2, tolDefaults: 2,
  mirror: true,
  style: "loomis",
  sort: "random", confidence: "all", detail: "all", minPixels: "0",
};
const PAGE_SIZE = 120;
const PRESETS = [
  ["Front", { yaw: 0, pitch: 0, roll: 0 }],
  ["3/4 left", { yaw: -35, pitch: 0, roll: 0 }],
  ["3/4 right", { yaw: 35, pitch: 0, roll: 0 }],
  ["Profile left", { yaw: -80, pitch: 0, roll: 0 }],
  ["Profile right", { yaw: 80, pitch: 0, roll: 0 }],
  ["From above", { yaw: 0, pitch: -30, roll: 0 }],
  ["From below", { yaw: 0, pitch: 30, roll: 0 }],
  ["3/4 from above", { yaw: 35, pitch: -25, roll: 0 }],
  ["3/4 from below", { yaw: 35, pitch: 25, roll: 0 }],
];

const settings = loadSettings();

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem("refBrowserSettings") || "{}");
    // "Ignore roll" and "Straighten tilted faces" are on by default (2026-12-13). Saved settings
    // from before then stored both as off: switch them on once, then leave the choice alone.
    if ((saved.rollDefaults || 0) < 2) { saved.straighten = true; saved.ignoreRoll = true; saved.rollDefaults = 2; }
    // Random is the default order from 2026-12-16 (weighted by closeness, confidence and quality:
    // see randomRank). Saved settings from before then hold the old default, Closest angle:
    // switch it once, then leave the choice alone.
    if ((saved.sortDefaults || 0) < 1) { if (!saved.sort || saved.sort === "closest") saved.sort = "random"; saved.sortDefaults = 1; }
    // On 2026-12-17 the default range was ±5° for a few minutes, and visitors then had a saved ±10°
    // moved to ±5° (tolDefaults 1). It is ±10° again: move those back once; ranges people chose stay.
    if ((saved.tolDefaults || 0) < 2) {
      if (saved.tolDefaults === 1 && saved.tol?.yaw === 5 && saved.tol?.pitch === 5) saved.tol = { ...saved.tol, yaw: 10, pitch: 10 };
      saved.tolDefaults = 2;
    }
    return {
      ...DEFAULTS,
      ...saved,
      pose: { ...DEFAULTS.pose, ...saved.pose },
      tol: { ...DEFAULTS.tol, ...saved.tol },
    };
  } catch {
    return structuredClone(DEFAULTS);
  }
}
let saveTimer = null;
function writeSettings() {
  clearTimeout(saveTimer);
  try { localStorage.setItem("refBrowserSettings", JSON.stringify(settings)); } catch { /* ignore */ }
}
function saveSettings() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(writeSettings, 300); // debounced: dragging changes the pose constantly
}
window.addEventListener("pagehide", writeSettings);

const $ = (id) => document.getElementById(id);
const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
// A card's angle as a point, (yaw°, pitch°, roll°): short enough not to be cut off on a tile.
const degrees = (v) => { const n = Math.round(v); return `${n < 0 ? "−" : ""}${Math.abs(n)}°`; };
const anglePoint = (r) => `(${degrees(r.yaw)}, ${degrees(r.pitch)}, ${degrees(r.roll)})`;
const signed = (v) => {
  const n = Math.round(v);
  return `${n > 0 ? "+" : n < 0 ? "−" : ""}${Math.abs(n)}°`;
};

// ---------------------------------------------------------------------------
// Theme (light plate / dark plate)
// ---------------------------------------------------------------------------

const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const themeButton = document.getElementById("theme-toggle");
function paintThemeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  // The button names the action: switch to the other theme.
  document.getElementById("theme-label").textContent = dark ? "Light mode" : "Dark mode";
}
function setTheme(theme, remember) {
  document.documentElement.dataset.theme = theme;
  if (remember) { try { localStorage.setItem("refBrowserTheme", theme); } catch { /* ignore */ } }
  paintThemeButton();
  if (typeof rebuildHead === "function" && scene) rebuildHead();
  drawCoverage();
}
// Light is the default; the system colour scheme is not followed. Dark is opt-in and remembered.
themeButton.addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true));
paintThemeButton();

// A small construction head: outline, centre line (yaw) and brow line (pitch), turned by roll.
// Drawn the same way on figures, in the viewer and in the coverage chart.
function headArcs(yaw, pitch, r) {
  const rx = Math.abs(Math.sin((yaw * Math.PI) / 180)) * r;
  const ry = Math.abs(Math.sin((pitch * Math.PI) / 180)) * r;
  const meridian = rx < 0.35 ? `M0 ${-r}V${r}` : `M0 ${-r}A${rx.toFixed(2)} ${r} 0 0 ${yaw > 0 ? 1 : 0} 0 ${r}`;
  const equator = ry < 0.35 ? `M${-r} 0H${r}` : `M${-r} 0A${r} ${ry.toFixed(2)} 0 0 ${pitch > 0 ? 1 : 0} ${r} 0`;
  // Where the face points: the nose, shown only while it is on the visible side.
  const y = (yaw * Math.PI) / 180, p = (pitch * Math.PI) / 180;
  const nose = Math.cos(y) * Math.cos(p) > -0.2 ? { x: r * Math.sin(y) * Math.cos(p), y: -r * Math.sin(p) } : null;
  return { meridian, equator, nose };
}
function miniHead(r) {
  const { meridian, equator, nose } = headArcs(r.yaw, r.pitch, 8);
  return `<svg class="mini" viewBox="-10 -10 20 20" aria-hidden="true"><g transform="rotate(${Math.round(r.roll)})">
    <circle r="8"/><path d="${meridian}"/><path d="${equator}"/>${nose ? `<circle class="nose" cx="${nose.x.toFixed(2)}" cy="${nose.y.toFixed(2)}" r="1.9"/>` : ""}</g></svg>`;
}

// Angle (degrees) of the rotation between two rotation matrices.
function geodesicDeg(A, B) {
  let tr = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) tr += A[i][j] * B[i][j];
  return (Math.acos(clamp((tr - 1) / 2, -1, 1)) * 180) / Math.PI;
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

let ratings = {}, humanConfidence = {};
let edits = {}, reserved = new Set(), feedbackVersion = "";
const requestFeedback = () => fetch("/api/feedback");
async function refreshFeedback(request = requestFeedback()) {
  const res = await request;
  if (!res.ok) throw new Error("Unable to read pose reviews");
  const data = await res.json();
  const version = JSON.stringify(data);
  if (version === feedbackVersion) return false;
  feedbackVersion = version;
  edits = data.edits;
  if (data.hidden) hiddenFaces = new Set(data.hidden);
  ratings = data.quality ?? {};
  humanConfidence = data.human_confidence ?? {};
  reserved = new Set(data.reserved);
  $("review-total").textContent = `${Object.keys(ratings).length.toLocaleString()} quality ratings · ${Object.keys(edits).length.toLocaleString()} reviewed · Confidence rates the original estimate`;
  return true;
}

let refreshPending = false;
async function syncFeedback() {
  if ($("viewer").open) { refreshPending = true; return; }
  refreshPending = false;
  try {
    if (await refreshFeedback()) {
      lastSignature = "";
      buildPool();
      update(true);
    }
  } catch (e) { $("review-total").textContent = e.message; }
}
window.addEventListener("focus", syncFeedback);
if ("BroadcastChannel" in window) {
  const reviews = new BroadcastChannel("face-reviews");
  reviews.onmessage = syncFeedback;
}
$("review-face").addEventListener("click", () => $("viewer").close());
$("viewer").addEventListener("close", () => { if (refreshPending) syncFeedback(); });
let hiddenFaces = new Set();
// Opened / saved drawings and timed practice (kept in this browser; see practice.js).
// People / colour / style checkboxes and the Expressions dropdown in Filters (see tag-filters.js).
const tagFilters = setupTagFilters({ mount: $("tag-filters"), onChange: () => applyFilters() });
// The search box's tag chips and suggestions, and the viewer's tags (see tag-search.js).
const tagSearch = setupTagSearch({ input: $("search"), getRefs: () => refs.filter((r) => !hiddenFaces.has(r.key)),
  onChange: () => applyFilters() });
const practice = setupPractice({
  $, getMatches: () => matches, openViewer: (i) => openViewer(i),
  // lastSignature: the same drawings may now carry different marks (e.g. after "Forget").
  rebuild: () => { shown = PAGE_SIZE; lastSignature = ""; buildPool(); update(true); }, bandOf: (r) => confidenceBand(r),
});
// Dev: hover + S/K labels a reference for the twitter-likes-sorter quality filter (filter-labels.js).
const filterLabels = setupFilterLabels({
  $, refAt: (i) => matches[i]?.r,
  viewerRef: () => (!$("viewer").open ? null : (run ? undefined : (matches[viewerIndex]?.r ?? undefined))),
});
let refs = [];     // from the server
let pool = [];     // refs plus mirrored copies
let matches = [];
let shown = PAGE_SIZE;

async function loadRefs() {
  // Both requests go out together; the reviews are applied after the references, as before.
  const feedback = requestFeedback();
  feedback.catch(() => {}); // reported by refreshFeedback below
  try {
    const res = await fetch("/api/refs");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    refs = data.refs;
    hiddenFaces = new Set(data.hidden);
    tagFilters.setAvailable(refs);
    await refreshFeedback(feedback);
    $("quality-run").disabled = false;
    $("keep-run").disabled = false;
    $("status").textContent = `${refs.length.toLocaleString()} references`;
    if (!refs.length) showEmptyLibrary(data.source);
  } catch (err) {
    $("status").textContent = `Could not load references: ${err.message}`;
    $("status").classList.add("error");
  }
  buildPool();
  update(true);
  const params = new URLSearchParams(location.search);
  if (refs.length && params.get("quality") === "1") startQuality();
  fillSourcePicker();
  if (refs.length && params.get("keep") === "1") startKeep();
}

function showEmptyLibrary(source) {
  $("empty").hidden = false;
  $("empty").innerHTML = `No references found in <code>${escapeHtml(source)}</code>.<br>
    Build them with the pipeline, then reload this page:<br>
    <code>python -m manneko.pipeline.danbooru_pipeline filter --row-groups 1</code><br>
    <code>python -m manneko.pipeline.danbooru_pipeline sample -n 500</code><br>
    <code>python -m manneko.pipeline.danbooru_pipeline download</code><br>
    <code>python -m manneko.pose.estimate_pose data/images -o data/pose --no-overlays</code><br>
    <code>python -m manneko.pipeline.danbooru_pipeline select</code>`;
}

// How far to turn a picture back so its head sits upright (degrees, clockwise); head_tilt in
// manneko/app.py is the same rule. A roll is a turn about the way the face points. Facing the
// viewer, that is a turn of the picture and levelling the eye line undoes it exactly. Facing
// away to the side, most of it leans the head toward or away from the viewer, which no turn of
// the picture can undo. So this goes from the eye line's tilt (front view) to only the roll's
// own part in the picture plane (side view), by how squarely the face meets the viewer. Yaw and
// pitch never count: at roll 0 it is 0.
function tiltDeg(r) {
  const R = r.R ?? anglesToR(r);
  const facing = R[2][2], roll = r.roll * Math.PI / 180;   // facing: 1 toward the viewer, 0 side-on
  const alone = Math.atan2(2 * Math.sin(roll) * facing, 2 * Math.cos(roll) + (1 - Math.cos(roll)) * (1 - facing ** 2));
  const eye = Math.atan2(R[1][0], R[0][0]);
  const more = Math.atan2(Math.sin(eye - alone), Math.cos(eye - alone));
  return (alone + Math.max(facing, 0) ** 2 * more) * 180 / Math.PI;
}
// Thumbnails are cut from the unmirrored image, so a mirrored entry's tilt is negated back.
function thumbUrl(r) {
  const tilt = settings.straighten ? Math.round((r.mirrored ? -1 : 1) * tiltDeg(r)) : 0;
  return `/thumb/${r.key}.jpg${Math.abs(tilt) >= 3 ? `?tilt=${tilt}` : ""}`;
}

function confidenceBand(r) {
  return r.confidence >= 80 ? "high" : r.confidence >= 60 ? "medium" : "low";
}

function accepts(filter, value) {
  return filter === "all" || filter === value ||
    (filter === "usable" && ["medium", "high"].includes(value));
}

function renderBaseline() {
  const quality = ["high", "medium", "limited", "unknown", "all"];
  const confidence = ["high", "medium", "low", "all"];
  const counts = {};
  for (const r of refs) {
    if (hiddenFaces.has(r.key)) continue;
    for (const q of [r.detail, "all"]) for (const c of [confidenceBand(r), "all"]) {
      const key = q + "/" + c;
      counts[key] = (counts[key] ?? 0) + 1;
    }
  }
  const labels = {high:"High", medium:"Medium", limited:"Limited", unknown:"Unmeasured", all:"All"};
  $("bands").innerHTML = `<table><thead><tr><th>Quality ↓</th><th>High confidence</th><th>Medium confidence</th><th>Low confidence</th><th>All</th></tr></thead>
    <tbody>${quality.map(q => `<tr><th scope="row">${labels[q]}</th>${confidence.map(c => {
      const count = counts[q + "/" + c] ?? 0;
      return `<td><button data-quality="${q}" data-confidence="${c}" ${count ? "" : "disabled"}
        aria-label="${labels[q]} quality, ${c} confidence, ${count} faces">${count.toLocaleString()}</button></td>`;
    }).join("")}</tr>`).join("")}</tbody></table>`;
}

$("bands").onclick = e => {
  const button = e.target.closest("button");
  if (!button) return;
  $("reviews").value = "all";
  $("my-rating").value = "all";
  settings.detail = button.dataset.quality;
  settings.confidence = button.dataset.confidence;
  settings.minPixels = "0";
  $("hiddenOnly").checked = false;
  $("search").value = "";
  $("scope").value = "library";
  applyFilters();
};
$("scope").onchange = () => { shown = PAGE_SIZE; update(true); };

function buildPool() {
  renderBaseline();
  pool = [];
  const ratingFilter = $("my-rating").value;
  const reviewMode = $("reviews").value;
  const useEdits = $("use-edits").checked;
  for (const raw of refs) {
    if (ratingFilter !== "all" && (ratings[raw.key] ?? "unrated") !== ratingFilter) continue;
    const edit = edits[raw.key];
    if (reviewMode === "done" && !edit) continue;
    if (reviewMode === "unsure" && !(humanConfidence[raw.key] <= 4)) continue;
    if (reviewMode === "unscored" && (!edit || humanConfidence[raw.key])) continue;
    if (reviewMode === "todo" && (edit || reserved.has(raw.key))) continue;
    const r = edit && useEdits ? { ...raw, ...edit, original:raw } : raw;
    if (!practice.accepts(r) || !tagFilters.accepts(r)) continue;
    if (hiddenFaces.has(r.key) !== $("hiddenOnly").checked ||
        !accepts(settings.confidence, confidenceBand(r)) || !accepts(settings.detail, r.detail) ||
        (r.metrics?.[0] ?? 0) < Number(settings.minPixels)) continue;
    // R (the rotation matrix) is filled in on first use: most of the pool never needs one.
    pool.push({ ...r, mirrored: false });
    // A horizontal flip negates yaw and roll; pitch is unchanged.
    if (settings.mirror) pool.push({ ...r, yaw: wrap(-r.yaw), roll: wrap(-r.roll), mirrored: true });
  }
  drawCoverage();
}

function computeMatches() {
  const p = settings.pose;
  const t = settings.tol;
  const query = $("search").value.trim().toLowerCase();
  const target = anglesToR(p);
  const best = new Map(); // one entry per face: the closer of original / mirrored

  const allAngles = $("scope").value === "library";
  for (const r of pool) {
    if (allAngles) {
      if (r.mirrored) continue;
    } else {
      if (Math.abs(wrap(r.yaw - p.yaw)) > t.yaw) continue;
      if (Math.abs(r.pitch - p.pitch) > t.pitch) continue;
      if (!settings.ignoreRoll && Math.abs(wrap(r.roll - p.roll)) > t.roll) continue;
    }
    if (query && !`${r.artist} ${r.characters} ${r.copyrights ?? ""}`.toLowerCase().includes(query)) continue;
    if (!tagSearch.matches(r)) continue;
    const R = settings.ignoreRoll ? anglesToR({ yaw: r.yaw, pitch: r.pitch, roll: p.roll }) : (r.R ??= anglesToR(r));
    const dist = geodesicDeg(target, R);
    const prev = best.get(r.key);
    if (!prev || dist < prev.dist) best.set(r.key, { r, dist });
  }

  matches = [...best.values()];
  if (settings.sort === "fit") matches.sort((a, b) => b.r.confidence - a.r.confidence || a.dist - b.dist);
  else if (settings.sort === "uncertain") matches.sort((a,b) => a.r.confidence - b.r.confidence || a.dist - b.dist);
  else if (settings.sort === "largest") matches.sort((a,b) => (b.r.metrics?.[0] ?? 0) - (a.r.metrics?.[0] ?? 0) || a.dist - b.dist);
  else if (settings.sort === "random") matches.sort((a, b) => randomRank(a) - randomRank(b));
  else if (settings.sort === "fresh") matches.sort(practice.freshOrder(randomRank));
  else matches.sort((a, b) => a.dist - b.dist);
}

// Random order: each face draws a random number once per page load (or per Shuffle), so the
// order is new every visit but stays put while you look. Its rank is draw / weight, so heavier
// faces tend to come first (weighted sampling without replacement, Efraimidis & Spirakis); a face
// of weight 1 comes before one of weight 0.4 about 2.5 times as often. Nothing is hidden. The
// weight multiplies three things, the first two stronger than the third:
//   closeness   how near the face is to the chosen angle: a bell curve over the angle between
//               them, a third of the range wide (±10° yaw and pitch -> 3.3°). Within that a face
//               loses at most 40%; 7° off it counts about a tenth, 10° off about a hundredth.
//               Steep angles need this most: faces get rarer away from level, so most of a ±10°
//               range sits at its level edge. In "All angles" every face counts the same here;
//   confidence  how sure the pose reading is: high 1, medium 0.3, low 0.1 (the card bands);
//   quality     the quality model's score (r.qp, 0 poor .. 1 good), in steps of at most 2.5x.
// So the angle decides first, and quality picks among the many faces that are about as close.
const QUALITY_WEIGHTS = [[0.8, 1], [0.7, 0.4], [0.5, 0.15]];   // [lowest score, weight]
const WEIGHT_BELOW = 0.05, WEIGHT_UNSCORED = 0.4;
const CONFIDENCE_WEIGHTS = { high: 1, medium: 0.3, low: 0.1 };
function qualityWeight(qp) {
  if (qp == null) return WEIGHT_UNSCORED;
  for (const [floor, weight] of QUALITY_WEIGHTS) if (qp >= floor) return weight;
  return WEIGHT_BELOW;
}
function closenessWeight(dist) {
  if ($("scope").value === "library") return 1;
  const width = Math.max(2, (settings.tol.yaw + settings.tol.pitch) / 6);
  return Math.exp(-0.5 * (dist / width) ** 2);
}
const randomDraws = new Map();
function randomRank(m) {
  let draw = randomDraws.get(m.r.key);
  if (draw === undefined) {
    draw = -Math.log(1 - Math.random());
    randomDraws.set(m.r.key, draw);
  }
  return draw / (qualityWeight(m.r.qp) * closenessWeight(m.dist) * CONFIDENCE_WEIGHTS[confidenceBand(m.r)]);
}

// ---------------------------------------------------------------------------
// Results grid
// ---------------------------------------------------------------------------

let lastSignature = "";
let renderTimer = null;
let lastRender = 0;

// Recompute + re-render, throttled while dragging.
// While the head is being dragged, only the readouts, head and chart follow the pointer;
// the grid waits for the release (endDrag calls update(true)), so it doesn't churn.
let holdGrid = false;
function update(immediate = false) {
  syncControls();
  drawCoverage();
  if (holdGrid && !immediate) { clearTimeout(renderTimer); return; }
  const run = () => {
    lastRender = performance.now();
    computeMatches();
    renderGrid();
  };
  clearTimeout(renderTimer);
  if (immediate || performance.now() - lastRender > 120) run();
  else renderTimer = setTimeout(run, 120);
}

function renderGrid() {
  const total = matches.length;
  for (const b of $("bands").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", $("my-rating").value === "all" && $("reviews").value === "all" && $("scope").value === "library" && !Number(settings.minPixels) &&
      !$("hiddenOnly").checked && !$("search").value && !tagSearch.active() && settings.detail === b.dataset.quality &&
      settings.confidence === b.dataset.confidence ? "true" : "false");
  }
  const showing = Math.min(shown, total);
  $("result-count").textContent = !refs.length
    ? "No references loaded"
    : total
      ? `Figures 1–${showing.toLocaleString()} of ${total.toLocaleString()}`
      : "No figures at this angle";
  $("more").hidden = shown >= total;
  $("more").textContent = `Show more (${(total - shown).toLocaleString()} left)`;
  if (!total) {
    const tips = ["widen the range"];
    if (!settings.mirror) tips.push("include mirrored images");
    if (filtersActive()) tips.push("clear filters");
    $("grid").innerHTML = refs.length
      ? `<div class="empty"><h3>No drawings match</h3>
        <p>Try to ${tips.join(", or ")}. In the chart, bigger heads mark angles with more drawings: click one to jump there.</p></div>`
      : "";
    cards.clear();
    lastSignature = "(empty)";
    return;
  }

  const visible = matches.slice(0, shown);
  const signature = visible.map((m) => cardId(m.r)).join(",");
  if (signature === lastSignature) {
    // Same cards: just refresh the distance badges.
    [...$("grid").children].forEach((card, i) => {
      card.querySelector(".dist").textContent = `Δ ${visible[i].dist.toFixed(0)}°`;
    });
  } else {
    lastSignature = signature;
    renderCards(visible);
  }
}

// Cards are kept from one render to the next. A drawing that is still shown keeps its element
// (moved to its new place and renumbered), so its thumbnail is not fetched and decoded again;
// "Show more" only adds the new cards. A card is rebuilt when anything else about it changed.
const cards = new Map(); // cardId -> { node, html }
const cardId = (r) => `${r.key}${r.mirrored ? "m" : ""}`;
const cardMaker = document.createElement("template");

function renderCards(visible) {
  const grid = $("grid");
  const html = visible.map((m) => cardHtml(m.r));
  const ids = visible.map((m) => cardId(m.r));
  const nodes = ids.map((id, i) => (cards.get(id)?.html === html[i] ? cards.get(id).node : null));
  // Parse all the new cards in one go.
  const fresh = nodes.flatMap((node, i) => (node ? [] : [i]));
  cardMaker.innerHTML = fresh.map((i) => html[i]).join("");
  [...cardMaker.content.children].forEach((node, k) => { nodes[fresh[k]] = node; });

  // Take out what is no longer shown, then put the rest in order, moving only what is out of place.
  const kept = new Set(nodes);
  for (const el of [...grid.children]) if (!kept.has(el)) el.remove();
  cards.clear();
  let at = grid.firstElementChild;
  nodes.forEach((node, i) => {
    placeCard(node, visible[i], i);
    cards.set(ids[i], { node, html: html[i] });
    if (node === at) at = at.nextElementSibling;
    else grid.insertBefore(node, at);
  });
}

const CHECK_SVG = `<svg class="reviewed" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6.5 5 9.2 10 3"/></svg>`;

// Everything about a card that does not depend on its place in the grid; placeCard adds the rest.
function cardHtml(r) {
  const band = confidenceBand(r);
  return `<button class="card${practice.cardClass(r)}${filterLabels.cardClass(r)}">
    <div class="thumb">
      <img loading="lazy" decoding="async" src="${thumbUrl(r)}" class="${r.mirrored ? "mirrored" : ""}" alt="">
      ${r.mirrored ? '<span class="mark mirror">Mirrored</span>' : ""}
      ${r.profile_points ? `<span class="mark profile">${r.profile_points} landmarks</span>` : ""}
      ${practice.cardMarks(r)}
      ${filterLabels.cardMark(r)}
    </div>
    <div class="cap">
      <span class="fig"></span>
      <span class="artist" title="${escapeHtml(r.characters)}">${escapeHtml(r.artist || "unknown artist")}</span>
      <span class="sw sw-${band}" title="${band} confidence · ${r.confidence}/100"></span>
    </div>
    <div class="byline">${edits[r.key] ? CHECK_SVG : ""}<span class="ang" title="Yaw, pitch, roll">${anglePoint(r)}</span>
      <span class="px"><span class="dist" title="Degrees from your angle"></span>${r.metrics ? " · " + r.metrics[0] + " px" : ""}</span></div>
    ${humanConfidence[r.key] ? `<div class="personal">My angle confidence · ${Number(humanConfidence[r.key])}/10</div>` : ""}
    ${ratings[r.key] ? `<div class="personal">My rating · ${escapeHtml(ratings[r.key])}</div>` : ""}
  </button>`;
}

// The figure number, distance and spoken label: what changes when a card moves.
function placeCard(card, { r, dist }, i) {
  card.dataset.index = i;
  card.setAttribute("aria-label", `Figure ${i + 1}: yaw ${signed(r.yaw)}, pitch ${signed(r.pitch)}, roll ${signed(r.roll)}, ` +
    `${Math.round(dist)}° from your angle, ${confidenceBand(r)} confidence, by ${r.artist || "unknown artist"}${r.mirrored ? ", mirrored" : ""}`);
  card.querySelector(".fig").textContent = `Fig. ${i + 1}`;
  card.querySelector(".dist").textContent = `Δ ${dist.toFixed(0)}°`;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

$("grid").addEventListener("click", (e) => {
  const card = e.target.closest(".card");
  if (card) openViewer(+card.dataset.index);
});
$("more").onclick = () => { shown += PAGE_SIZE; renderGrid(); };
$("search").addEventListener("input", () => { shown = PAGE_SIZE; update(true); });
$("sort").addEventListener("change", (e) => { settings.sort = e.target.value; shown = PAGE_SIZE; saveSettings(); update(true); });
$("shuffle").onclick = () => {
  randomDraws.clear();
  shown = PAGE_SIZE;
  update(true);
  $("grid").scrollIntoView({ block: "start" });
};

// ---------------------------------------------------------------------------
// Viewer
// ---------------------------------------------------------------------------

let viewerIndex = -1;
let viewerStep = 1; // which way you last stepped: the drawing after this one is fetched ahead
let run = null, imageReady = false, ratingsChanged = false;
let keepMode = null; // "model" or "detail" while the Keep / skip queue runs
const keepTally = { keep: 0, skip: 0 };
const quality = qualityControls((key, value) => {
  if (value) ratings[key] = value; else delete ratings[key];
  ratingsChanged = true;
  feedbackVersion = "";
  if (run && value && run[viewerIndex]?.r.key === key) stepQuality();
});

function startQuality() {
  const items = refs.filter(r => !hiddenFaces.has(r.key) && !ratings[r.key] && r.metrics)
    .map(r => ({r, dist:0}));
  if (!items.length) {
    $("status").textContent = "No unrated visible crops left.";
    return;
  }
  shuffle(items);
  run = items;
  openViewer(0);
}
function shuffle(items) {
  for (let i = items.length-1; i > 0; i--) {
    const j = Math.floor(Math.random()*(i+1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

// Keep / skip: one arrow key per face, saved as a Good or Poor overall rating for the quality
// model (`hq quality`). "Keep" means a good reference: the face is clear and well shown, not only
// well drawn. Once the model is trained the queue asks about the faces scored nearest KEEP_EDGE,
// the cut where the site starts showing a face; before that, medium-detail faces, where the
// hand-made detail rule is least sure.
const KEEP_EDGE = 0.7;
const KEEP_BAND = 0.15;     // faces scored within this of KEEP_EDGE are the edge cases
const KEEP_MIN_POOL = 300;  // a narrow band is topped up with the next-nearest faces
const KEEP_EXPLORE = 5;     // every 5th face is any face, so the model sees the whole range
// Where a face comes from: danbooru, pixiv, osu or twitter (the server's sources.csv).
const sourceOf = r => r.origin || "danbooru";
const SOURCE_NAMES = { danbooru: "Danbooru", pixiv: "pixiv", osu: "osu!", twitter: "Twitter" };
function fillSourcePicker() {
  const present = [...new Set(refs.map(sourceOf))].sort();
  const pick = $("keep-source");
  pick.innerHTML = `<option value="mixed">${present.length > 1 ? "All, taking turns" : "All"}</option>`
    + (present.length > 1 ? present.map(s => `<option value="${s}">${SOURCE_NAMES[s] || s} only</option>`).join("") : "");
  const saved = localStorage.getItem("keepSource");
  pick.value = present.includes(saved) ? saved : "mixed";
}

function startKeep() {
  const source = $("keep-source").value;
  localStorage.setItem("keepSource", source);
  const open = refs.filter(r => !hiddenFaces.has(r.key) && !ratings[r.key] && r.metrics
    && (source === "mixed" || sourceOf(r) === source));
  const modelled = open.filter(r => r.qp != null);
  keepMode = modelled.length ? "model" : "detail";
  let edge;
  if (keepMode === "model") {
    const byDistance = modelled.sort((a, b) => Math.abs(a.qp - KEEP_EDGE) - Math.abs(b.qp - KEEP_EDGE));
    const inBand = byDistance.filter(r => Math.abs(r.qp - KEEP_EDGE) <= KEEP_BAND).length;
    edge = byDistance.slice(0, Math.max(inBand, KEEP_MIN_POOL));
  } else {
    edge = open.filter(r => r.detail === "medium");
  }
  // Random order inside the edge pool, taking turns between the sources when mixed, with a face
  // from anywhere every KEEP_EXPLORE-th turn.
  const bySource = [...new Set(edge.map(sourceOf))].map(k => shuffle(edge.filter(r => sourceOf(r) === k)));
  const edgeOrder = [];
  for (let i = 0; bySource.some(l => i < l.length); i++)
    for (const l of bySource) if (i < l.length) edgeOrder.push(l[i]);
  // The random picks come from the whole pool (an early model can score nearly every face
  // inside the band); a face is only ever queued once.
  const anywhere = shuffle([...open]), placed = new Set(), items = [];
  const add = r => { if (!placed.has(r.key)) { placed.add(r.key); items.push(r); } };
  for (let i = 0; i < edgeOrder.length; i++) {
    if (i % KEEP_EXPLORE === KEEP_EXPLORE - 1)
      while (anywhere.length) { const r = anywhere.pop(); if (!placed.has(r.key)) { add(r); r._random = true; break; } }
    add(edgeOrder[i]);
  }
  if (!items.length) {
    keepMode = null;
    $("status").textContent = "No unrated faces left for Keep / skip.";
    return;
  }
  run = items.map(r => ({r, dist:0, edge: !r._random}));
  for (const r of items) delete r._random;
  openViewer(0);
}
function keepRate(rating) {
  const r = run?.[viewerIndex]?.r;
  if (!r) return;
  const was = ratings[r.key];
  ratings[r.key] = rating;
  ratingsChanged = true;
  feedbackVersion = "";
  if (was !== rating) {
    if (was === "good") keepTally.keep--; else if (was === "poor") keepTally.skip--;
    if (rating === "good") keepTally.keep++; else keepTally.skip++;
  }
  // Saved in the background so the next face shows at once; a failure puts the face back.
  fetch("/api/quality", { method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({ key: r.key, rating, via: "keep" }) })
    .then(async res => { if (!res.ok) throw new Error((await res.json()).error || res.statusText); })
    .catch(err => {
      if (was) ratings[r.key] = was; else delete ratings[r.key];
      if (rating === "good") keepTally.keep--; else keepTally.skip--;
      $("keep-status").textContent = `Could not save ${r.key}: ${err.message}`;
      $("keep-status").classList.add("error");
    });
  stepQuality();
}
function stepQuality() {
  if (!run) return;
  if (viewerIndex+1 < run.length) openViewer(viewerIndex+1);
  else $("viewer").close();
}
$("quality-run").onclick = startQuality;
$("keep-run").onclick = startKeep;
$("keep-source").onchange = () => { $("keep-source").blur(); startKeep(); };
$("keep-yes").onclick = () => keepRate("good");
$("keep-no").onclick = () => keepRate("poor");
$("keep-unsure").onclick = () => stepQuality();
$("keep-back").onclick = () => { if (viewerIndex > 0) openViewer(viewerIndex-1); };
$("quality-back").onclick = () => { if (!quality.busy && viewerIndex > 0) openViewer(viewerIndex-1); };
$("quality-skip").onclick = () => { if (!quality.busy) stepQuality(); };
// The viewer's names and tags: each adds a filter chip (tag-search.js) and closes the viewer, so the
// grid shows the faces that share it. "Show all tags" lists the picture's Haruka tags, and stays
// open from face to face once opened.
let viewerFace = null;
let allTagsOpen = false;
const tagButton = (name) => `<button type="button" class="v-tag" data-tag="${escapeHtml(tagKey(name))}">${escapeHtml(tagLabel(tagKey(name)))}</button>`;
// A comma stays with the name before it, so a wrapped line never starts with one.
const tagButtons = (names) => {
  const list = String(names).split(/\s+/).filter(Boolean);
  return list.map((n, i) => `<span class="v-name">${tagButton(n)}${i < list.length - 1 ? "," : ""}</span>`).join(" ");
};

async function showAllTags(r) {
  const more = $("v-more"), box = $("v-tags");
  if (!more) return;
  more.setAttribute("aria-expanded", String(allTagsOpen));
  box.hidden = !allTagsOpen;
  if (!allTagsOpen) { more.textContent = "Show all tags"; return; }
  more.textContent = "Loading tags…";
  const tags = await tagSearch.tagsOf(r.id);
  if (viewerFace !== r || !allTagsOpen) return;   // moved on while the tags loaded
  more.textContent = "Show fewer tags";
  const own = new Set([r.artist, ...String(r.characters ?? "").split(/\s+/), ...String(r.copyrights ?? "").split(/\s+/)].map(tagKey));
  const rest = (tags || []).filter((t) => !own.has(t.key));
  box.innerHTML = rest.length ? rest.map((t) => tagButton(t.key)).join("")
    : `<p class="note">${tags ? "No other tags for this picture." : "Tags aren't available for this picture."}</p>`;
}

$("viewer-meta").addEventListener("click", (e) => {
  const tag = e.target.closest(".v-tag");
  if (tag) {
    $("viewer").close();
    const filters = $("search").closest("details");
    if (filters) filters.open = true;
    tagSearch.add(tag.dataset.tag);
    return;
  }
  if (e.target.closest("#v-more") && viewerFace) {
    allTagsOpen = !allTagsOpen;
    showAllTags(viewerFace);
  }
});

$("viewer").addEventListener("close", () => {
  run = null;
  keepMode = null;
  quality.show(null);
  if (ratingsChanged) {
    ratingsChanged = false;
    lastSignature = "";
    buildPool();
    update(true);
    syncFeedback();
  }
});

function openViewer(i) {
  const m = (run ?? matches)[i];
  if (!m) return;
  viewerStep = $("viewer").open && i < viewerIndex ? -1 : 1;
  viewerIndex = i;
  const { r, dist } = m;
  imageReady = false;
  quality.show(null);
  $("viewer").classList.toggle("quality-run", !!run);
  $("viewer").classList.toggle("keep-run", !!keepMode);
  $("quality-tools").hidden = !run || !!keepMode;
  $("keep-tools").hidden = !keepMode;
  if (keepMode) {
    const pick = ratings[r.key];
    $("keep-progress").textContent = `${i+1} of ${run.length.toLocaleString()} · ${keepTally.keep} kept · ${keepTally.skip} skipped`
      + ` · ${SOURCE_NAMES[sourceOf(r)] || sourceOf(r)}`
      + (keepMode === "model" ? ` · model score ${r.qp != null ? r.qp.toFixed(2) : "none"}${run[i].edge ? "" : " (random pick)"}`
        : run[i].edge ? " · medium detail (no quality model yet)" : " · random pick")
      + (pick ? ` · this face: ${pick === "good" ? "kept" : pick === "poor" ? "skipped" : pick}` : "");
    $("keep-back").disabled = i === 0;
  } else if (run) {
    $("quality-back").disabled = i === 0;
    $("quality-progress").textContent = `${i+1} of ${run.length.toLocaleString()} · Shuffled library · Skip defers this face`;
  }
  showImage(r);
  viewerFace = r;
  // The viewer's Report button (report.js) reports the face on screen.
  $("viewer").dispatchEvent(new CustomEvent("viewerface", { detail: r }));
  const band = confidenceBand(r);
  $("viewer-angles").innerHTML = `<div class="v-angle">${miniHead(r)}
      <div class="v-nums">Y${signed(r.yaw)} P${signed(r.pitch)} R${signed(r.roll)}</div></div>
    <p class="v-delta"><b>${dist.toFixed(1)}°</b> from your angle${r.mirrored ? " · shown mirrored" : ""}</p>`;
  $("viewer-meta").innerHTML = `<div class="artist">${r.artist ? tagButton(r.artist) : "unknown artist"}</div>
    ${r.characters ? `<div class="sub">${tagButtons(r.characters)}</div>` : ""}
    ${r.copyrights ? `<div class="sub">${tagButtons(r.copyrights)}</div>` : ""}
    <button type="button" class="btn quiet v-more" id="v-more" aria-expanded="false" aria-controls="v-tags">Show all tags</button>
    <div class="v-tags" id="v-tags" hidden></div>
    <div class="v-conf"><span class="sw sw-${band}"></span>${band[0].toUpperCase() + band.slice(1)} pose confidence · ${r.detail} reference quality</div>
    ${r.profile_points ? `<p class="note">Profile estimate from ${r.profile_points} visible landmarks. The angle may be less precise.</p>` : ""}`;
  if (allTagsOpen) showAllTags(r);
  $("viewer-diag").innerHTML = `<div>Pose confidence ${r.confidence}/100${r.reasons.length ? " · " + escapeHtml(r.reasons.join(" · ")) : ` · ${r.points ?? "?"} landmarks`}</div>
    ${r.metrics ? `<div>${r.metrics[0]} px short side · ${r.metrics[1]}% of image · edge score ${r.metrics[2].toFixed(1)}${r.metrics[3] != null ? ` · sharpness ${Math.round(r.metrics[3])}` : ""}</div>` : ""}
    <div>${r.fitted ? "Fitted" : "Original"} template · fit error ${r.fit_error.toFixed(3)}</div>`;
  const review = $("review-face");
  review.hidden = reserved.has(r.key);
  review.href = "train.html?review=" + encodeURIComponent(r.key);
  review.textContent = edits[r.key] ? "Edit review" : "Review pose";
  if (edits[r.key]) {
    const describe = a => `Y${signed(r.mirrored ? -a.yaw : a.yaw)} P${signed(a.pitch)} R${signed(r.mirrored ? -a.roll : a.roll)}`;
    const original = r.original ?? refs.find(x => x.key === r.key);
    $("viewer-diag").insertAdjacentHTML("afterbegin", `<div>Estimated ${describe(original)} · Reviewed ${describe(edits[r.key])}</div><div>My angle confidence · ${humanConfidence[r.key] ? Number(humanConfidence[r.key]) + "/10" : "Unrated"}</div>`);
  } else if (reserved.has(r.key)) {
    $("viewer-diag").insertAdjacentHTML("afterbegin", "<div>Reserved for random evaluation</div>");
  }
  $("visibility").textContent = hiddenFaces.has(r.key) ? "Restore face" : "Remove & next (X)";
  // osu! backgrounds come from local song folders: no page to open.
  const sourceUrl = r.url || (sourceOf(r) === "danbooru" ? `https://danbooru.donmai.us/posts/${r.id}` : "");
  $("viewer-link").hidden = !sourceUrl;
  $("viewer-link").href = sourceUrl;
  $("viewer-link").textContent = `Open on ${{ danbooru: "Danbooru", pixiv: "pixiv", osu: "osu!", twitter: "X" }[sourceOf(r)] || "the source"}`;
  if (run) $("viewer-angles").textContent = keepMode ? "Keep as a reference? Is the face clear and well shown?"
    : "Rate this face as a drawing reference";
  if (!$("viewer").open) $("viewer").showModal();
  if (!run) {
    practice.opened(r, i);
    cards.delete(cardId(r)); // practice marks the card as opened itself: rebuild it on the next render
  }
}

// Zoom & pan: the image sits in #viewer-canvas at natural size, positioned with
// translate(x, y) scale(s). Mirrored images are flipped inside the canvas, so only
// the face box needs flipping.
const stageEl = $("viewer-stage");
const canvasEl = $("viewer-canvas");
const imgEl = $("viewer-img");
const zoom = { s: 1, x: 0, y: 0, w: 0, h: 0, fit: 1, face: null, mode: "face" };
const MAX_NATURAL_ZOOM = 6; // how far past 100% you can zoom in

function applyZoom() {
  canvasEl.style.transform = `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.s})`;
}

function viewRegion(x0, y0, x1, y1, maxScale) {
  const W = stageEl.clientWidth, H = stageEl.clientHeight;
  zoom.s = clamp(Math.min(W / (x1 - x0), H / (y1 - y0)), zoom.fit, maxScale);
  // Center on the region, but don't leave empty space at the edges when the image can fill the view.
  const fitAxis = (center, size, view) => {
    const scaled = size * zoom.s;
    return scaled <= view ? (view - scaled) / 2 : clamp(view / 2 - center * zoom.s, view - scaled, 0);
  };
  zoom.x = fitAxis((x0 + x1) / 2, zoom.w, W);
  zoom.y = fitAxis((y0 + y1) / 2, zoom.h, H);
  applyZoom();
}

function zoomFit() {
  zoom.mode = "fit";
  viewRegion(0, 0, zoom.w, zoom.h, zoom.fit);
}

function zoomFace() {
  if (!zoom.face) return zoomFit();
  zoom.mode = "face";
  const [x0, y0, x1, y1] = zoom.face;
  const size = Math.max(x1 - x0, y1 - y0) * 1.9; // face plus hair
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2 - size * 0.05;
  viewRegion(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, Math.max(zoom.fit, 3));
}

let viewerTurns = 0;
function orientViewer(r, turns, whole = false) {
  const w = imgEl.naturalWidth, h = imgEl.naturalHeight;
  viewerTurns = (turns + 4) % 4;
  zoom.w = viewerTurns % 2 ? h : w;
  zoom.h = viewerTurns % 2 ? w : h;
  canvasEl.style.width = `${zoom.w}px`;
  canvasEl.style.height = `${zoom.h}px`;
  zoom.fit = Math.min(stageEl.clientWidth / zoom.w, stageEl.clientHeight / zoom.h);
  const b = r.bbox;
  const box = b && r.mirrored ? [w-b[2],b[1],w-b[0],b[3]] : b;
  zoom.face = turnBox(box,w,h,viewerTurns);
  // Straighten: turn the picture about the face so the head sits upright (roll only). Off
  // while you turn the view by hand, so the quarter-turn buttons mean what they say.
  const tilt = settings.straighten && !viewerTurns && zoom.face ? tiltDeg(r) : 0;
  let straight = "";
  if (Math.abs(tilt) >= 3) {
    const fx = (zoom.face[0] + zoom.face[2]) / 2 - w / 2, fy = (zoom.face[1] + zoom.face[3]) / 2 - h / 2;
    straight = `translate(${fx}px, ${fy}px) rotate(${-tilt}deg) translate(${-fx}px, ${-fy}px) `;
  }
  imgEl.style.transform = `${straight}translate(${(zoom.w-w)/2}px, ${(zoom.h-h)/2}px) rotate(${viewerTurns*90}deg) scaleX(${r.mirrored ? -1 : 1})`;
  $("turn-straight").setAttribute("aria-pressed", String(!!settings.straighten));
  $("turn-original").disabled = !viewerTurns;
  if (whole) zoomFit(); else zoomFace();
}

function turnViewer(delta) {
  if (!imageReady) return;
  const r = (run ?? matches)[viewerIndex].r;
  orientViewer(r, delta ? viewerTurns + delta : 0, zoom.mode === "fit");
}
$("turn-left").onclick = () => turnViewer(-1);
$("turn-right").onclick = () => turnViewer(1);
$("turn-original").onclick = () => turnViewer(0);
function setStraighten(on) {
  settings.straighten = on;
  saveSettings();
  $("straighten").checked = on;
  lastSignature = "";            // thumbnails change even though the same cards are shown
  renderGrid();
  if ($("viewer").open && imageReady) turnViewer(0);
}
$("turn-straight").onclick = () => setStraighten(!settings.straighten);
$("straighten").addEventListener("change", (e) => setStraighten(e.target.checked));

const imageUrl = (r) => `/image/${r.id}`;
// While one drawing is on screen, the next one in the direction you are stepping is fetched,
// so arrow keys and timed practice don't wait for the network.
const ahead = new Image();
function fetchAhead() {
  const next = (run ?? matches)[viewerIndex + viewerStep];
  if (next && $("viewer").open) ahead.src = imageUrl(next.r);
}

function showImage(r) {
  const url = imageUrl(r);
  const layout = () => {
    orientViewer(r, 0);
    canvasEl.style.visibility = "visible";
    imageReady = true;
    if (!keepMode) quality.show(r.key, ratings[r.key], !!run);
    imgEl.onerror = null;
    fetchAhead();
  };
  imgEl.className = r.mirrored ? "mirrored" : "";
  canvasEl.style.visibility = "hidden";
  // Not requestAnimationFrame: it's paused in background tabs, which left the image hidden.
  // A microtask runs after openViewer() has opened the dialog, so the stage has its size.
  if (imgEl.getAttribute("src") === url && imgEl.complete && imgEl.naturalWidth) {
    queueMicrotask(layout);
  } else {
    imgEl.onerror = () => { $("viewer-angles").textContent = "Image unavailable. Skip or close."; };
    imgEl.onload = layout;
    imgEl.src = url;
  }
}

stageEl.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (!zoom.w) return;
  const rect = stageEl.getBoundingClientRect();
  const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
  const s = clamp(zoom.s * Math.exp(-e.deltaY * 0.0015), zoom.fit * 0.5, Math.max(zoom.fit, MAX_NATURAL_ZOOM));
  const k = s / zoom.s;
  zoom.x = cx - (cx - zoom.x) * k; // keep the point under the cursor fixed
  zoom.y = cy - (cy - zoom.y) * k;
  zoom.s = s;
  zoom.mode = "free";
  applyZoom();
}, { passive: false });

let pan = null;
stageEl.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 && e.button !== 1) return;
  if (e.target.closest(".viewer-tools")) return;
  e.preventDefault();
  pan = { id: e.pointerId, sx: e.clientX, sy: e.clientY, x: zoom.x, y: zoom.y };
  try { stageEl.setPointerCapture(e.pointerId); } catch { /* synthetic or already-released pointer */ }
  stageEl.classList.add("panning");
});
stageEl.addEventListener("pointermove", (e) => {
  if (!pan || e.pointerId !== pan.id) return;
  zoom.x = pan.x + e.clientX - pan.sx;
  zoom.y = pan.y + e.clientY - pan.sy;
  zoom.mode = "free";
  applyZoom();
});
const endPan = () => { pan = null; stageEl.classList.remove("panning"); };
stageEl.addEventListener("pointerup", endPan);
stageEl.addEventListener("pointercancel", endPan);
// Stop the browser's middle-click autoscroll while panning.
stageEl.addEventListener("mousedown", (e) => { if (e.button === 1) e.preventDefault(); });
stageEl.addEventListener("auxclick", (e) => { if (e.button === 1) e.preventDefault(); });
stageEl.addEventListener("dblclick", (e) => {
  if (e.target.closest(".viewer-tools")) return;
  if (zoom.mode === "face") zoomFit();
  else zoomFace();
});
$("zoom-face").onclick = zoomFace;
$("zoom-fit").onclick = zoomFit;

function visibilityError(message) {
  $($("viewer").open ? "viewer-angles" : "status").textContent = "Could not change visibility. " + message;
}
const removal = removals(key => {
  hiddenFaces.delete(key);
  if ($("viewer").open) ratingsChanged = true;
  else { buildPool(); update(true); }
  $("status").textContent = "Restored #" + key.split("_")[0];
}, visibilityError);

$("visibility").onclick = async () => {
  if (!imageReady || removal.busy || quality.busy) return;
  const list = run ?? matches;
  const index = viewerIndex;
  const key = list[index].r.key;
  const hidden = !hiddenFaces.has(key);
  $("visibility").disabled = true;
  $("quality").inert = true;
  try {
    if (!await removal.change(key, hidden)) return;
    if (hidden) hiddenFaces.add(key); else hiddenFaces.delete(key);
    if (!$("viewer").open || list !== (run ?? matches)) {
      buildPool();
      update(true);
      return;
    }
    ratingsChanged = true;
    list.splice(index, 1);
    if (!list.length || !hidden) $("viewer").close();
    else openViewer(Math.min(index, list.length - 1));
  } catch (err) {
    visibilityError(err.message);
  } finally {
    $("quality").inert = false;
    $("visibility").disabled = false;
  }
};

$("viewer-close").onclick = () => $("viewer").close();
$("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) $("viewer").close(); });
$("viewer-use").onclick = () => {
  const r = matches[viewerIndex]?.r;
  if (!r) return;
  $("viewer").close();
  setPose({ yaw: r.yaw, pitch: r.pitch, roll: r.roll });
};
document.addEventListener("keydown", (e) => {
  if (!$("viewer").open) return;
  if (keepMode) {
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    const act = { ArrowRight: () => keepRate("good"), ArrowLeft: () => keepRate("poor"),
      ArrowDown: () => stepQuality(), " ": () => stepQuality(), Backspace: () => $("keep-back").click() }[e.key];
    if (act) { e.preventDefault(); act(); }
    return;
  }
  if (removal.busy || quality.busy || (imageReady && !visitorView() && quality.shortcut(e))) return;
  if (e.key.toLowerCase() === "x" && !e.ctrlKey && !e.metaKey && !e.altKey && !visitorView()) {
    if (!e.repeat && (run || !$("hiddenOnly").checked)) $("visibility").click();
    return;
  }
  if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === "[" || e.key === "]")) {
    if (!e.repeat) turnViewer(e.key === "[" ? -1 : 1);
    return;
  }
  if (run) {
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "ArrowLeft") $("quality-back").click();
    if (e.key === "ArrowRight" || e.key.toLowerCase() === "s") stepQuality();
    return;
  }
  if (e.key === "ArrowRight") openViewer(Math.min(matches.length - 1, viewerIndex + 1));
  if (e.key === "ArrowLeft") openViewer(Math.max(0, viewerIndex - 1));
});

// ---------------------------------------------------------------------------
// Pose & tolerance controls
// ---------------------------------------------------------------------------

function setPose(p) {
  $("scope").value = "angle";
  settings.pose = {
    yaw: wrap(p.yaw),
    pitch: clamp(p.pitch, -90, 90),
    roll: wrap(p.roll),
  };
  shown = PAGE_SIZE;
  saveSettings();
  if (head) { setHeadPose(head, settings.pose); drawHead(); }
  update();
}

function syncControls() {
  for (const k of ["yaw", "pitch", "roll"]) {
    const v = Math.round(settings.pose[k]);
    if (document.activeElement !== $(`n-${k}`)) $(`n-${k}`).value = v;
    $(`s-${k}`).value = v;
    $(`t-${k}`).value = settings.tol[k];
    $(`t-${k}-v`).textContent = `${settings.tol[k]}°`;
  }
  document.querySelector("#t-roll").closest(".tol").classList.toggle("disabled", settings.ignoreRoll);
  $("ignore-roll").checked = settings.ignoreRoll;
  $("straighten").checked = !!settings.straighten;
  $("mirror").checked = settings.mirror;
  $("style").value = settings.style;
  for (const name of ["confidence","detail","minPixels"]) $(name).value = settings[name];
  $("sort").value = settings.sort;
  $("shuffle").hidden = settings.sort !== "random" && settings.sort !== "fresh";
  renderSummary();
}

const LABELS = {
  confidence: { high: "high confidence", medium: "medium confidence", usable: "medium or high confidence", low: "low confidence" },
  detail: { high: "high quality", medium: "medium quality", usable: "medium or high quality", limited: "limited quality", unknown: "unmeasured quality" },
  sort: { fit: "most confident first", uncertain: "least confident first", largest: "largest face first", closest: "closest angle first", fresh: "new to me first" },
};
function filtersActive() {
  return settings.confidence !== "all" || settings.detail !== "all" || Number(settings.minPixels) > 0 ||
    !!$("search").value.trim() || $("my-rating").value !== "all" || $("reviews").value !== "all" || $("hiddenOnly").checked ||
    tagFilters.active() || tagSearch.active();
}
// One line that says what the grid is showing, so nothing is filtered silently.
function renderSummary() {
  const t = settings.tol;
  const parts = $("scope").value === "library"
    ? ["All angles"]
    : [`±${t.yaw}° yaw`, `±${t.pitch}° pitch`, settings.ignoreRoll ? "roll ignored" : `±${t.roll}° roll`];
  if (settings.mirror) parts.push("mirrored included");
  if (settings.confidence !== "all") parts.push(LABELS.confidence[settings.confidence]);
  if (settings.detail !== "all") parts.push(LABELS.detail[settings.detail]);
  if (Number(settings.minPixels)) parts.push(`faces ${settings.minPixels} px and up`);
  const q = $("search").value.trim();
  if (q) parts.push(`“${q}”`);
  parts.push(...tagSearch.describe(), ...tagFilters.describe());
  if (settings.sort !== DEFAULTS.sort) parts.push(LABELS.sort[settings.sort]);
  if ($("hiddenOnly").checked) parts.push("hidden faces");
  $("summary").textContent = parts.join(" · ");
  $("reset-filters").hidden = !filtersActive();
}

for (const k of ["yaw", "pitch", "roll"]) {
  $(`s-${k}`).addEventListener("input", (e) => setPose({ ...settings.pose, [k]: +e.target.value }));
  $(`n-${k}`).addEventListener("change", (e) => setPose({ ...settings.pose, [k]: +e.target.value || 0 }));
  $(`t-${k}`).addEventListener("input", (e) => {
    settings.tol[k] = +e.target.value;
    shown = PAGE_SIZE;
    saveSettings();
    update();
  });
}
function applyFilters() {
  shown = PAGE_SIZE;
  buildPool();
  saveSettings();
  update(true);
}
for (const name of ["confidence","detail","minPixels"]) {
  $(name).onchange = () => { settings[name] = $(name).value; applyFilters(); };
}
$("hiddenOnly").onchange = applyFilters;
$("my-rating").onchange = applyFilters;
$("reviews").onchange = () => {
  if (["done","unsure","unscored"].includes($("reviews").value)) $("scope").value = "library";
  applyFilters();
};
$("use-edits").onchange = () => { lastSignature = ""; applyFilters(); };
$("reset-filters").onclick = () => {
  tagFilters.reset();
  tagSearch.reset();
  $("reviews").value = "all";
  $("my-rating").value = "all";
  for (const name of ["confidence","detail","minPixels"]) settings[name] = DEFAULTS[name];
  $("hiddenOnly").checked = false;
  $("search").value = "";
  applyFilters();
};
$("ignore-roll").addEventListener("change", (e) => { settings.ignoreRoll = e.target.checked; saveSettings(); update(true); });
$("mirror").addEventListener("change", (e) => { settings.mirror = e.target.checked; saveSettings(); buildPool(); update(true); });
$("reset-tol").onclick = () => {
  settings.tol = { ...DEFAULT_TOLERANCE };
  settings.ignoreRoll = DEFAULTS.ignoreRoll;
  saveSettings();
  update(true);
};

$("presets").innerHTML = PRESETS.map(([name], i) => `<button class="btn" type="button" data-preset="${i}">${name}</button>`).join("");

// Narrow screens: the settings open as a sheet from the sticky angle strip.
const rail = $("rail");
function setRailOpen(open) {
  rail.classList.toggle("open", open);
  $("rail-open").setAttribute("aria-expanded", String(open));
  $("rail-open").textContent = open ? "Close settings" : "All settings";
  if (open) drawCoverage();
}
$("rail-open").addEventListener("click", () => setRailOpen(!rail.classList.contains("open")));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && rail.classList.contains("open")) setRailOpen(false); });
document.addEventListener("pointerdown", (e) => { if (rail.classList.contains("open") && !rail.contains(e.target)) setRailOpen(false); });
$("presets").addEventListener("click", (e) => {
  const b = e.target.closest("[data-preset]");
  if (b) setPose(PRESETS[+b.dataset.preset][1]);
});

// ---------------------------------------------------------------------------
// Coverage map (yaw across, pitch up)
// ---------------------------------------------------------------------------

// The chart of heads: one small construction head per 15° cell, drawn turned to
// that cell's angle. Size = how many drawings; fill = the cell's usual confidence.
const coverage = $("coverage");
const BIN = 15;
const COLS = 360 / BIN, ROWS = 180 / BIN;
let binned = { pool: null, cells: null, max: 1 };

function binPool() {
  if (binned.pool === pool) return binned;
  const cells = Array.from({ length: COLS * ROWS }, () => ({ n: 0, high: 0, medium: 0, low: 0 }));
  for (const r of pool) {
    const c = clamp(Math.floor((wrap(r.yaw) + 180) / BIN), 0, COLS - 1);
    const row = clamp(Math.floor((90 - r.pitch) / BIN), 0, ROWS - 1);
    const cell = cells[row * COLS + c];
    cell.n++;
    cell[confidenceBand(r)]++;
  }
  binned = { pool, cells, max: Math.max(1, ...cells.map((c) => c.n)) };
  return binned;
}

function fillPattern(ctx, kind, ink) {
  const t = document.createElement("canvas");
  t.width = t.height = 8;
  const g = t.getContext("2d");
  g.strokeStyle = g.fillStyle = ink;
  if (kind === "medium") {
    g.lineWidth = 1.4;
    g.beginPath();
    g.moveTo(-2, 10); g.lineTo(10, -2);
    g.moveTo(-2, 2); g.lineTo(2, -2);
    g.moveTo(6, 10); g.lineTo(10, 6);
    g.stroke();
  } else {
    g.beginPath();
    g.arc(2, 2, 1.1, 0, Math.PI * 2);
    g.arc(6, 6, 1.1, 0, Math.PI * 2);
    g.fill();
  }
  return ctx.createPattern(t, "repeat");
}

// The heads, axes and labels change only with the pool, the chart's size or the theme, so they
// are painted once onto a spare canvas. Each redraw (every pointer move while you drag the head)
// copies that and adds your angle on top.
let coverageLayer = null; // { key, pool, canvas, spot, rMax }

function paintCoverageLayer(W, H, dpr) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const ink = token("--ink"), ink2 = token("--ink-2"), ink3 = token("--ink-3");
  const paper = token("--paper");
  const fills = { high: ink, medium: fillPattern(ctx, "medium", ink), low: fillPattern(ctx, "low", ink) };
  const cw = W / COLS, ch = H / ROWS;
  const rMax = Math.min(cw, ch) * 0.48, rMin = rMax * 0.28;

  // Axes through yaw 0 and pitch 0.
  ctx.strokeStyle = ink3;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H);
  ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2);
  ctx.stroke();

  const { cells, max } = binPool();
  for (let row = 0; row < ROWS; row++) {
    for (let c = 0; c < COLS; c++) {
      const cell = cells[row * COLS + c];
      const cx = (c + 0.5) * cw, cy = (row + 0.5) * ch;
      if (!cell.n) {
        ctx.fillStyle = ink3;
        ctx.fillRect(cx - 0.75, cy - 0.75, 1.5, 1.5);
        continue;
      }
      const r = rMin + (rMax - rMin) * (Math.log1p(cell.n) / Math.log1p(max));
      const band = cell.high >= cell.medium && cell.high >= cell.low ? "high" : cell.medium >= cell.low ? "medium" : "low";
      const yaw = -180 + (c + 0.5) * BIN, pitch = 90 - (row + 0.5) * BIN;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.beginPath();
      ctx.arc(0, 0, r, 0, Math.PI * 2);
      ctx.fillStyle = band === "high" ? ink : paper;
      ctx.fill();
      if (band !== "high") { ctx.fillStyle = fills[band]; ctx.fill(); }
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1;
      ctx.stroke();
      if (r > 3.5) {
        const { meridian, equator, nose } = headArcs(yaw, pitch, r);
        ctx.strokeStyle = ctx.fillStyle = band === "high" ? paper : ink;
        ctx.lineWidth = 0.9;
        ctx.stroke(new Path2D(meridian));
        ctx.stroke(new Path2D(equator));
        if (nose) { ctx.beginPath(); ctx.arc(nose.x, nose.y, Math.max(1, r * 0.2), 0, Math.PI * 2); ctx.fill(); }
      }
      ctx.restore();
    }
  }

  ctx.fillStyle = ink2;
  ctx.font = "600 10.5px 'Archivo Narrow', sans-serif";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("−180°", 4, H - 4);
  ctx.fillText("+180°", W - 30, H - 4);
  ctx.fillText("up", W / 2 + 4, 11);
  return { canvas, spot: token("--spot"), rMax };
}

function drawCoverage() {
  const dpr = window.devicePixelRatio || 1;
  const W = coverage.clientWidth, H = coverage.clientHeight;
  if (!W) return;
  const key = `${W}x${H}@${dpr}/${document.documentElement.dataset.theme}`;
  if (coverageLayer?.key !== key || coverageLayer.pool !== pool) {
    coverageLayer = { key, pool, ...paintCoverageLayer(W, H, dpr) };
    coverage.width = coverageLayer.canvas.width;   // also clears the chart
    coverage.height = coverageLayer.canvas.height;
  }
  const { spot, rMax } = coverageLayer;
  const ctx = coverage.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, coverage.width, coverage.height);
  ctx.drawImage(coverageLayer.canvas, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Your angle: the acceptable range as a dashed box (drawn across the yaw seam) and a ring.
  const p = settings.pose, t = settings.tol;
  const x = ((p.yaw + 180) / 360) * W, y = ((90 - p.pitch) / 180) * H;
  const bw = ((2 * t.yaw) / 360) * W, bh = ((2 * t.pitch) / 180) * H;
  ctx.strokeStyle = spot;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 2]);
  for (const dx of [-W, 0, W]) ctx.strokeRect(x + dx - bw / 2, y - bh / 2, bw, bh);
  ctx.setLineDash([]);
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, rMax + 2.5, 0, Math.PI * 2);
  ctx.stroke();

  $("coverage-note").textContent = `${pool.length.toLocaleString()} faces`;
}

function coverageToPose(e) {
  const rect = coverage.getBoundingClientRect();
  const yaw = ((e.clientX - rect.left) / rect.width) * 360 - 180;
  const pitch = 90 - ((e.clientY - rect.top) / rect.height) * 180;
  setPose({ ...settings.pose, yaw: Math.round(yaw), pitch: Math.round(pitch) });
}
let coverageDrag = false;
coverage.addEventListener("pointerdown", (e) => { coverageDrag = true; try { coverage.setPointerCapture(e.pointerId); } catch { /* ignore */ } coverageToPose(e); });
coverage.addEventListener("pointermove", (e) => { if (coverageDrag) coverageToPose(e); });
coverage.addEventListener("pointerup", () => { coverageDrag = false; update(true); });
new ResizeObserver(drawCoverage).observe(coverage);

// ---------------------------------------------------------------------------
// 3D head (drag rotates the head; the camera stays where the artist is)
// ---------------------------------------------------------------------------

const view = $("head-view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const light = new THREE.DirectionalLight(0xffffff, 1.6);
light.position.set(2, 3, 5);
scene.add(light);

let head = null;

// The head is drawn in the plate's inks: black construction, vermilion for the
// lines that say where it faces (centre, brow and eye lines).
function headPalette() {
  const ink = token("--ink"), ink2 = token("--ink-2"), ink3 = token("--ink-3"), spot = token("--spot");
  const dark = document.documentElement.dataset.theme === "dark";
  return {
    roles: {
      grid: ink3, outline: ink, jaw: ink, feature: ink, side: ink2, sideGuide: ink3,
      center: spot, eyeline: spot, brow: spot, tick: spot, facing: spot,
    },
    flat: true,
    shell: token("--paper-hi"),
    shellOpacity: dark ? 0.75 : 0.85,
    eye: token("--paper-hi"),
    nose: spot,
  };
}

function rebuildHead() {
  disposeGroup(head, scene);
  scene.background = new THREE.Color(token("--paper"));
  const con = settings.style === "sphere" ? buildSphere() : buildLoomis(1, 0, null);
  head = makeHead3D(con, false, headPalette());
  scene.add(head);
  camera.position.set(0, 0, con.viewDistance);
  camera.lookAt(0, 0, 0);
  setHeadPose(head, settings.pose);
  drawHead();
  headMeshReady.then(drawHead); // the sculpted head replaces the plain one when it has loaded
}

// The head is drawn when something about it changed (angle, model, theme, size) instead of on
// every frame, so a page that is only being looked at or scrolled leaves the GPU alone.
let headFrame = 0;
function drawHead() {
  headFrame ||= requestAnimationFrame(() => {
    headFrame = 0;
    renderer.render(scene, camera);
  });
}

$("style").addEventListener("change", (e) => { settings.style = e.target.value; saveSettings(); rebuildHead(); });

let drag = null;
view.addEventListener("pointerdown", (e) => {
  drag = { x: e.clientX, y: e.clientY, pose: { ...settings.pose } };
  holdGrid = true;
  try { view.setPointerCapture(e.pointerId); } catch { /* synthetic or already-released pointer */ }
  view.classList.add("dragging");
});
view.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  const speed = 180 / Math.max(view.clientWidth, 260); // about half a turn across a full-size view
  if (e.shiftKey) {
    setPose({ ...drag.pose, roll: drag.pose.roll + dx * speed });
  } else {
    setPose({ ...drag.pose, yaw: drag.pose.yaw + dx * speed, pitch: drag.pose.pitch - dy * speed });
  }
});
const endDrag = () => {
  if (!drag) return;
  drag = null;
  holdGrid = false;
  view.classList.remove("dragging");
  update(true);
};
view.addEventListener("pointerup", endDrag);
view.addEventListener("pointercancel", endDrag);
view.addEventListener("dblclick", () => setPose({ yaw: 0, pitch: 0, roll: 0 }));

function resize3D() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false); // false: leave the CSS size to the stylesheet
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.render(scene, camera); // resizing clears the canvas: redraw before the next paint
}
new ResizeObserver(resize3D).observe(view);
renderer.domElement.addEventListener("webglcontextrestored", drawHead);
document.addEventListener("visibilitychange", () => { if (!document.hidden) drawHead(); });

// ---------------------------------------------------------------------------

rebuildHead();
resize3D();
syncControls();
loadRefs();
document.fonts?.ready.then(() => { coverageLayer = null; drawCoverage(); }); // chart labels use the bundled face
