// One Keep / skip queue over every library (manneko/rater.py). The server picks the faces the
// quality model is least sure of; every few ratings it retrains and the queue re-picks.
const $ = id => document.getElementById(id);
const SOURCES = { danbooru: "Danbooru", pixiv: "pixiv", osu: "osu!", twitter: "X" };
const LIBRARIES = { hq: "pixiv + osu!", danbooru: "Danbooru", twitter: "Twitter" };
const AHEAD = 4;          // faces fetched ahead, so the next one is already loading

const shown = [];         // faces shown so far, in order; .rating once rated
let at = -1;              // which of them is on screen
let upcoming = [];        // fetched, not shown yet
let stale = [];           // fetched under an older model: handed back on the next fetch
let version = null;
let fetching = null;
let wholeImage = false;
const tally = { good: 0, poor: 0 };

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function ago(t) {
  const s = Date.now() / 1000 - t;
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

let lastStatus = null;
function noteStatus(s) {
  lastStatus = s;
  if (version !== null && s.version !== version) {   // retrained: what was queued came from the old scores
    stale.push(...upcoming.map(f => f.key));
    upcoming = [];
  }
  version = s.version;
  const sum = s.summary;
  const lines = [s.training ? "Retraining on every rating…"
    : s.trained_at ? `Trained ${ago(s.trained_at)}${sum ? ` on ${sum.n.toLocaleString()} ratings` : ""}.` : "Not trained yet."];
  if (sum && !s.training)
    lines.push(`Orders ${Math.round(sum.pairs * 100)}% of keep/skip pairs right (face detail alone: ${Math.round(sum.edge_pairs * 100)}%).`);
  if (!s.training) {
    const left = s.retrain_every - s.since_train;
    lines.push(`Retrains itself in ${left} rating${left === 1 ? "" : "s"}.`);
  }
  $("model").textContent = lines.join(" ");
  if (s.error) {
    const err = Object.assign(document.createElement("span"), { className: "error", textContent: ` Last retrain failed: ${s.error}` });
    $("model").append(err);
  }
  const total = Object.values(s.rated).reduce((a, b) => a + b, 0);
  $("rated").textContent = `${total.toLocaleString()} rated: `
    + Object.entries(s.rated).map(([k, n]) => `${LIBRARIES[k] || k} ${n.toLocaleString()}`).join(" · ");
  $("retrain").disabled = s.training;
  if (s.training) poll();   // so the queue switches to the new scores when it ends
}

async function fill() {
  if (fetching) return fetching;
  if (upcoming.length >= AHEAD) return;
  fetching = (async () => {
    const q = new URLSearchParams({ n: AHEAD + 1 - upcoming.length });
    if (stale.length) q.set("release", stale.join(","));
    const sent = stale.length;
    const data = await api("/api/next?" + q);
    stale.splice(0, sent);
    noteStatus(data.status);
    upcoming.push(...data.items);
    for (const f of upcoming.slice(0, 2)) new Image().src = imageUrl(f);   // preload
  })().catch(err => { $("message").textContent = `Could not fetch faces: ${err.message}`; })
    .finally(() => { fetching = null; });
  return fetching;
}

const imageUrl = f => `/image/${f.lib}/${f.id}`;

async function advance() {
  if (at < shown.length - 1) return show(at + 1);
  if (!upcoming.length) await fill();
  if (!upcoming.length) {
    $("stage-note").hidden = false;
    $("stage-note").textContent = "No unrated faces left. Retrain to score them again, or come back after adding images.";
    $("img").hidden = $("box").hidden = true;
    at = shown.length;
    return;
  }
  shown.push(upcoming.shift());
  show(shown.length - 1);
  fill();
}

function show(i) {
  at = i;
  const f = shown[i];
  const img = $("img");
  $("stage-note").hidden = false;
  $("stage-note").textContent = "Loading…";
  img.hidden = true;
  img.onload = () => { $("stage-note").hidden = true; img.hidden = $("box").hidden = false; place(); };
  img.onerror = () => { $("stage-note").textContent = "This image could not be loaded. Press ↓ to go on."; };
  img.src = imageUrl(f);
  const source = SOURCES[f.origin] || "the source";
  $("source").textContent = `Open on ${source}`;
  $("source").href = f.url;
  $("source").hidden = !f.url;
  showTally();
  const m = f.metrics;
  const facts = [
    ["From", source, f.artist],
    ["Shows", f.characters],
    ["Model", f.qp != null ? `${f.qp.toFixed(2)}` : "no score", f.edge ? (f.qp != null ? "unsure" : "medium detail") : "random pick"],
    ["Face", m ? `${m[0]} px` : "", m && m[3] != null ? `sharpness ${Math.round(m[3])}` : ""],
    ["You", f.rating ? (f.rating === "good" ? "kept this" : "skipped this") : ""],
  ];
  $("facts").replaceChildren(...facts.filter(([, v]) => v).flatMap(([label, value, sub]) => {
    const dd = Object.assign(document.createElement("dd"), { textContent: value });
    if (sub) dd.append(" ", Object.assign(document.createElement("span"), { className: "sub", textContent: `· ${sub}` }));
    return [Object.assign(document.createElement("dt"), { textContent: label }), dd];
  }));
  $("back").disabled = i === 0;
}

// Zoom: the image sits at natural size in #canvas, placed with translate + scale. By default the
// view frames the face with room around it; Z shows the whole image.
function place() {
  const f = shown[at], img = $("img"), stage = $("stage");
  if (!f || !img.naturalWidth) return;
  const W = stage.clientWidth, H = stage.clientHeight, w = img.naturalWidth, h = img.naturalHeight;
  const fit = Math.min(W / w, H / h);
  let s = fit, cx = w / 2, cy = h / 2;
  const b = f.bbox;
  if (b && b.length === 4) {
    Object.assign($("box").style, { left: `${b[0]}px`, top: `${b[1]}px`, width: `${b[2] - b[0]}px`, height: `${b[3] - b[1]}px` });
    if (!wholeImage) {
      // Frame the face with its surroundings, and never blow it up past 2x: an upscaled face
      // looks blurrier than it is.
      const bw = (b[2] - b[0]) * 3, bh = (b[3] - b[1]) * 3;
      s = Math.max(fit, Math.min(W / bw, H / bh, 2));
      cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2;
    }
  }
  $("box").style.borderWidth = `${1.5 / s}px`;
  // Centre on the face, but don't leave empty space at the edges when the image can fill the view.
  const clampAxis = (view, size, c) => size * s <= view ? (view - size * s) / 2 : Math.min(0, Math.max(view - size * s, view / 2 - c * s));
  $("canvas").style.transform = `translate(${clampAxis(W, w, cx)}px, ${clampAxis(H, h, cy)}px) scale(${s})`;
  $("zoom").textContent = wholeImage ? "Face" : "Whole image";
}

function showTally() {
  $("tally").textContent = `${tally.good} kept · ${tally.poor} skipped`;
}

async function rate(rating) {
  const f = shown[at];
  if (!f) return;
  const was = f.rating;
  if (was) tally[was]--;
  f.rating = rating;
  tally[rating]++;
  showTally();
  const button = $(rating === "good" ? "keep" : "skip");
  button.classList.remove("flash"); void button.offsetWidth; button.classList.add("flash");
  $("message").textContent = "";
  advance();
  try {
    noteStatus(await api("/api/rate", { key: f.key, rating }));
  } catch (err) {
    tally[rating]--;
    f.rating = was;
    if (was) tally[was]++;
    showTally();
    $("message").textContent = `Could not save that rating: ${err.message}`;
    $("message").classList.add("error");
  }
}

async function retrain() {
  try { noteStatus(await api("/api/retrain", {})); poll(); }
  catch (err) { $("message").textContent = `Could not start retraining: ${err.message}`; }
}

// While a retrain runs, check back so the queue switches to the new scores when it ends.
let polling = null;
function poll() {
  if (polling) return;
  polling = setInterval(async () => {
    try {
      const s = await api("/api/status");
      noteStatus(s);
      if (!s.training) { clearInterval(polling); polling = null; fill(); }
    } catch { /* try again next tick */ }
  }, 2000);
}

$("keep").onclick = () => rate("good");
$("skip").onclick = () => rate("poor");
$("unsure").onclick = () => advance();
$("back").onclick = () => { if (at > 0) show(at - 1); };
$("zoom").onclick = () => { wholeImage = !wholeImage; place(); };
$("retrain").onclick = retrain;
new ResizeObserver(() => place()).observe($("stage"));   // any change of the image area, not only window resizes
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat && e.key !== "ArrowDown") return;
  const act = { ArrowRight: () => rate("good"), ArrowLeft: () => rate("poor"), ArrowDown: advance, " ": advance,
    Backspace: () => $("back").click(), z: () => $("zoom").click(), Z: () => $("zoom").click(),
    r: () => !$("retrain").disabled && retrain(), R: () => !$("retrain").disabled && retrain() }[e.key];
  if (!act) return;
  e.preventDefault();
  act();
});

showTally();
fill().then(advance);
