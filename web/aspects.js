// Per-aspect reference scores, shown inside the quality panel of both the Pose checker and
// the reference browser. They record how an art style affects a face as a reference, apart
// from the overall Good / Acceptable / Poor rating. Each pick saves at once to
// labels/aspects.jsonl; picking the pressed score again clears it. quality_model.py learns
// from them.
//
// Keys: 4 5 6 score Construction, 7 8 9 score Perspective (stored as "proportions") (best first, like 1 2 3).

export const ASPECTS = [
  { id: "construction", name: "Construction", keys: ["4", "5", "6"],
    labels: ["Readable", "Partly", "Unreadable"],
    help: "Can you find the planes: eye line, centre line, brow and jaw?" },
  { id: "proportions", name: "Perspective", keys: ["7", "8", "9"],
    labels: ["Turns", "Partly", "Front-on"],
    help: "Do the features turn with the head (far eye narrower, nose and mouth shifted), or are they drawn front-on?" },
];
const SCORES = ["good", "fair", "poor"];

const STYLE = `
.aspect { margin-bottom: 7px; }
.aspect-name { font-size: 12px; font-weight: 600; margin-bottom: 4px; }
.aspect-name small { display: block; font-size: 11.5px; font-weight: 400; opacity: .75; line-height: 1.35; }
`;

let loaded = null;  // key -> {aspect: score}, fetched once per page
function load() {
  loaded ??= fetch("/api/aspects").then(r => r.ok ? r.json() : {}).catch(() => ({}));
  return loaded;
}

export function aspectControls(el, onStatus) {
  if (!document.getElementById("aspect-style")) {
    const style = document.createElement("style");
    style.id = "aspect-style";
    style.textContent = STYLE;
    document.head.append(style);
  }
  el.innerHTML = ASPECTS.map(a => `<div class="aspect" data-aspect="${a.id}">
      <div class="aspect-name">${a.name} <small title="${a.help}">${a.help}</small></div>
      <div class="quality-options" role="group" aria-label="${a.name}">${a.labels.map((label, i) =>
        `<button class="btn small" type="button" data-score="${SCORES[i]}">${a.keys[i]} ${label}</button>`).join("")}</div>
    </div>`).join("");
  let key = null, scores = {}, pending = null, disabled = false;

  function paint() {
    for (const row of el.querySelectorAll(".aspect")) {
      for (const b of row.querySelectorAll("button")) {
        b.disabled = disabled || !!pending || !key;
        b.setAttribute("aria-pressed", String(scores[row.dataset.aspect] === b.dataset.score));
      }
    }
  }
  async function show(id) {
    key = id;
    scores = {};
    paint();
    if (!id) return;
    const all = await load();
    if (key === id) {
      scores = { ...(all[id] ?? {}) };
      paint();
    }
  }
  function pick(aspect, score) {
    if (!key || pending || disabled) return;
    pending = save(key, aspect, scores[aspect] === score ? "clear" : score);
  }
  async function save(target, aspect, score) {
    paint();
    const name = ASPECTS.find(a => a.id === aspect).name;
    onStatus("Saving…");
    try {
      const res = await fetch("/api/aspects", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key: target, aspect, score }) });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error);
      const all = await load();
      const entry = all[target] ??= {};
      if (score === "clear") delete entry[aspect]; else entry[aspect] = score;
      if (key === target) scores = { ...entry };
      onStatus(score === "clear" ? `${name} cleared` : `Saved · ${name.toLowerCase()} ${score}`);
      return true;
    } catch (err) {
      onStatus(`Could not save ${name.toLowerCase()}. ${err.message}`);
      return false;
    } finally {
      pending = null;
      paint();
    }
  }
  // "1 Good" means the face passes: aspects left blank are saved as the best score, so
  // quick Good ratings still give the model complete examples. Picks made by hand stay.
  async function fillBlank(target) {
    if (key !== target) return true;
    for (const a of ASPECTS) {
      if (scores[a.id]) continue;
      pending = save(target, a.id, "good");
      if (!(await pending)) return false;
    }
    return true;
  }
  el.addEventListener("click", e => {
    const b = e.target.closest("button[data-score]");
    if (!b) return;
    b.blur();
    pick(b.closest(".aspect").dataset.aspect, b.dataset.score);
  });
  function shortcut(e) {
    if (!key || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return false;
    for (const a of ASPECTS) {
      const i = a.keys.indexOf(e.key);
      if (i < 0) continue;
      e.preventDefault();
      if (!e.repeat) pick(a.id, SCORES[i]);
      return true;
    }
    return false;
  }
  return {
    show, shortcut, fillBlank,
    set disabled(v) { disabled = v; paint(); },
    wait: () => pending ?? Promise.resolve(true),
    get busy() { return !!pending; },
  };
}
