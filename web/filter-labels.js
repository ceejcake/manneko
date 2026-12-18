// Dev tool: label references for the twitter-likes-sorter quality filter while browsing.
// Turn on "Quality filter keys" in Dev tools, then hover a reference (or open it) and press
// S = skip (bad reference) or K = keep. The same key again clears the label. Labels go to that
// project's label app (tools/label_app.py, port 5202), which must be running; "Train model" there
// uses them like any other label. Only works on the local server, never on the public site.
const LABEL_APP = "http://127.0.0.1:5202";
const PREF = "refBrowserFilterKeys";
const TEXT = { true: "Filter: keep", false: "Filter: skip" };

export function setupFilterLabels({ $, refAt, viewerRef }) {
  const box = $("filter-keys"), status = $("filter-status");
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  if (!local || !box) return { cardMark: () => "", cardClass: () => "" };

  let labels = {};      // danbooru post id -> true (keep) / false (skip)
  let hovered = null;   // grid card under the pointer
  let busy = false;
  const on = () => box.checked && !document.documentElement.classList.contains("visitor");   // off in the visitor view
  const say = (text, error = false) => { status.textContent = text; status.classList.toggle("error", error); };

  function paint(id) {
    const sel = id == null ? ".filter-mark" : `.filter-mark[data-filter-id="${id}"]`;
    for (const el of document.querySelectorAll(sel)) {
      const v = on() ? labels[el.dataset.filterId] : undefined;
      el.hidden = v === undefined;
      el.textContent = v === undefined ? "" : TEXT[v];
      el.classList.toggle("skip", v === false);
      el.closest(".card")?.classList.toggle("filter-skipped", v === false);
    }
  }

  async function load() {
    try {
      const res = await fetch(`${LABEL_APP}/api/labels?source=danbooru`);
      labels = await res.json();
      const n = Object.keys(labels).length;
      say(`Hover a reference: S skip, K keep (again to clear). ${n.toLocaleString()} Danbooru labels so far.`);
    } catch {
      labels = {};
      say("Label app isn't running (twitter-likes-sorter, port 5202). Start it, then turn this off and on.", true);
    }
    paint();
  }

  async function set(r, keep) {
    const next = labels[r.id] === keep ? null : keep;
    busy = true;
    try {
      const res = await fetch(`${LABEL_APP}/api/label`, {
        method: "POST", headers: { "Content-Type": "text/plain" },  // plain text: no CORS preflight
        body: JSON.stringify({ source: "danbooru", id: r.id, keep: next, via: "browser" }),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error || res.statusText);
      if (next === null) delete labels[r.id]; else labels[r.id] = next;
      paint(r.id);
      say(next === null ? `Cleared #${r.id}.` : `${next ? "Keep" : "Skip"} saved for #${r.id}. Train in the label app to use it.`);
    } catch (err) {
      say(`Could not save: ${err.message === "Failed to fetch" ? "label app isn't running (port 5202)" : err.message}`, true);
    } finally {
      busy = false;
    }
  }

  box.checked = localStorage.getItem(PREF) === "1";
  box.onchange = () => {
    localStorage.setItem(PREF, box.checked ? "1" : "0");
    if (box.checked) load(); else { say(""); paint(); }
  };
  if (box.checked) load();

  const grid = $("grid");
  grid.addEventListener("pointerover", (e) => { hovered = e.target.closest(".card"); });
  grid.addEventListener("pointerleave", () => { hovered = null; });

  document.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (!on() || (k !== "s" && k !== "k") || e.ctrlKey || e.metaKey || e.altKey || e.repeat || busy) return;
    if (e.target.closest?.('input:not([type="checkbox"]):not([type="radio"]), textarea, select')) return;
    const v = viewerRef();          // undefined: the viewer is open but busy with its own keys
    if (v === undefined) return;
    const r = v || (hovered && refAt(Number(hovered.dataset.index)));
    if (!r) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    set(r, k === "k");
  }, true);

  return {
    /** Overlay for a grid card; filled in when the reference has a filter label. */
    cardMark: (r) => {
      const v = on() ? labels[r.id] : undefined;
      return `<span class="mark filter-mark${v === false ? " skip" : ""}" data-filter-id="${r.id}"${v === undefined ? " hidden" : ""}>${v === undefined ? "" : TEXT[v]}</span>`;
    },
    /** Class for a grid card: dimmed when skipped. */
    cardClass: (r) => (on() && labels[r.id] === false ? " filter-skipped" : ""),
  };
}
