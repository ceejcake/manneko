// Practice helpers for the reference browser: which drawings you have already opened,
// a saved board, and timed practice sessions.
//
// Everything lives in this browser's localStorage. There are no accounts yet, so nothing
// here follows you to another browser or machine.

const SEEN_KEY = "refBrowserSeen";
const SAVED_KEY = "refBrowserSaved";
const PREF_KEY = "refBrowserPractice";
const MAX_SEEN = 30000;
const TIMES = [[30, "30 seconds"], [60, "1 minute"], [120, "2 minutes"], [300, "5 minutes"], [600, "10 minutes"]];
const COUNTS = [5, 10, 20, 30];

function read(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function write(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full or blocked */ }
}
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/**
 * @param {object} host
 * @param {(id: string) => HTMLElement} host.$
 * @param {() => Array} host.getMatches      current results, in display order
 * @param {(i: number) => void} host.openViewer
 * @param {() => void} host.rebuild          re-filter and re-render the grid
 * @param {(r: object) => string} host.bandOf  "high" | "medium" | "low"
 */
export function setupPractice({ $, getMatches, openViewer, rebuild, bandOf }) {
  const seen = new Map(Object.entries(read(SEEN_KEY, {})));
  const saved = new Set(read(SAVED_KEY, []));
  const prefs = { hideSeen: false, savedOnly: false, seconds: 60, count: 10, ...read(PREF_KEY, {}) };
  // Filtering and ordering use a snapshot, so a drawing does not vanish from the grid
  // (and shift everything after it) the moment you open it.
  let seenThen = new Set(seen.keys());
  let current = null;   // the reference shown in the viewer
  let session = null;   // { last, seconds, left, paused, index, began, tick, done }

  // ---- controls in the rail ------------------------------------------------
  const block = document.createElement("details");
  block.className = "section practice";
  block.innerHTML = `<summary>Practice</summary>
    <div class="practice-pair">
      <label class="field" for="practice-time">Time per drawing
        <select id="practice-time" class="select">${TIMES.map(([s, t]) => `<option value="${s}">${t}</option>`).join("")}</select>
      </label>
      <label class="field" for="practice-count">Drawings
        <select id="practice-count" class="select">${COUNTS.map((n) => `<option value="${n}">${n}</option>`).join("")}</select>
      </label>
    </div>
    <button class="btn" id="practice-start" type="button">Start timed practice</button>
    <label class="check"><input type="checkbox" id="hide-seen"> Hide drawings I've opened</label>
    <label class="check"><input type="checkbox" id="saved-only"> Saved only <span id="saved-count" class="note"></span></label>
    <p class="note"><span id="seen-count"></span> <button class="btn quiet" id="seen-forget" type="button">Forget</button></p>`;
  // The page may give the controls a home (the Practice menu in the results header);
  // otherwise they go into the rail as their own section, above Dev tools.
  const panel = document.getElementById("practice-panel");
  if (panel) {
    block.querySelector("summary").remove();
    panel.append(...block.childNodes);
  } else {
    const dev = document.querySelector(".section.dev");
    (dev?.parentNode ?? $("rail")).insertBefore(block, dev ?? null);
  }

  const saveButton = document.createElement("button");
  saveButton.className = "btn";
  saveButton.id = "viewer-save";
  saveButton.type = "button";
  $("viewer-close").before(saveButton);

  const hud = document.createElement("div");
  hud.id = "practice-hud";
  hud.hidden = true;
  hud.innerHTML = `<div class="practice-meter" aria-hidden="true"><i></i></div>
    <span id="practice-text" role="timer" aria-live="off"></span>
    <button class="btn quiet" id="practice-pause" type="button">Pause</button>
    <button class="btn quiet" id="practice-end" type="button">End session</button>`;
  $("viewer-stage").append(hud);

  $("practice-time").value = String(prefs.seconds);
  $("practice-count").value = String(prefs.count);
  $("hide-seen").checked = prefs.hideSeen;
  $("saved-only").checked = prefs.savedOnly;

  function paintCounts() {
    $("seen-count").textContent = seen.size
      ? `${seen.size.toLocaleString()} opened in this browser.`
      : "Drawings you open are remembered in this browser.";
    $("seen-forget").hidden = !seen.size;
    $("saved-count").textContent = saved.size ? `(${saved.size.toLocaleString()})` : "";
  }
  function paintSave() {
    const on = !!current && saved.has(current.key);
    saveButton.textContent = on ? "Saved" : "Save";
    saveButton.setAttribute("aria-pressed", String(on));
    saveButton.title = on ? "Remove from your saved drawings (B)" : "Keep this drawing in your saved set (B)";
  }
  function refresh() {
    seenThen = new Set(seen.keys());
    write(PREF_KEY, prefs);
    rebuild();
  }

  $("practice-time").addEventListener("change", (e) => { prefs.seconds = +e.target.value; write(PREF_KEY, prefs); });
  $("practice-count").addEventListener("change", (e) => { prefs.count = +e.target.value; write(PREF_KEY, prefs); });
  $("hide-seen").addEventListener("change", (e) => { prefs.hideSeen = e.target.checked; refresh(); });
  $("saved-only").addEventListener("change", (e) => { prefs.savedOnly = e.target.checked; refresh(); });
  $("seen-forget").addEventListener("click", () => {
    seen.clear();
    write(SEEN_KEY, {});
    paintCounts();
    refresh();
  });

  function toggleSaved() {
    if (!current) return;
    if (!saved.delete(current.key)) saved.add(current.key);
    write(SAVED_KEY, [...saved]);
    paintSave();
    paintCounts();
  }
  saveButton.addEventListener("click", toggleSaved);

  // ---- timed practice --------------------------------------------------------
  function paintHud() {
    if (!session) { hud.hidden = true; return; }
    hud.hidden = false;
    const total = session.last + 1;
    hud.classList.toggle("done", session.done);
    if (session.done) {
      const minutes = Math.max(1, Math.round((Date.now() - session.began) / 60000));
      $("practice-text").textContent = `Session complete · ${total} drawings · about ${minutes} min`;
      $("practice-pause").hidden = true;
      $("practice-end").textContent = "Close";
      hud.querySelector("i").style.width = "0%";
      return;
    }
    $("practice-pause").hidden = false;
    $("practice-pause").textContent = session.paused ? "Resume" : "Pause";
    $("practice-end").textContent = "End session";
    $("practice-text").textContent =
      `Drawing ${session.index + 1} of ${total} · ${clock(Math.ceil(session.left))}${session.paused ? " · paused" : ""}`;
    hud.querySelector("i").style.width = `${Math.max(0, session.left / session.seconds) * 100}%`;
  }
  function endSession() {
    if (!session) return;
    clearInterval(session.tick);
    session = null;
    paintHud();
  }
  function startSession() {
    const count = Math.min(prefs.count, getMatches().length);
    if (!count) return;
    endSession();
    session = { last: count - 1, seconds: prefs.seconds, left: prefs.seconds, paused: false, index: 0,
                began: Date.now(), done: false, tick: 0 };
    let before = performance.now();
    session.tick = setInterval(() => {
      const now = performance.now();
      const dt = (now - before) / 1000;
      before = now;
      if (!session || session.paused || session.done) return;
      session.left -= dt;
      if (session.left <= 0) {
        if (session.index >= session.last) session.done = true;
        else { openViewer(session.index + 1); return; }
      }
      paintHud();
    }, 200);
    openViewer(0);
  }
  $("practice-start").addEventListener("click", startSession);
  $("practice-pause").addEventListener("click", () => { if (session) { session.paused = !session.paused; paintHud(); } });
  $("practice-end").addEventListener("click", () => {
    const finished = session?.done;
    endSession();
    if (finished) $("viewer").close();
  });
  $("viewer").addEventListener("close", () => { endSession(); current = null; });
  document.addEventListener("keydown", (e) => {
    if (!$("viewer").open || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (e.target.closest?.("input, textarea, select")) return;
    if (e.key === " " && session && !session.done) {
      e.preventDefault();
      $("practice-pause").click();
    } else if (e.key.toLowerCase() === "b") {
      toggleSaved();
    }
  });

  paintCounts();
  paintSave();

  return {
    /** Filter for the pool: hide what was already opened, or keep only saved drawings. */
    accepts(r) {
      if (prefs.hideSeen && seenThen.has(r.key)) return false;
      if (prefs.savedOnly && !saved.has(r.key)) return false;
      return true;
    },
    /** Sort: not yet opened first, then high / medium / low confidence, shuffled inside each. */
    freshOrder(randomRank) {
      const tier = { high: 0, medium: 1, low: 2 };
      return (a, b) => (seenThen.has(a.r.key) - seenThen.has(b.r.key))
        || (tier[bandOf(a.r)] - tier[bandOf(b.r)])
        || (randomRank(a.r.key) - randomRank(b.r.key));
    },
    cardClass: (r) => (seen.has(r.key) ? " seen" : ""),
    cardMarks: (r) => (seen.has(r.key) ? '<span class="mark opened">Opened</span>' : "")
      + (saved.has(r.key) ? '<span class="mark saved">Saved</span>' : ""),
    /** Call whenever the viewer shows a reference (not during dev quality runs). */
    opened(r, index) {
      current = r;
      if (!seen.has(r.key)) {
        seen.set(r.key, Date.now());
        if (seen.size > MAX_SEEN) seen.delete(seen.keys().next().value);
        write(SEEN_KEY, Object.fromEntries(seen));
        paintCounts();
        const card = $("grid").querySelector(`.card[data-index="${index}"]`);
        if (card && !card.classList.contains("seen")) {
          card.classList.add("seen");
          card.querySelector(".thumb")?.insertAdjacentHTML("beforeend", '<span class="mark opened">Opened</span>');
        }
      }
      paintSave();
      if (session && !session.done) {
        if (index > session.last) endSession();
        else if (index !== session.index || session.left <= 0) {
          session.index = index;
          session.left = session.seconds;
        }
      }
      paintHud();
    },
    refresh,
  };
}
