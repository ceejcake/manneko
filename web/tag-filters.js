// Checkbox filters from the picture's tags, shown in the Filters section:
//   people / colour / style from the post's Danbooru tags (r.tags: app.py, data/post_tags.csv);
//   expressions from the Haruka tagger (r.expr: keys of haruka.EXPRESSIONS, tags_haruka.csv).
// null = never looked up. For people / colour / style such a reference passes rather than
// vanishing; once an expression is ticked it is left out, since we can't say it matches.
//
// Tags describe the whole picture, not one face: in a picture with a girl and a boy we can't
// tell which face is which, so those count as "Girls and boys", not as either. A smile in a
// two-person picture may be the other person's.

const KEY = "refBrowserTagFilters";
const DEFAULTS = { girl: true, boy: true, mixed: true, other: true, color: true, mono: true, solo: false, noChibi: false, noSketch: false, expr: [] };

// Keys match manneko/pipeline/haruka.py EXPRESSIONS. Moods are tagged less surely than face shapes.
const FACE = [["smile", "Smiling"], ["closed_mouth", "Mouth closed"], ["open_mouth", "Mouth open"], ["blush", "Blushing"],
  ["closed_eyes", "Eyes closed"], ["wink", "Winking"], ["tongue", "Tongue out"], ["fangs", "Fangs"],
  ["sweat", "Sweating"], ["crying", "Crying"]];
const MOOD = [["angry", "Angry"], ["sad", "Sad"], ["surprised", "Surprised"], ["smug", "Smug"], ["pout", "Pouting"]];
const NAMES = new Map([...FACE, ...MOOD]);

const has = (tags, re) => re.test(tags);
const GIRLS = /(^|\s)(\d\+?girls?|multiple_girls)(?=\s|$)/;
const BOYS = /(^|\s)(\d\+?boys?|multiple_boys)(?=\s|$)/;

function people(tags) {
  const g = has(tags, GIRLS), b = has(tags, BOYS);
  return g && b ? "mixed" : g ? "girl" : b ? "boy" : "other";
}
const words = (tags) => new Set(tags.split(" "));

function read() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* storage blocked or bad */ }
  const prefs = { ...DEFAULTS, ...saved };
  prefs.expr = Array.isArray(prefs.expr) ? prefs.expr.filter((k) => NAMES.has(k)) : [];
  return prefs;
}

const boxes = (list) => list.map(([k, label]) =>
  `<label class="check"><input type="checkbox" data-expr="${k}"> ${label}</label>`).join("");

/**
 * @param {object} host
 * @param {HTMLElement} host.mount     where the checkboxes go
 * @param {() => void} host.onChange   re-filter and re-render
 */
export function setupTagFilters({ mount, onChange }) {
  const prefs = read();
  mount.hidden = true; // until the library turns out to carry tags
  mount.innerHTML = `
    <fieldset class="checks" data-part="tags">
      <legend>People in the picture</legend>
      <label class="check"><input type="checkbox" data-pref="girl"> Girls</label>
      <label class="check"><input type="checkbox" data-pref="boy"> Boys</label>
      <label class="check"><input type="checkbox" data-pref="mixed"> Girls and boys</label>
      <label class="check"><input type="checkbox" data-pref="other"> Other or untagged</label>
    </fieldset>
    <label class="check" data-part="tags"><input type="checkbox" data-pref="solo"> Only one person in the picture</label>
    <fieldset class="checks" data-part="tags">
      <legend>Colour</legend>
      <label class="check"><input type="checkbox" data-pref="color"> Colour</label>
      <label class="check"><input type="checkbox" data-pref="mono"> Black and white</label>
    </fieldset>
    <label class="check" data-part="tags"><input type="checkbox" data-pref="noChibi"> Hide chibi</label>
    <label class="check" data-part="tags"><input type="checkbox" data-pref="noSketch"> Hide sketches and line art</label>
    <div class="field" data-part="expr">
      <span id="expr-label">Expressions</span>
      <details class="multi">
        <summary class="select" aria-labelledby="expr-label expr-value"><span class="multi-value" id="expr-value">Any</span></summary>
        <div class="multi-list">
          <fieldset class="checks"><legend>Face</legend>${boxes(FACE)}</fieldset>
          <fieldset class="checks"><legend>Mood (tagged less reliably)</legend>${boxes(MOOD)}</fieldset>
          <button type="button" class="multi-clear">Clear</button>
        </div>
      </details>
    </div>
    <p class="note">From the picture's tags, so they describe the whole picture, not one face. Ticking several expressions shows pictures with any of them.</p>`;

  const prefBoxes = [...mount.querySelectorAll("input[data-pref]")];
  const exprBoxes = [...mount.querySelectorAll("input[data-expr]")];
  const exprValue = mount.querySelector("#expr-value");
  const clear = mount.querySelector(".multi-clear");
  const paint = () => {
    for (const b of prefBoxes) b.checked = !!prefs[b.dataset.pref];
    for (const b of exprBoxes) b.checked = prefs.expr.includes(b.dataset.expr);
    const on = prefs.expr.map((k) => NAMES.get(k));
    exprValue.textContent = on.length ? on.join(", ") : "Any";
    clear.hidden = !on.length;
  };
  paint();
  const save = () => {
    try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* storage blocked */ }
    paint();
    onChange();
  };
  mount.addEventListener("change", (e) => {
    const pref = e.target.closest("input[data-pref]");
    const expr = e.target.closest("input[data-expr]");
    if (pref) prefs[pref.dataset.pref] = pref.checked;
    else if (expr) prefs.expr = [...NAMES.keys()].filter((k) => k === expr.dataset.expr ? expr.checked : prefs.expr.includes(k));
    else return;
    save();
  });
  clear.addEventListener("click", () => { prefs.expr = []; save(); });

  let tagsOn = false, exprOn = false;
  const exprActive = () => exprOn && prefs.expr.length > 0;
  return {
    /** Show the controls the references carry tags for. */
    setAvailable(refs) {
      tagsOn = refs.some((r) => r.tags != null);
      exprOn = refs.some((r) => r.expr != null);
      for (const el of mount.querySelectorAll('[data-part="tags"]')) el.hidden = !tagsOn;
      mount.querySelector('[data-part="expr"]').hidden = !exprOn;
      mount.hidden = !tagsOn && !exprOn;
    },
    accepts(r) {
      if (exprActive()) {
        if (r.expr == null) return false;
        const have = r.expr.split(" ");
        if (!prefs.expr.some((k) => have.includes(k))) return false;
      }
      if (!tagsOn || r.tags == null) return true;
      const t = r.tags, w = words(t);
      if (!prefs[people(t)]) return false;
      if (prefs.solo && !w.has("solo")) return false;
      const mono = w.has("monochrome") || w.has("greyscale");
      if (!prefs[mono ? "mono" : "color"]) return false;
      if (prefs.noChibi && w.has("chibi")) return false;
      if (prefs.noSketch && (w.has("sketch") || w.has("lineart"))) return false;
      return true;
    },
    active() {
      return exprActive() || (tagsOn && Object.keys(DEFAULTS).some((k) => k !== "expr" && prefs[k] !== DEFAULTS[k]));
    },
    /** Short phrases for the results summary line. */
    describe() {
      const parts = [];
      if (tagsOn) {
        const kinds = [["girl", "girls"], ["boy", "boys"], ["mixed", "girls and boys"], ["other", "other"]];
        const on = kinds.filter(([k]) => prefs[k]);
        if (on.length < kinds.length) parts.push(on.length ? on.map(([, l]) => l).join(" + ") : "no people selected");
        if (prefs.solo) parts.push("one person");
        if (prefs.color !== prefs.mono) parts.push(prefs.color ? "colour only" : "black and white only");
        if (!prefs.color && !prefs.mono) parts.push("no colour selected");
        if (prefs.noChibi) parts.push("no chibi");
        if (prefs.noSketch) parts.push("no sketches");
      }
      if (exprActive()) {
        const names = prefs.expr.map((k) => NAMES.get(k).toLowerCase());
        parts.push(names.length > 3 ? `${names.length} expressions` : names.join(" or "));
      }
      return parts;
    },
    reset() {
      Object.assign(prefs, DEFAULTS, { expr: [] });
      paint();
      try { localStorage.removeItem(KEY); } catch { /* ignore */ }
    },
  };
}
