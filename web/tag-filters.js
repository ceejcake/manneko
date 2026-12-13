// Checkbox filters from the post's Danbooru tags (people, colour, style), shown in the
// Filters section. Tags come with each reference as r.tags (app.py, data/post_tags.csv):
// null = never looked up, so the reference passes every filter here rather than vanishing.
//
// Tags describe the whole picture, not one face: in a picture with a girl and a boy we can't
// tell which face is which, so those count as "Girls and boys", not as either.

const KEY = "refBrowserTagFilters";
const DEFAULTS = { girl: true, boy: true, mixed: true, other: true, color: true, mono: true, solo: false, noChibi: false, noSketch: false };

const has = (tags, re) => re.test(tags);
const GIRLS = /(^|\s)(\d\+?girls?|multiple_girls)(?=\s|$)/;
const BOYS = /(^|\s)(\d\+?boys?|multiple_boys)(?=\s|$)/;

function people(tags) {
  const g = has(tags, GIRLS), b = has(tags, BOYS);
  return g && b ? "mixed" : g ? "girl" : b ? "boy" : "other";
}
const words = (tags) => new Set(tags.split(" "));

function read() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY)) }; } catch { return { ...DEFAULTS }; }
}

/**
 * @param {object} host
 * @param {HTMLElement} host.mount     where the checkboxes go
 * @param {() => void} host.onChange   re-filter and re-render
 */
export function setupTagFilters({ mount, onChange }) {
  const prefs = read();
  mount.hidden = true; // until the library turns out to carry tags
  mount.innerHTML = `
    <fieldset class="checks">
      <legend>People in the picture</legend>
      <label class="check"><input type="checkbox" data-pref="girl"> Girls</label>
      <label class="check"><input type="checkbox" data-pref="boy"> Boys</label>
      <label class="check"><input type="checkbox" data-pref="mixed"> Girls and boys</label>
      <label class="check"><input type="checkbox" data-pref="other"> Other or untagged</label>
    </fieldset>
    <label class="check"><input type="checkbox" data-pref="solo"> Only one person in the picture</label>
    <fieldset class="checks">
      <legend>Colour</legend>
      <label class="check"><input type="checkbox" data-pref="color"> Colour</label>
      <label class="check"><input type="checkbox" data-pref="mono"> Black and white</label>
    </fieldset>
    <label class="check"><input type="checkbox" data-pref="noChibi"> Hide chibi</label>
    <label class="check"><input type="checkbox" data-pref="noSketch"> Hide sketches and line art</label>
    <p class="note">From the picture's Danbooru tags, so they describe the whole picture, not one face.</p>`;

  const boxes = [...mount.querySelectorAll("input[data-pref]")];
  const paint = () => { for (const b of boxes) b.checked = !!prefs[b.dataset.pref]; };
  paint();
  mount.addEventListener("change", (e) => {
    const box = e.target.closest("input[data-pref]");
    if (!box) return;
    prefs[box.dataset.pref] = box.checked;
    try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* storage blocked */ }
    onChange();
  });

  let available = false;
  return {
    /** Show the controls once we know the references carry tags. */
    setAvailable(on) { available = on; mount.hidden = !on; },
    accepts(r) {
      if (!available || r.tags == null) return true;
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
      return available && Object.keys(DEFAULTS).some((k) => prefs[k] !== DEFAULTS[k]);
    },
    /** Short phrases for the results summary line. */
    describe() {
      if (!available) return [];
      const parts = [];
      const kinds = [["girl", "girls"], ["boy", "boys"], ["mixed", "girls and boys"], ["other", "other"]];
      const on = kinds.filter(([k]) => prefs[k]);
      if (on.length < kinds.length) parts.push(on.length ? on.map(([, l]) => l).join(" + ") : "no people selected");
      if (prefs.solo) parts.push("one person");
      if (prefs.color !== prefs.mono) parts.push(prefs.color ? "colour only" : "black and white only");
      if (!prefs.color && !prefs.mono) parts.push("no colour selected");
      if (prefs.noChibi) parts.push("no chibi");
      if (prefs.noSketch) parts.push("no sketches");
      return parts;
    },
    reset() { Object.assign(prefs, DEFAULTS); paint(); try { localStorage.removeItem(KEY); } catch { /* ignore */ } },
  };
}
