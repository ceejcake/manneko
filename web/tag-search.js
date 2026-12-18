// Tag filters for the Filters search box: as you type, a list of matching tags, artists, characters
// and series, each with how many faces in the library have it; picking one adds it as a chip, and
// the grid keeps the faces that have every chip. The viewer's tags add chips the same way.
//
// Tags are the Haruka tagger's (the model behind foidfinder; manneko/pipeline/haruka.py tag_index),
// per picture. The index is large (a couple of MB), so it is fetched the first time someone types
// in the box or asks for a picture's tags. Artists, characters and series also come from each
// reference's own fields, so those work before the index arrives.
//
// Names are kept the Danbooru way (lowercase, underscores) and shown with spaces.

const KINDS = { g: "tag", c: "character", s: "series" };
const MAX_SUGGESTIONS = 8;
export const tagKey = (s) => String(s ?? "").trim().toLowerCase().replace(/\s+/g, "_");
export const tagLabel = (key) => key.replace(/_/g, " ");
const words = (s) => String(s ?? "").split(/\s+/).filter(Boolean).map(tagKey);
const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/** The names a reference's own fields give it: [key, kind] pairs. */
function fieldNames(r) {
  const out = [];
  if (r.artist) out.push([tagKey(r.artist), "artist"]);
  for (const k of words(r.characters)) out.push([k, "character"]);
  for (const k of words(r.copyrights)) out.push([k, "series"]);
  return out;
}

/**
 * input: the search box. getRefs(): the library's faces (no mirrored copies) to count over.
 * onChange(): the chips changed, or tags arrived that change what the chips match.
 */
export function setupTagSearch({ input, getRefs, onChange }) {
  const field = input.closest(".field") || input.parentElement;
  const list = document.createElement("ul");
  list.className = "suggest";
  list.id = "tag-suggest";
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Matching tags");
  list.hidden = true;
  const chipBox = document.createElement("div");
  chipBox.className = "tag-chips";
  chipBox.hidden = true;
  field.after(list, chipBox);
  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-controls", list.id);
  input.setAttribute("aria-expanded", "false");
  input.autocomplete = "off";

  let index = null;          // {tags, kinds, images}
  let loading = null;
  let failed = false;
  const chips = [];          // tag keys, in the order added
  const kindOf = new Map();  // key -> "artist" | "character" | "series" | "tag"
  let counts = null, countedFor = null;
  const namesById = new Map();
  let shown = [], active = -1;

  function load() {
    if (index || failed) return Promise.resolve(index);
    loading ??= fetch("/api/tags").then((res) => (res.ok ? res.json() : null))
      .catch(() => null)
      .then((data) => {
        if (!data || !Array.isArray(data.tags)) { failed = true; return null; }
        index = data;
        data.tags.forEach((t, n) => { if (!kindOf.has(t)) kindOf.set(t, KINDS[data.kinds[n]] || "tag"); });
        namesById.clear();
        counts = null;
        if (chips.length) onChange();
        if (document.activeElement === input) suggest();
        return index;
      });
    return loading;
  }

  /** Every name a picture's face has: its own fields and its Haruka tags. */
  function namesOf(r) {
    let set = namesById.get(r.id);
    if (!set) {
      set = new Set(fieldNames(r).map(([k]) => k));
      for (const n of index?.images[r.id] || []) set.add(index.tags[n]);
      namesById.set(r.id, set);
    }
    return set;
  }

  function countAll() {
    const refs = getRefs();
    if (counts && countedFor === refs.length) return counts;
    counts = new Map();
    for (const r of refs) {
      for (const [k, kind] of fieldNames(r)) kindOf.set(k, kind);   // the post's own fields say best
      for (const k of namesOf(r)) counts.set(k, (counts.get(k) || 0) + 1);
    }
    countedFor = refs.length;
    return counts;
  }

  function suggest() {
    const q = tagKey(input.value);
    if (!q) return close();
    const c = countAll();
    const ranked = [];
    for (const [k, n] of c) {
      if (chips.includes(k)) continue;
      const at = k.indexOf(q);
      if (at < 0) continue;
      const rank = k === q ? 0 : at === 0 ? 1 : /[_(:-]/.test(k[at - 1]) ? 2 : 3;
      ranked.push([rank, -n, k]);
    }
    ranked.sort((a, b) => a[0] - b[0] || a[1] - b[1] || (a[2] < b[2] ? -1 : 1));
    shown = ranked.slice(0, MAX_SUGGESTIONS).map((x) => x[2]);
    active = shown.length ? 0 : -1;
    if (!shown.length) {
      list.innerHTML = `<li class="suggest-none">${index || failed ? "No tag matches" : "Loading tags…"}</li>`;
    } else {
      list.innerHTML = shown.map((k, i) => {
        const kind = kindOf.get(k);
        return `<li role="option" id="tag-suggest-${i}" data-key="${escapeHtml(k)}" aria-selected="${i === active}">
          <span class="suggest-name">${escapeHtml(tagLabel(k))}</span>${kind && kind !== "tag" ? `<span class="suggest-kind">${kind}</span>` : ""}
          <span class="suggest-count">(${c.get(k).toLocaleString()})</span></li>`;
      }).join("");
    }
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    mark();
  }

  function mark() {
    list.querySelectorAll("[role=option]").forEach((li, i) => li.setAttribute("aria-selected", String(i === active)));
    if (active >= 0) {
      input.setAttribute("aria-activedescendant", `tag-suggest-${active}`);
      list.querySelector(`#tag-suggest-${active}`)?.scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
  }

  function close() {
    list.hidden = true;
    shown = [];
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  function renderChips() {
    chipBox.hidden = !chips.length;
    chipBox.innerHTML = chips.map((k) => `<button type="button" class="tag-chip" data-key="${escapeHtml(k)}"
      aria-label="Remove the ${escapeHtml(tagLabel(k))} filter">${escapeHtml(tagLabel(k))}<span aria-hidden="true">×</span></button>`).join("");
  }

  function add(key) {
    key = tagKey(key);
    if (!key || chips.includes(key)) return;
    chips.push(key);
    load();
    renderChips();
    onChange();
  }

  function pick(key) {
    input.value = "";
    close();
    add(key);
    input.focus();
  }

  input.addEventListener("focus", () => { load(); if (input.value.trim()) suggest(); });
  input.addEventListener("input", () => { load(); suggest(); });
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (list.hidden || !shown.length) {
      if (e.key === "Backspace" && !input.value && chips.length) { chips.pop(); renderChips(); onChange(); }
      return;
    }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + shown.length) % shown.length;
      mark();
    } else if (e.key === "Enter" && active >= 0) {
      e.preventDefault();
      pick(shown[active]);
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    }
  });
  // pointerdown keeps the focus in the box, so the list doesn't close before the click lands.
  list.addEventListener("pointerdown", (e) => e.preventDefault());
  list.addEventListener("click", (e) => {
    const li = e.target.closest("[data-key]");
    if (li) pick(li.dataset.key);
  });
  chipBox.addEventListener("click", (e) => {
    const b = e.target.closest(".tag-chip");
    if (!b) return;
    const at = chips.indexOf(b.dataset.key);
    if (at >= 0) chips.splice(at, 1);
    renderChips();
    onChange();
    (chipBox.querySelector(".tag-chip") || input).focus();
  });

  return {
    load,
    add,
    /** Does this face have every chip? */
    matches: (r) => !chips.length || chips.every((k) => namesOf(r).has(k)),
    active: () => chips.length > 0,
    describe: () => chips.map((k) => `tag: ${tagLabel(k)}`),
    reset() { chips.length = 0; renderChips(); },
    /** A picture's Haruka tags, surest first, as {key, kind}; null when there are none to show. */
    async tagsOf(id) {
      await load();
      const nums = index?.images[id];
      return nums ? nums.map((n) => ({ key: index.tags[n], kind: KINDS[index.kinds[n]] || "tag" })) : null;
    },
  };
}
