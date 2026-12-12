// One independent, immediately saved rating per dataset face, plus per-aspect scores (aspects.js).
import { aspectControls } from "./aspects.js";

export function qualityControls(onSave) {
  const el = document.getElementById("quality");
  const choices = ["good", "acceptable", "poor"];
  el.innerHTML = `<div class="quality-title">Reference quality
    <button class="btn small" data-value="clear">Clear</button></div>
    <div class="aspects"></div>
    <div class="aspect-name">Overall</div>
    <div class="quality-options overall">${choices.map((value, i) =>
      `<button class="btn small" data-value="${value}">${i+1} ${value[0].toUpperCase()+value.slice(1)}</button>`).join("")}</div>
    <div class="hint" role="status"></div>`;
  const status = el.querySelector('[role="status"]');
  const aspects = aspectControls(el.querySelector(".aspects"), text => { status.textContent = text; });
  let key = null, selected = null, pending = false;
  let inFlight;
  function paint() {
    aspects.disabled = pending;
    for (const b of el.querySelectorAll("button[data-value]")) {
      b.disabled = pending || !key;
      b.setAttribute("aria-pressed", String(b.dataset.value === selected));
      if (b.dataset.value === "clear") b.hidden = !selected;
    }
  }
  function show(id, rating, advance = false) {
    el.hidden = !id;
    key = id;
    selected = rating;
    aspects.show(id);
    status.textContent = advance ? "Aspects save as you pick (4–9). Overall (1–3) saves and advances."
      : "Optional · saves separately from pose.";
    paint();
  }
  function rate(value) {
    if (!pending) inFlight = save(value);
  }
  async function save(value) {
    if (!key || pending || aspects.busy || el.hidden) return;
    const target = key;
    pending = true;
    paint();
    status.textContent = "Saving…";
    try {
      if (value === "good" && !(await aspects.fillBlank(target))) return false;
      const res = await fetch("/api/quality", { method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({key:target, rating:value}) });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error);
      selected = value === "clear" ? null : value;
      status.textContent = selected ? "Saved · " + selected : "Rating cleared";
      if ("BroadcastChannel" in window) {
        const channel = new BroadcastChannel("face-reviews");
        channel.postMessage(target);
        channel.close();
      }
      onSave(target, selected);
      return true;
    } catch (err) {
      status.textContent = "Could not save quality. " + err.message;
    } finally {
      pending = false;
      paint();
    }
  }
  el.onclick = e => {
    const b = e.target.closest("button[data-value]");
    if (b) { b.blur(); rate(b.dataset.value); }
  };
  function shortcut(e) {
    if (key && !el.hidden && aspects.shortcut(e)) return true;
    if (!key || el.hidden || !["1","2","3"].includes(e.key) || e.ctrlKey || e.metaKey || e.altKey) return false;
    e.preventDefault();
    if (!e.repeat) rate(choices[Number(e.key)-1]);
    return true;
  }
  show(null);
  return {show, shortcut, wait: async () => (await aspects.wait()) && (pending ? inFlight : true),
    get busy() { return pending || aspects.busy; }};
}
