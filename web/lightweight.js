// Lightweight reference browser: plain DOM, no modules. The 3D head lives in lightweight-head.js.
// Matching follows browse.js: per-axis tolerance, then sort by the geodesic
// distance between head rotations (same YXZ convention as head.js anglesToR).
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const PAGE = 60;
  const PRESETS = [
    ["Front", 0, 0], ["3/4 left", -35, 0], ["3/4 right", 35, 0], ["Profile left", -80, 0],
    ["Profile right", 80, 0], ["From above", 0, -30], ["From below", 0, 30], ["3/4 from above", 35, -25],
  ];

  let refs = [], hidden = new Set(), matches = [], shown = PAGE;
  const randomRank = new Map();

  // ---- angle math (copied from head.js / browse.js so this page stays standalone)
  const rad = (d) => (d * Math.PI) / 180;
  const wrap = (a) => ((((a + 180) % 360) + 360) % 360) - 180;
  const mul = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
  const rotX = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; };
  const rotY = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]; };
  const rotZ = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; };
  const toR = ({ yaw, pitch, roll }) => mul(mul(rotY(rad(-yaw)), rotX(rad(-pitch))), rotZ(rad(roll)));
  function distDeg(A, B) {
    let tr = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) tr += A[i][j] * B[i][j];
    return (Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180) / Math.PI;
  }
  const signed = (v) => { const n = Math.round(v); return (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n) + "°"; };
  const band = (r) => (r.confidence >= 80 ? "high" : r.confidence >= 60 ? "medium" : "low");
  const accepts = (f, v) => f === "all" || f === v || (f === "usable" && (v === "medium" || v === "high"));
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // ---- controls
  const pose = () => ({ yaw: +$("yaw").value || 0, pitch: +$("pitch").value || 0, roll: +$("roll").value || 0 });
  function setPose(p) {
    const next = { ...pose(), ...p };
    next.yaw = Math.round(wrap(next.yaw));
    next.pitch = Math.round(Math.min(90, Math.max(-90, next.pitch)));
    next.roll = Math.round(wrap(next.roll));
    for (const k of ["yaw", "pitch", "roll"]) { $(k).value = next[k]; $(k + "-r").value = next[k]; }
    // The 3D head (lightweight-head.js) listens for this and turns to match.
    document.dispatchEvent(new CustomEvent("posechange", { detail: next }));
    refresh();
  }
  // Lets the head module read and set the angle without sharing any other state.
  window.lightweightPose = { get: pose, set: setPose };
  for (const k of ["yaw", "pitch", "roll"]) {
    $(k + "-r").addEventListener("input", (e) => setPose({ [k]: +e.target.value }));
    $(k).addEventListener("change", (e) => setPose({ [k]: +e.target.value || 0 }));
  }
  for (const [name, yaw, pitch] of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.addEventListener("click", () => setPose({ yaw, pitch, roll: 0 }));
    $("presets").append(b, " ");
  }
  $("controls").addEventListener("change", refresh);
  $("search").addEventListener("input", refresh);
  $("more").addEventListener("click", () => { shown += PAGE; render(); });

  // ---- matching
  function compute() {
    const p = pose(), target = toR(p);
    const tol = { yaw: +$("t-yaw").value || 10, pitch: +$("t-pitch").value || 10, roll: +$("t-roll").value || 15 };
    const ignoreRoll = $("ignore-roll").checked, mirror = $("mirror").checked;
    const q = $("search").value.trim().toLowerCase();
    const conf = $("confidence").value, detail = $("detail").value, minPx = +$("minPixels").value;
    const best = new Map();
    for (const raw of refs) {
      if (hidden.has(raw.key) || !accepts(conf, band(raw)) || !accepts(detail, raw.detail)) continue;
      if ((raw.metrics?.[0] ?? 0) < minPx) continue;
      if (q && !`${raw.artist} ${raw.characters} ${raw.copyrights ?? ""}`.toLowerCase().includes(q)) continue;
      // A horizontal flip negates yaw and roll; pitch is unchanged.
      const versions = mirror ? [[raw, false], [{ ...raw, yaw: wrap(-raw.yaw), roll: wrap(-raw.roll) }, true]] : [[raw, false]];
      for (const [r, mirrored] of versions) {
        if (Math.abs(wrap(r.yaw - p.yaw)) > tol.yaw || Math.abs(r.pitch - p.pitch) > tol.pitch) continue;
        if (!ignoreRoll && Math.abs(wrap(r.roll - p.roll)) > tol.roll) continue;
        const dist = distDeg(target, toR(ignoreRoll ? { ...r, roll: p.roll } : r));
        const prev = best.get(r.key);
        if (!prev || dist < prev.dist) best.set(r.key, { r, mirrored, dist });
      }
    }
    matches = [...best.values()];
    const sort = $("sort").value;
    const rank = (k) => { if (!randomRank.has(k)) randomRank.set(k, Math.random()); return randomRank.get(k); };
    const by = {
      fit: (a, b) => b.r.confidence - a.r.confidence || a.dist - b.dist,
      uncertain: (a, b) => a.r.confidence - b.r.confidence || a.dist - b.dist,
      largest: (a, b) => (b.r.metrics?.[0] ?? 0) - (a.r.metrics?.[0] ?? 0) || a.dist - b.dist,
      random: (a, b) => rank(a.r.key) - rank(b.r.key),
    }[sort] ?? ((a, b) => a.dist - b.dist);
    matches.sort(by);

    const parts = [`±${tol.yaw}° yaw`, `±${tol.pitch}° pitch`, ignoreRoll ? "roll ignored" : `±${tol.roll}° roll`];
    if (mirror) parts.push("mirrored included");
    if (q) parts.push(`“${$("search").value.trim()}”`);
    $("summary").textContent = `Showing ${parts.join(", ")}. Library: ${refs.length.toLocaleString()} drawings.`;
  }

  // ---- results
  function item({ r, mirrored, dist }, i) {
    const artist = r.artist || "unknown artist";
    const link = r.url || `https://danbooru.donmai.us/posts/${r.id}`;
    return `<li><figure>
      <a href="/image/${encodeURIComponent(r.id)}" target="_blank" rel="noopener">
        <img loading="lazy" src="/thumb/${encodeURIComponent(r.key)}.jpg" class="${mirrored ? "mirrored" : ""}"
          alt="Figure ${i + 1}, by ${esc(artist)}"></a>
      <figcaption><b>Fig. ${i + 1}</b> Y${signed(r.yaw)} P${signed(r.pitch)} R${signed(r.roll)}
        (${Math.round(dist)}° away${mirrored ? ", mirrored" : ""})<br>
        ${esc(artist)} · ${band(r)} confidence · <a href="${esc(link)}" target="_blank" rel="noopener">source</a></figcaption>
    </figure></li>`;
  }
  function render() {
    const total = matches.length, n = Math.min(shown, total);
    $("count").textContent = !refs.length ? "No references loaded"
      : total ? `Figures 1–${n.toLocaleString()} of ${total.toLocaleString()}` : "No drawings at this angle";
    $("results").innerHTML = total ? matches.slice(0, n).map(item).join("")
      : refs.length ? "<li>Try a wider range, turn on mirrored images, or clear the filters.</li>" : "";
    $("more").hidden = n >= total;
    $("more").textContent = `Show more (${(total - n).toLocaleString()} left)`;
  }
  let timer = 0;
  function refresh() {
    shown = PAGE;
    clearTimeout(timer);
    timer = setTimeout(() => { compute(); render(); }, 60); // light throttle while dragging a slider
  }

  // ---- data
  const getJson = async (url) => {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  };
  Promise.all([getJson("/api/refs"), getJson("/api/feedback").catch(() => ({}))])
    .then(([data, feedback]) => {
      // Reviewed faces use their corrected angles, as in the full browser.
      const edits = feedback.edits || {};
      refs = (data.refs || []).map((r) => (edits[r.key] ? { ...r, ...edits[r.key] } : r));
      hidden = new Set(feedback.hidden || data.hidden || []);
      refresh();
    })
    .catch((err) => { $("count").textContent = `Could not load references: ${err.message}`; });
})();
