// The viewer's Report button: a visitor flags the face on screen as having the wrong angle, not
// being a good reference, or something else, with an optional note. Reports go to the board's
// Worker (board-api.js); the maker sees the open ones on the board when signed in.

import { api } from "./board-api.js";

const $ = (id) => document.getElementById(id);
const viewer = $("viewer"), button = $("viewer-report"), form = $("report-form"), done = $("report-done");
const say = form.querySelector(".form-msg");
const sent = new Set();   // faces reported from this page, so a second press says so
let face = null;

const signed = (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}`;

function reset() {
  form.hidden = true;
  form.reset();
  say.textContent = "";
  button.setAttribute("aria-expanded", "false");
  button.hidden = false;
  done.hidden = !face || !sent.has(face.key);
  done.textContent = "You reported this face. Thanks, I’ll look at what happened!";
  if (!done.hidden) button.hidden = true;
}

viewer.addEventListener("viewerface", (e) => { face = e.detail; reset(); });
viewer.addEventListener("close", () => { face = null; reset(); });

button.addEventListener("click", () => {
  const open = form.hidden;
  form.hidden = !open;
  button.setAttribute("aria-expanded", String(open));
  if (open) {
    form.scrollIntoView({ block: "nearest" });
    form.querySelector("input[name=reason]").focus();
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!face) return;
  const reason = form.querySelector("input[name=reason]:checked")?.value;
  if (!reason) { say.textContent = "Choose what’s wrong with this face."; form.querySelector("input[name=reason]").focus(); return; }
  const r = face;
  const submit = form.querySelector("button[type=submit]");
  submit.disabled = true;
  say.textContent = "Sending…";
  try {
    await api("/reports", { method: "POST", body: {
      key: r.key, mirrored: !!r.mirrored, angle: `Y${signed(r.yaw)} P${signed(r.pitch)} R${signed(r.roll)}`,
      reason, note: form.elements.note.value, website: form.elements.website.value,
    } });
    sent.add(r.key);
    if (face === r) reset();
  } catch (err) {
    say.textContent = err.status ? err.message : "The report couldn’t be sent. Check your connection and try again.";
  } finally {
    submit.disabled = false;
  }
});
