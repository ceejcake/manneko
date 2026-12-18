// The welcome popup (#welcome in browse.html): shown once, on a visitor's first visit.
// Closing it in any way (Start browsing, the close button, Escape) counts as seen.
// ?welcome=1 shows it again regardless, for previews.

import { fillLinks } from "./links.js";

const SEEN = "mannekoWelcomeSeen";
const dialog = document.getElementById("welcome");

fillLinks(dialog);
// A link to another page of this site (the FAQ tab) closes the popup on the way.
for (const a of dialog?.querySelectorAll('a[href^="#"]') ?? []) a.addEventListener("click", () => dialog.close());

function seen() {
  try { return localStorage.getItem(SEEN) === "1"; } catch { return false; }
}

if (dialog) {
  const forced = new URLSearchParams(location.search).get("welcome") === "1";
  if (forced || !seen()) {
    dialog.addEventListener("close", () => {
      try { localStorage.setItem(SEEN, "1"); } catch { /* private mode: it shows again next time */ }
    }, { once: true });
    dialog.showModal();
  }
}
