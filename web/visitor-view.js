// Local visitor view: see the page as the public site shows it. The dev tools (the rail's Dev tools
// section, the viewer's review panel, the Straighten checkbox) are hidden and their keys stop
// working, as deploy/manneko/build.py's PUBLIC_CSS and patches do for the public site. The choice
// is kept in localStorage (mannekoVisitorView) and set before first paint by browse.html's head
// script, which only does so on localhost. Switching reloads, so the dev filters start fresh.

const KEY = "mannekoVisitorView";
export const visitorView = () => document.documentElement.classList.contains("visitor");

function setVisitorView(on) {
  try { if (on) localStorage.setItem(KEY, "1"); else localStorage.removeItem(KEY); } catch {}
  const url = new URL(location.href);
  url.searchParams.delete("visitor");
  location.replace(url);
}

document.getElementById("visitor-on")?.addEventListener("click", () => setVisitorView(true));
document.getElementById("visitor-exit")?.addEventListener("click", () => setVisitorView(false));
