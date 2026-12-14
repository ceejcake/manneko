// Results header: the Range / Sort / Practice dropdowns and the images-per-row control.
// Self-contained: it works on the markup in browse.html and the #grid browse.js fills.

// ---- dropdown menus (<details class="menu">) --------------------------------
const menus = [...document.querySelectorAll(".menu")];
for (const menu of menus) {
  menu.addEventListener("toggle", () => {
    if (!menu.open) return;
    for (const other of menus) if (other !== menu) other.open = false;
    placePanel(menu);
  });
}
// Panels hang from their button's right edge. When the toolbar wraps under the title, that
// pushes them past the left of the results column, which clips them (the rail's settings
// showed through instead): open them rightwards from the button's left edge there.
function placePanel(menu) {
  const panel = menu.querySelector(".menu-panel");
  panel.classList.remove("from-left");
  if (getComputedStyle(menu).position === "static") return;  // narrow layout: full-width sheet
  const bound = menu.closest(".results-head")?.getBoundingClientRect();
  if (bound && panel.getBoundingClientRect().left < bound.left) panel.classList.add("from-left");
}
// Close on a click outside, or with Escape (focus returns to the menu's button).
document.addEventListener("pointerdown", (e) => {
  for (const menu of menus) if (menu.open && !menu.contains(e.target)) menu.open = false;
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  const menu = menus.find((m) => m.open);
  if (!menu) return;
  menu.open = false;
  menu.querySelector("summary").focus();
});
// Starting a timed session opens the viewer: put the menu away first.
document.getElementById("practice-panel")?.addEventListener("click", (e) => {
  if (e.target.closest("#practice-start")) document.getElementById("practice-menu").open = false;
});

// ---- images per row -----------------------------------------------------------
// Unset = the grid fits as many as it can (auto-fill). Once you press − or +, the
// count is fixed and remembered in this browser.
const KEY = "refBrowserCols";
const MIN_TILE = 72; // px: below this a thumbnail stops being useful
const grid = document.getElementById("grid");
const out = document.getElementById("cols-n");
const minus = document.getElementById("cols-minus");
const plus = document.getElementById("cols-plus");

function columnsNow() {
  return getComputedStyle(grid).gridTemplateColumns.split(" ").filter(Boolean).length || 1;
}
function maxColumns() {
  const gap = parseFloat(getComputedStyle(grid).columnGap) || 0;
  return Math.max(1, Math.floor((grid.clientWidth + gap) / (MIN_TILE + gap)));
}
function paint() {
  const n = columnsNow();
  const gap = parseFloat(getComputedStyle(grid).columnGap) || 0;
  const tile = (grid.clientWidth - gap * (n - 1)) / n;
  grid.classList.toggle("dense", tile < 140); // captions drop the byline and swatch
  grid.classList.toggle("tight", tile < 100); // captions go entirely
  out.value = String(n);
  minus.disabled = n <= 1;
  plus.disabled = n >= maxColumns();
}
function setColumns(n) {
  if (n) {
    grid.style.setProperty("--cols", String(n));
    grid.classList.add("fixed-cols");
  } else {
    grid.style.removeProperty("--cols");
    grid.classList.remove("fixed-cols");
  }
  try { n ? localStorage.setItem(KEY, String(n)) : localStorage.removeItem(KEY); } catch { /* storage blocked */ }
  paint();
}
minus.addEventListener("click", () => setColumns(Math.max(1, columnsNow() - 1)));
plus.addEventListener("click", () => setColumns(Math.min(maxColumns(), columnsNow() + 1)));
// Double-click the number to go back to fitting the width.
out.addEventListener("dblclick", () => setColumns(0));

let saved = 0;
try { saved = Number(localStorage.getItem(KEY)) || 0; } catch { /* storage blocked */ }
setColumns(saved);
new ResizeObserver(paint).observe(grid);
