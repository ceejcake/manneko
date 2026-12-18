// Pages of the results side: References (the figures), FAQ and the Bugs & suggestions board
// (board.js), chosen by the address's hash (#faq, #board), so links, the back button and a shared address all land on the right page. The rail on
// the left is the same on every page. A later page (checking your own drawing) adds a view here.

import { fillLinks } from "./links.js";

const $ = (id) => document.getElementById(id);
const results = $("results");
const VIEWS = { refs: $("view-refs"), faq: $("view-faq"), board: $("view-board") };
const TITLES = { refs: "manneko", faq: "FAQ · manneko", board: "Bugs & suggestions · manneko" };
const tabs = [...document.querySelectorAll(".tabs .tab")];
const scrollTops = {};   // each page keeps its own place when you come back to it
let current = null;

fillLinks(VIEWS.faq);

// #faq is the FAQ; #faq-<question id> is one question on it. #board and #board-<post> the board.
const viewFromHash = () => {
  const h = location.hash;
  return h.startsWith("#faq") ? "faq" : h.startsWith("#board") ? "board" : "refs";
};
const questionFromHash = () => (location.hash.startsWith("#faq-") ? document.getElementById(location.hash.slice(5)) : null);

// The page scrolls as a whole on narrow screens, and inside .results on wide ones.
export const scroller = () => (getComputedStyle(results).overflowY === "auto" ? results : document.scrollingElement);

function show(view, { restore = true } = {}) {
  if (view === current) return;
  const box = scroller();
  if (current) scrollTops[current] = box.scrollTop;
  for (const [name, el] of Object.entries(VIEWS)) el.hidden = name !== view;
  for (const tab of tabs) {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  document.title = TITLES[view];
  current = view;
  box.scrollTop = restore && scrollTops[view] != null ? scrollTops[view] : Math.min(box.scrollTop, pageTop());
}
// Where a page starts. Phones: the pinned angle strip sits over the page top, so the tabs, not above them.
export const pageTop = () => (scroller() === results ? 0 : Math.max(0, results.offsetTop - stripHeight()));
const stripHeight = () => document.querySelector(".rail")?.getBoundingClientRect().height ?? 0;

// "References" links to "#" so it never scrolls the page itself; clear the hash without a jump.
tabs[0].addEventListener("click", (e) => {
  e.preventDefault();
  if (location.hash) history.pushState(null, "", location.pathname + location.search);
  show("refs");
});
function route() {
  show(viewFromHash());
  questionFromHash()?.scrollIntoView({ block: "start" });
}
addEventListener("hashchange", route);
addEventListener("popstate", route);
show(viewFromHash(), { restore: false });

// ---- FAQ: question index ------------------------------------------------------------------
const index = document.querySelector(".faq-index");
const questions = [...document.querySelectorAll(".faq .qa")];
for (const group of document.querySelectorAll(".faq-group")) {
  const label = Object.assign(document.createElement("p"), { textContent: group.querySelector("h3").textContent });
  const list = document.createElement("ul");
  for (const qa of group.querySelectorAll(".qa")) {
    const a = Object.assign(document.createElement("a"), { href: `#faq-${qa.id}`, textContent: qa.querySelector("h4").textContent });
    a.dataset.target = qa.id;
    a.addEventListener("click", (e) => {
      e.preventDefault();
      history.replaceState(null, "", a.hash);
      qa.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    });
    const li = document.createElement("li");
    li.append(a);
    list.append(li);
  }
  const block = document.createElement("div");
  block.append(label, list);
  index.append(block);
}
const indexLinks = [...index.querySelectorAll("a")];

// Mark the question being read: the last one whose top has passed the upper third of the view.
function markCurrent() {
  if (current !== "faq" || !indexLinks.length) return;
  const line = innerHeight / 3;
  let at = questions[0];
  for (const qa of questions) if (qa.getBoundingClientRect().top <= line) at = qa;
  for (const a of indexLinks) a.setAttribute("aria-current", String(a.dataset.target === at.id));
}
results.addEventListener("scroll", markCurrent, { passive: true });
addEventListener("scroll", markCurrent, { passive: true });
addEventListener("hashchange", markCurrent);
questionFromHash()?.scrollIntoView({ block: "start" });
markCurrent();

// ---- FAQ: "Show me" points at the part of the rail an answer talks about ---------------------
const arrow = '<svg viewBox="0 0 14 10" aria-hidden="true"><path d="M13 5H1.5M5 1 1 5l4 4"/></svg>';
for (const button of document.querySelectorAll(".faq [data-point]")) {
  button.insertAdjacentHTML("afterbegin", arrow);
  button.addEventListener("click", () => {
    const target = document.querySelector(button.dataset.point);
    if (!target) return;
    // Phones: the chart and the filters live in the settings sheet; open it first.
    const sheet = target.closest(".rail-more");
    if (sheet && !target.offsetParent && $("rail-open").getAttribute("aria-expanded") !== "true") $("rail-open").click();
    if (target.matches("details")) target.open = true;
    target.scrollIntoView({ block: "nearest", behavior: "smooth" });
    target.classList.remove("pointed");
    void target.offsetWidth;   // restart the animation on a second press
    target.classList.add("pointed");
    clearTimeout(target.pointTimer);
    target.pointTimer = setTimeout(() => target.classList.remove("pointed"), 1900);
  });
}
