// Addresses the page's own text links to (the welcome popup and the FAQ). A link whose address
// is still empty shows its words as plain text, so nothing ships pointing nowhere.
export const LINKS = {
  faq: "#faq",
};

// Fill in every <a data-link="..."> inside root.
export function fillLinks(root) {
  for (const a of root?.querySelectorAll("a[data-link]") ?? []) {
    const url = LINKS[a.dataset.link];
    if (!url) { a.replaceWith(a.textContent); continue; }
    a.href = url;
    if (/^https?:/.test(url)) { a.target = "_blank"; a.rel = "noopener"; }
  }
}
