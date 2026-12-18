// The Bugs & suggestions tab: a public board where anyone can post a bug, a suggestion or anything
// else, comment, and upvote or downvote posts; upvoting a post that is already there, rather than
// posting it again, keeps the same thing from being posted twice. The
// posts live behind the Worker (deploy/manneko/board.js, at api/board/). #board is the list and
// #board-<n> one post. The maker signs in with the board key to set a post's status or hide it.

import { scroller, pageTop } from "./tabs.js";
import { api, store } from "./board-api.js";

const $ = (id) => document.getElementById(id);
const view = $("view-board");

const STATUS = { open: "", planned: "Planned", fixed: "Fixed", duplicate: "Duplicate", declined: "Won’t do" };
const KIND = { bug: "Bug", suggestion: "Suggestion", other: "Other" };
const PAGE = 40;

const state = {
  threads: [], mine: new Map(), maker: false, turnstile: null,
  loadedAt: 0, loading: null, failed: "",
  kind: "all", status: "todo", sort: "votes", query: "", shown: PAGE,
  listScroll: 0, openId: null,
};

// ---- Loading ------------------------------------------------------------------------------
function load(force = false) {
  if (state.loading) return state.loading;
  if (!force && state.loadedAt && Date.now() - state.loadedAt < 60e3) return Promise.resolve();
  if (!state.loadedAt) setMsg("Loading posts…");
  state.loading = api("/threads").then((data) => {
    state.threads = data.threads;
    state.mine = new Map(Object.entries(data.mine).map(([id, v]) => [Number(id), v]));
    state.maker = !!data.maker;
    state.turnstile = data.turnstile || null;
    state.loadedAt = Date.now();
    state.failed = "";
    if (!state.maker && store.get("mannekoBoardKey")) store.set("mannekoBoardKey", "");   // key changed
  }).catch((err) => {
    state.failed = err.status === 503 ? "The board isn’t open yet. Check back soon." : err.message;
  }).finally(() => {
    state.loading = null;
    renderList();
    renderMaker();
  });
  return state.loading;
}

// ---- Words: search and "already posted?" --------------------------------------------------
const STOP = new Set("the and for with when that this have has not but are was were you your can its it's into from what how why does doesn't dont don't would could should there their them then than just like some any all only also very more most get got make makes made able want wish please site page".split(" "));
const words = (text) => (text.toLowerCase().normalize("NFKD").match(/[\p{L}\p{N}]+/gu) || []);
const keyWords = (text) => new Set(words(text).filter((w) => w.length > 2 && !STOP.has(w)).map((w) => w.replace(/(?:ing|ed|es|s)$/, "")));

function matchesQuery(t, query) {
  if (!query) return true;
  const hay = words(`${t.title} ${t.body} #${t.id}`).join(" ");
  return words(query).every((w) => hay.includes(w));
}

function similar(title, body = "") {
  const mine = keyWords(`${title} ${title} ${body}`);
  if (!mine.size) return [];
  return state.threads.map((t) => {
    const theirs = keyWords(`${t.title} ${t.title} ${t.body}`);
    let shared = 0;
    for (const w of mine) if (theirs.has(w)) shared++;
    return { t, score: shared / Math.sqrt(mine.size * Math.max(1, theirs.size)) + t.votes * 0.002 };
  }).filter((r) => r.score > 0.18).sort((a, b) => b.score - a.score).slice(0, 4).map((r) => r.t);
}

// ---- Small pieces -------------------------------------------------------------------------
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null && c !== false));
  return node;
};
const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
function ago(ms) {
  const s = (ms - Date.now()) / 1000;
  const steps = [[60, "second"], [60, "minute"], [24, "hour"], [7, "day"], [4.35, "week"]];
  let v = s;
  for (const [size, unit] of steps) {
    if (Math.abs(v) < size) return unit === "second" ? "just now" : rtf.format(Math.round(v), unit);
    v /= size;
  }
  return new Date(ms).toLocaleDateString("en", { day: "numeric", month: "short", year: "numeric" });
}
const author = (item) => (item.maker ? el("span", { className: "maker-tag", textContent: "Maker" }) : item.name || "Someone");

function statusTag(t) {
  if (t.status === "open") return null;
  const tag = el("span", { className: `status status-${t.status}`, textContent: STATUS[t.status] });
  if (t.status === "duplicate" && t.duplicate_of) {
    return el("span", { className: "status-wrap" }, tag, " of ", el("a", { href: `#board-${t.duplicate_of}`, textContent: `#${t.duplicate_of}` }));
  }
  return tag;
}

// Votes: an up arrow, the score (upvotes minus downvotes) and a down arrow. The arrow you pressed
// fills with ink; pressing it again takes the vote back.
const ARROW = '<svg viewBox="0 0 16 12" aria-hidden="true"><path d="M8 1.5 14.5 10.5H1.5Z"/></svg>';
function voteBox(t, big = false) {
  const mine = state.mine.get(t.id) || 0;
  const box = el("div", { className: big ? "votes big" : "votes", role: "group" });
  box.setAttribute("aria-label", `Votes on “${t.title}”`);
  const arrow = (value, label) => {
    const b = el("button", { type: "button", className: value > 0 ? "vote up" : "vote down", innerHTML: ARROW });
    b.setAttribute("aria-label", label);
    b.setAttribute("aria-pressed", String(mine === value));
    b.addEventListener("click", () => vote(t, mine === value ? 0 : value));
    return b;
  };
  const score = el("span", { className: "score", textContent: String(t.votes) });
  score.setAttribute("aria-label", `Score ${t.votes}`);
  box.append(arrow(1, "Upvote"), score, arrow(-1, "Downvote"));
  return box;
}

const voting = new Set();
async function vote(t, value) {
  if (voting.has(t.id)) return;
  voting.add(t.id);
  const was = state.mine.get(t.id) || 0, before = t.votes;
  const set = (v) => (v ? state.mine.set(t.id, v) : state.mine.delete(t.id));
  set(value);
  t.votes += value - was;
  repaintVotes(t);
  try {
    const out = await api(`/threads/${t.id}/vote`, { method: "POST", body: { value } });
    t.votes = out.votes;
  } catch (err) {
    set(was);
    t.votes = before;
    setMsg(err.message);
  }
  voting.delete(t.id);
  repaintVotes(t);
}
function repaintVotes(t) {
  for (const holder of view.querySelectorAll(`[data-thread="${t.id}"]`)) {
    const old = holder.querySelector(":scope > .votes");
    if (old) old.replaceWith(voteBox(t, old.classList.contains("big")));
  }
}

// ---- The list -----------------------------------------------------------------------------
const list = $("board-threads"), msg = $("board-msg");
function setMsg(text, action) {
  msg.replaceChildren(text);
  if (action) msg.append(" ", action);
}

function visible() {
  const order = {
    votes: (a, b) => b.votes - a.votes || b.active - a.active,
    new: (a, b) => b.id - a.id,
    active: (a, b) => b.active - a.active,
  }[state.sort];
  return state.threads.filter((t) =>
    (state.kind === "all" || t.kind === state.kind)
    && (state.status === "all" || (state.status === "todo" ? ["open", "planned"].includes(t.status) : t.status === state.status))
    && matchesQuery(t, state.query)).sort(order);
}

function row(t) {
  const excerpt = t.body.replace(/\s+/g, " ").slice(0, 220);
  const meta = el("p", { className: "thread-meta" },
    el("span", { className: `kind kind-${t.kind}`, textContent: KIND[t.kind] }),
    statusTag(t),
    t.hidden ? el("span", { className: "status status-hidden", textContent: "Hidden" }) : null,
    el("span", {}, `#${t.id}`),
    el("span", {}, author(t), ` · ${ago(t.created)}`),
    t.replies ? el("span", {}, `${t.replies} ${t.replies === 1 ? "comment" : "comments"}`) : null);
  const li = el("li", { className: "thread" }, voteBox(t),
    el("div", { className: "thread-main" },
      el("h3", { className: "thread-title" }, el("a", { href: `#board-${t.id}`, textContent: t.title })),
      excerpt ? el("p", { className: "thread-excerpt", textContent: excerpt }) : null,
      meta));
  li.dataset.thread = t.id;
  return li;
}

function renderList() {
  if (state.failed) {
    list.replaceChildren();
    $("board-more-row").hidden = true;
    setMsg(state.failed, el("button", { type: "button", className: "btn quiet", textContent: "Try again", onclick: () => load(true) }));
    return;
  }
  if (!state.loadedAt) return;
  const items = visible();
  list.replaceChildren(...items.slice(0, state.shown).map(row));
  $("board-more-row").hidden = items.length <= state.shown;
  const postIt = el("button", { type: "button", className: "btn quiet", textContent: "Post it", onclick: () => openCompose(state.query) });
  if (!state.threads.length) setMsg("Nothing has been posted yet. Found a bug or have an idea? You can be the first.", postIt);
  else if (!items.length && state.query) setMsg(`No posts match “${state.query}”. If it isn’t here, post it.`, postIt);
  else if (!items.length) setMsg("No posts here. Try another kind or status.");
  else setMsg(`${items.length} ${items.length === 1 ? "post" : "posts"}`);
}

$("board-more").addEventListener("click", () => { state.shown += PAGE; renderList(); });
let searchTimer;
$("board-search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { state.query = e.target.value.trim(); state.shown = PAGE; renderList(); }, 120);
});
for (const button of view.querySelectorAll("[data-kind]")) {
  button.addEventListener("click", () => {
    state.kind = button.dataset.kind;
    for (const b of view.querySelectorAll("[data-kind]")) b.setAttribute("aria-pressed", String(b === button));
    state.shown = PAGE;
    renderList();
  });
}
$("board-status").addEventListener("change", (e) => { state.status = e.target.value; state.shown = PAGE; renderList(); });
$("board-sort").addEventListener("change", (e) => { state.sort = e.target.value; renderList(); });

// ---- Spam check (Cloudflare Turnstile, once the maker turns it on) --------------------------
let turnstileReady;
function loadTurnstile() {
  turnstileReady ??= new Promise((resolve, reject) => {
    const script = el("script", { src: "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit", async: true });
    script.onload = () => resolve(window.turnstile);
    script.onerror = () => reject(new Error("The spam check could not load. Try again."));
    document.head.append(script);
  });
  return turnstileReady;
}
async function mountCheck(form) {
  if (!state.turnstile || state.maker) return;
  const slot = form.querySelector(".ts-slot");
  if (slot.dataset.widget) return;
  try {
    const ts = await loadTurnstile();
    slot.dataset.widget = ts.render(slot, {
      sitekey: state.turnstile, size: "flexible",
      theme: document.documentElement.dataset.theme === "dark" ? "dark" : "light",
    });
  } catch (err) { form.querySelector(".form-msg").textContent = err.message; }
}
function checkToken(form) {
  const id = form.querySelector(".ts-slot")?.dataset.widget;
  return id && window.turnstile ? window.turnstile.getResponse(id) || "" : "";
}
function resetCheck(form) {
  const id = form.querySelector(".ts-slot")?.dataset.widget;
  if (id && window.turnstile) window.turnstile.reset(id);
}

// ---- New post -----------------------------------------------------------------------------
const compose = $("board-compose"), newButton = $("board-new");
const PLACEHOLDER = {
  bug: "What did you do, what happened instead, and on which browser or phone?",
  suggestion: "What would you like, and what would it help you draw?",
  other: "What’s on your mind?",
};

function openCompose(title = "") {
  compose.hidden = false;
  newButton.setAttribute("aria-expanded", "true");
  if (title && !compose.title.value) compose.title.value = title;
  compose.elements.name.value ||= store.get("mannekoBoardName");
  if (location.hash !== "#board") location.hash = "#board";
  mountCheck(compose);
  showSimilar();
  compose.scrollIntoView({ block: "nearest" });
  (compose.querySelector("input[name=kind]:checked") ? compose.title : compose.querySelector("input[name=kind]")).focus();
}
function closeCompose() {
  compose.hidden = true;
  newButton.setAttribute("aria-expanded", "false");
  compose.querySelector(".form-msg").textContent = "";
}
newButton.addEventListener("click", () => (compose.hidden ? openCompose($("board-search").value.trim()) : closeCompose()));
compose.querySelector("[data-cancel]").addEventListener("click", () => { closeCompose(); newButton.focus(); });
compose.addEventListener("change", (e) => {
  if (e.target.name === "kind") compose.body.placeholder = PLACEHOLDER[e.target.value];
});

const similarBox = $("board-similar");
function showSimilar() {
  const found = similar(compose.title.value, compose.body.value);
  similarBox.hidden = !found.length;
  similarBox.querySelector("ol").replaceChildren(...found.map((t) => {
    const li = el("li", {}, voteBox(t),
      el("div", {},
        el("a", { href: `#board-${t.id}`, textContent: t.title }),
        el("p", { className: "thread-meta" },
          el("span", { className: `kind kind-${t.kind}`, textContent: KIND[t.kind] }), statusTag(t), `#${t.id}`)));
    li.dataset.thread = t.id;
    return li;
  }));
}
let similarTimer;
compose.addEventListener("input", (e) => {
  if (e.target.name !== "title" && e.target.name !== "body") return;
  clearTimeout(similarTimer);
  similarTimer = setTimeout(showSimilar, 200);
});

function lockForm(form, busy) {
  for (const b of form.querySelectorAll("button")) b.disabled = busy;
}

compose.addEventListener("submit", async (e) => {
  e.preventDefault();
  const say = compose.querySelector(".form-msg");
  const kind = compose.querySelector("input[name=kind]:checked")?.value;
  const title = compose.title.value.trim();
  if (!kind) { say.textContent = "Choose Bug, Suggestion or Other."; compose.querySelector("input[name=kind]").focus(); return; }
  if (title.length < 4) { say.textContent = "Give it a title of a few words."; compose.title.focus(); return; }
  if (state.turnstile && !state.maker && !checkToken(compose)) { say.textContent = "Finish the spam check first."; return; }
  lockForm(compose, true);
  say.textContent = "Posting…";
  try {
    const name = compose.elements.name.value.trim();
    store.set("mannekoBoardName", name);
    const { thread } = await api("/threads", { method: "POST", body: {
      kind, title, body: compose.body.value, name, website: compose.website.value, turnstile: checkToken(compose),
    } });
    state.threads.unshift(thread);
    compose.reset();
    compose.body.placeholder = "Choose Bug, Suggestion or Other first.";
    closeCompose();
    location.hash = `#board-${thread.id}`;
  } catch (err) {
    say.textContent = err.message;
  } finally {
    lockForm(compose, false);
    resetCheck(compose);
  }
});

// ---- One post -----------------------------------------------------------------------------
const page = $("board-thread"), listView = $("board-list");

async function openThread(id) {
  const box = scroller();
  if (state.openId == null) state.listScroll = box.scrollTop;
  state.openId = id;
  listView.hidden = true;
  closeCompose();
  newButton.hidden = true;
  page.hidden = false;
  box.scrollTop = pageTop();
  const cached = state.threads.find((t) => t.id === id);
  renderThread(cached, null);
  try {
    const data = await api(`/threads/${id}`);
    if (state.openId !== id) return;
    if (data.mine) state.mine.set(id, data.mine); else state.mine.delete(id);
    const i = state.threads.findIndex((t) => t.id === id);
    if (i >= 0) state.threads[i] = data.thread; else state.threads.push(data.thread);
    renderThread(data.thread, data.replies);
  } catch (err) {
    if (state.openId !== id) return;
    page.replaceChildren(backLink(), el("p", { className: "board-msg", textContent: err.status === 404 ? "That post isn’t here any more." : err.message }));
  }
}

function closeThread() {
  if (state.openId == null) return;
  state.openId = null;
  page.hidden = true;
  page.replaceChildren();
  listView.hidden = false;
  newButton.hidden = false;
  renderList();
  scroller().scrollTop = state.listScroll;
}

const backLink = () => el("a", { className: "back", href: "#board" },
  Object.assign(document.createElementNS("http://www.w3.org/2000/svg", "svg"), { innerHTML: '<path d="M13 5H1.5M5 1 1 5l4 4"/>' }), "All posts");

function renderThread(t, replies) {
  const back = backLink();
  back.querySelector("svg").setAttribute("viewBox", "0 0 14 10");
  back.querySelector("svg").setAttribute("aria-hidden", "true");
  if (!t) {
    page.replaceChildren(back, el("p", { className: "board-msg", textContent: "Loading the post…" }));
    return;
  }
  const head = el("header", { className: "thread-head" },
    el("p", { className: "thread-meta" },
      el("span", { className: `kind kind-${t.kind}`, textContent: KIND[t.kind] }), statusTag(t),
      t.hidden ? el("span", { className: "status status-hidden", textContent: "Hidden" }) : null,
      el("span", {}, `#${t.id}`)),
    el("h3", { className: "thread-page-title", textContent: t.title }),
    el("p", { className: "thread-meta" }, el("span", {}, author(t), ` · ${ago(t.created)}`)));
  const top = el("div", { className: "thread-top" }, voteBox(t, true), head);
  top.dataset.thread = t.id;
  const body = t.body ? el("p", { className: "post-body", textContent: t.body }) : null;

  const replyList = el("ol", { className: "replies" });
  if (replies) {
    replyList.append(...replies.map((r) => {
      const li = el("li", { className: r.hidden ? "reply is-hidden" : "reply" },
        el("p", { className: "reply-who" }, author(r), ` · ${ago(r.created)}`, r.hidden ? " · hidden" : ""),
        el("p", { className: "post-body", textContent: r.body }));
      if (state.maker) {
        li.append(el("button", { type: "button", className: "btn quiet", textContent: r.hidden ? "Show comment" : "Hide comment",
          onclick: () => moderateReply(r, t) }));
      }
      return li;
    }));
  }
  const count = replies ? replies.filter((r) => !r.hidden).length : t.replies;
  const repliesHead = el("h4", { className: "replies-title", textContent: count ? `${count} ${count === 1 ? "comment" : "comments"}` : "No comments yet" });

  page.replaceChildren(...[back, top, body, el("section", { className: "replies-box" }, repliesHead, replyList, replyForm(t)),
    state.maker ? makerTools(t) : null].filter(Boolean));
  page.dataset.thread = t.id;
}

function replyForm(t) {
  const form = el("form", { className: "reply-form", noValidate: true });
  form.innerHTML = `
    <label class="bfield">Add a comment <textarea class="input" name="body" rows="4" maxlength="4000" required></textarea></label>
    <label class="bfield"><span class="bfield-label">Your name <span>(optional)</span></span> <input class="input" name="name" maxlength="40" autocomplete="nickname"></label>
    <div class="hp" aria-hidden="true"><label>Website <input name="website" tabindex="-1" autocomplete="off"></label></div>
    <div class="ts-slot"></div>
    <p class="form-msg" role="status"></p>
    <div class="form-actions"><button class="btn primary" type="submit">Comment</button></div>`;
  form.elements.name.value = store.get("mannekoBoardName");
  form.addEventListener("focusin", () => mountCheck(form), { once: true });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const say = form.querySelector(".form-msg");
    const text = form.body.value.trim();
    if (!text) { say.textContent = "Write a comment first."; form.body.focus(); return; }
    if (state.turnstile && !state.maker && !checkToken(form)) { say.textContent = "Finish the spam check first."; return; }
    lockForm(form, true);
    say.textContent = "Sending…";
    try {
      const name = form.elements.name.value.trim();
      store.set("mannekoBoardName", name);
      await api(`/threads/${t.id}/replies`, { method: "POST", body: { body: text, name, website: form.website.value, turnstile: checkToken(form) } });
      await openThread(t.id);
      page.querySelector(".replies li:last-child")?.scrollIntoView({ block: "nearest" });
    } catch (err) {
      say.textContent = err.message;
      lockForm(form, false);
      resetCheck(form);
    }
  });
  return form;
}

// ---- Maker --------------------------------------------------------------------------------
function makerTools(t) {
  const box = el("form", { className: "maker-tools" });
  box.innerHTML = `
    <h4>Maker</h4>
    <div class="maker-row">
      <label class="bfield">Status <select class="select" name="status">
        ${Object.keys(STATUS).map((s) => `<option value="${s}">${STATUS[s] || "Open"}</option>`).join("")}
      </select></label>
      <label class="bfield">Duplicate of # <input class="input" name="dup" inputmode="numeric" size="5"></label>
      <button class="btn" type="submit">Save</button>
      <button class="btn" type="button" data-hide>${t.hidden ? "Show post" : "Hide post"}</button>
    </div>
    <p class="form-msg" role="status"></p>`;
  box.status.value = t.status;
  box.dup.value = t.duplicate_of || "";
  const say = box.querySelector(".form-msg");
  const send = async (body) => {
    try {
      const { thread } = await api(`/threads/${t.id}/moderate`, { method: "POST", body });
      const i = state.threads.findIndex((x) => x.id === t.id);
      if (i >= 0) state.threads[i] = thread;
      await openThread(t.id);
    } catch (err) { say.textContent = err.message; }
  };
  box.addEventListener("submit", (e) => { e.preventDefault(); send({ status: box.status.value, duplicate_of: Number(box.dup.value) || null }); });
  box.querySelector("[data-hide]").addEventListener("click", () => send({ hidden: !t.hidden }));
  return box;
}

async function moderateReply(r, t) {
  try {
    await api(`/replies/${r.id}/moderate`, { method: "POST", body: { hidden: !r.hidden } });
    await openThread(t.id);
  } catch (err) { setMsg(err.message); }
}

const makerButton = $("board-maker"), makerForm = $("board-maker-form");
function renderMaker() {
  makerButton.textContent = state.maker ? "Maker sign-out" : "Maker sign-in";
  makerForm.hidden = true;
  loadReports();
}

// Faces reported from the viewer, one row per face, most reported first. "Done" closes them.
const REASON = { angle: "Angle doesn’t match", reference: "Not a good reference", other: "Something else" };
const reportsBox = $("board-reports"), reportList = $("report-list"), reportsMsg = $("reports-msg");
async function loadReports() {
  reportsBox.hidden = !state.maker;
  if (!state.maker) return;
  reportsMsg.textContent = "Loading reports…";
  let reports;
  try { ({ reports } = await api("/reports")); } catch (err) { reportsMsg.textContent = err.message; return; }
  const faces = new Map();
  for (const r of reports) {
    const f = faces.get(r.key) ?? { key: r.key, n: 0, reasons: {}, notes: [], angles: new Set(), last: 0 };
    f.n++;
    f.reasons[r.reason] = (f.reasons[r.reason] || 0) + 1;
    if (r.note) f.notes.push(r.note);
    if (r.angle) f.angles.add(r.angle + (r.mirrored ? " (mirrored)" : ""));
    f.last = Math.max(f.last, r.created);
    faces.set(r.key, f);
  }
  const rows = [...faces.values()].sort((a, b) => b.n - a.n || b.last - a.last);
  reportsMsg.textContent = rows.length ? `${rows.length} ${rows.length === 1 ? "face" : "faces"} reported, not dealt with yet` : "No open reports.";
  reportList.replaceChildren(...rows.map((f) => {
    const img = el("img", { src: `thumb/${f.key}.webp`, alt: "", loading: "lazy", width: 72, height: 72 });
    img.addEventListener("error", () => { if (!img.dataset.tried) { img.dataset.tried = "1"; img.src = `/thumb/${f.key}.jpg`; } }, { once: false });
    const doneButton = el("button", { type: "button", className: "btn", textContent: "Done" });
    doneButton.addEventListener("click", async () => {
      doneButton.disabled = true;
      try { await api("/reports/done", { method: "POST", body: { key: f.key } }); loadReports(); }
      catch (err) { reportsMsg.textContent = err.message; doneButton.disabled = false; }
    });
    return el("li", { className: "report-row" }, img,
      el("div", { className: "report-main" },
        el("p", { className: "report-key" }, el("b", { textContent: f.key }), ` · ${f.n} ${f.n === 1 ? "report" : "reports"} · ${ago(f.last)}`),
        el("p", { className: "thread-meta" }, ...Object.entries(f.reasons).map(([k, n]) =>
          el("span", { className: "status", textContent: `${REASON[k]}${n > 1 ? ` ×${n}` : ""}` })),
          f.angles.size ? el("span", {}, [...f.angles].join(" · ")) : null),
        ...f.notes.slice(0, 5).map((note) => el("p", { className: "post-body report-note", textContent: note }))),
      doneButton);
  }));
}
makerButton.addEventListener("click", () => {
  if (state.maker) {
    store.set("mannekoBoardKey", "");
    state.maker = false;
    load(true).then(route);
    return;
  }
  makerForm.hidden = !makerForm.hidden;
  if (!makerForm.hidden) makerForm.key.focus();
});
makerForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const say = makerForm.querySelector(".form-msg");
  store.set("mannekoBoardKey", makerForm.key.value.trim());
  try {
    await api("/maker", { method: "POST", body: {} });
    makerForm.reset();
    await load(true);
    route();
  } catch (err) {
    store.set("mannekoBoardKey", "");
    say.textContent = err.message;
  }
});

// ---- Routing --------------------------------------------------------------------------------
function route() {
  const m = /^#board(?:-(\d+))?$/.exec(location.hash);
  if (!location.hash.startsWith("#board")) return;
  load();
  if (m?.[1]) openThread(Number(m[1]));
  else closeThread();
}
addEventListener("hashchange", route);
route();
