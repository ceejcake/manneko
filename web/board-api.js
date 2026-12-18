// Talking to the board's Worker (deploy/manneko/board.js, at api/board/): the board tab (board.js)
// and the viewer's Report button (report.js).

// Local testing: ?boardapi=http://localhost:8787/manneko/api/board points the page at `wrangler dev`.
export const API = (() => {
  const dev = new URLSearchParams(location.search).get("boardapi");
  return dev && /^(localhost|127\.0\.0\.1)$/.test(location.hostname) ? dev.replace(/\/$/, "") : "api/board";
})();

export const store = {
  get(key) { try { return localStorage.getItem(key) || ""; } catch { return ""; } },
  set(key, value) { try { if (value) localStorage.setItem(key, value); else localStorage.removeItem(key); } catch {} },
};
// One vote per post per browser: a random id this browser keeps (the server stores only a hash of it).
function voterId() {
  let id = store.get("mannekoVoter");
  if (!/^[\w-]{16,64}$/.test(id)) {
    id = crypto.randomUUID ? crypto.randomUUID() : [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
    store.set("mannekoVoter", id);
  }
  return id;
}

export async function api(path, { method = "GET", body } = {}) {
  const headers = { "x-voter": voterId() };
  const key = store.get("mannekoBoardKey");
  if (key) headers["x-board-key"] = key;
  if (body) headers["content-type"] = "application/json";
  let res;
  try {
    res = await fetch(API + path, { method, headers, body: body && JSON.stringify(body), cache: "no-store" });
  } catch {
    throw new Error("The board can’t be reached right now. Check your connection and try again.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error || "The board can’t be reached right now."), { status: res.status });
  return data;
}
