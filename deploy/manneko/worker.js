// hyoseong.dev/manneko: the public reference browser.
// The page, scripts and data are this Worker's static assets (dist/manneko/site); full views
// (img/) and grid crops (thumb/) come from the R2 bucket. Read-only apart from the training page
// and the bugs & suggestions board (board.js, /manneko/api/board/); anything else but GET/HEAD is refused.
import { board } from "./board.js";

const PREFIX = "/manneko";
// Crops are WebP; the .jpg ones from before 2026-12-14 stay reachable for pages cached back then.
const OBJECT = /^\/(img\/\d+\.webp|thumb\/\d+_\d+\.(?:webp|jpg))$/;

// /manneko/train: the phone training page (deploy/manneko/train_pack.py, train_import.py). The page
// itself is a static asset; its queue, images and answers live in R2 under train/ and need the
// sign-in cookie, which the page gets by sending the TRAIN_KEY secret once.
const TRAIN = PREFIX + "/train";
const COOKIE = "mk_train";
const BOARD = PREFIX + "/api/board";
const json = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status, headers: { "content-type": "application/json", "cache-control": "no-store" },
});

async function sha256(text) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function signedIn(request, env) {
  if (!env.TRAIN_KEY) return false;
  const m = /(?:^|;\s*)mk_train=([0-9a-f]{64})/.exec(request.headers.get("cookie") || "");
  return !!m && m[1] === await sha256("manneko-train:" + env.TRAIN_KEY);
}

async function train(request, env, path) {
  const method = request.method;
  if (path === "/api/login" && method === "POST") {
    const body = await request.json().catch(() => ({}));
    if (!env.TRAIN_KEY || typeof body.key !== "string" || body.key.trim() !== env.TRAIN_KEY) {
      await new Promise((r) => setTimeout(r, 800));   // slows guessing
      return json({ error: "That key is not right." }, 403);
    }
    const res = json({ ok: true });
    res.headers.set("set-cookie", `${COOKIE}=${await sha256("manneko-train:" + env.TRAIN_KEY)}; Path=${TRAIN}; `
      + "Max-Age=7776000; HttpOnly; Secure; SameSite=Strict");
    return res;
  }
  if (!path.startsWith("/api/") && !path.startsWith("/img/")) return null;   // the page: static asset
  if (!await signedIn(request, env)) return json({ error: "Sign in first." }, 401);

  if (path === "/api/pack" && method === "GET") {
    const [pack, done] = await Promise.all([env.IMAGES.get("train/pack.json"), env.IMAGES.get("train/done.json")]);
    if (!pack) return json({ error: "No training queue uploaded yet (train_pack.py)." }, 404);
    const doneText = done ? await done.text() : "{}";
    return new Response(`{"pack":${await pack.text()},"done":${doneText}}`, {
      headers: { "content-type": "application/json", "cache-control": "no-store" },
    });
  }
  if (path === "/api/save" && method === "POST") {
    // A batch of answers from the page. Each batch is kept whole as its own object (what
    // train_import.py reads); done.json is only the page's record of what was answered.
    if (!(request.headers.get("content-type") || "").startsWith("application/json")) return json({ error: "JSON only." }, 415);
    const text = await request.text();
    if (text.length > 1 << 20) return json({ error: "Batch too large." }, 413);
    let body;
    try { body = JSON.parse(text); } catch { return json({ error: "Bad JSON." }, 400); }
    const answers = Array.isArray(body.answers) ? body.answers : [];
    if (!answers.length || answers.length > 500 || typeof body.batch !== "string" || !/^[\w-]{8,64}$/.test(body.batch)) {
      return json({ error: "Bad batch." }, 400);
    }
    for (const a of answers) {
      if (typeof a?.key !== "string" || a.key.length > 80 || !["q", "a"].includes(a.t)) return json({ error: "Bad answer." }, 400);
    }
    // The batch id comes from the page, so a batch resent after a dropped connection overwrites itself.
    await env.IMAGES.put(`train/inbox/${body.batch}.json`, JSON.stringify({ received: Date.now(), answers }),
      { httpMetadata: { contentType: "application/json" } });
    const doneObj = await env.IMAGES.get("train/done.json");
    const done = doneObj ? await doneObj.json() : {};
    for (const a of answers) {
      if (a.undo) delete done[a.key];
      else done[a.key] = a.t === "q" ? a.rating : a.skip ? "skip" : "angle";
    }
    await env.IMAGES.put("train/done.json", JSON.stringify(done), { httpMetadata: { contentType: "application/json" } });
    return json({ ok: true, answered: Object.keys(done).length });
  }
  const img = /^\/img\/([\w-]+\.webp)$/.exec(path);
  if (img && (method === "GET" || method === "HEAD")) {
    const obj = await env.IMAGES.get("train/img/" + img[1]);
    if (!obj) return new Response("Not found", { status: 404 });
    const headers = new Headers({ "content-type": "image/webp", etag: obj.httpEtag,
                                  "cache-control": "private, max-age=2592000, immutable" });
    return new Response(method === "HEAD" ? null : obj.body, { headers });
  }
  return json({ error: "Unknown endpoint" }, 404);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname === PREFIX) return Response.redirect(`${url.origin}${PREFIX}/${url.search}`, 301);
    if (!url.pathname.startsWith(PREFIX + "/")) return new Response("Not found", { status: 404 });
    if (url.pathname === TRAIN) return Response.redirect(`${url.origin}${TRAIN}/`, 301);
    if (url.pathname.startsWith(TRAIN + "/")) {
      const res = await train(request, env, url.pathname.slice(TRAIN.length));
      if (res) return res;
    }
    if (url.pathname.startsWith(BOARD + "/")) return board(request, env, url.pathname.slice(BOARD.length));
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
    }
    const path = url.pathname.slice(PREFIX.length);

    const m = OBJECT.exec(path);
    if (m) {
      const cache = caches.default;
      const hit = await cache.match(request);
      if (hit) return hit;
      const obj = await env.IMAGES.get(m[1]);
      if (!obj) return new Response("Not found", { status: 404 });
      const headers = new Headers();
      obj.writeHttpMetadata(headers);
      headers.set("etag", obj.httpEtag);
      headers.set("cache-control", "public, max-age=604800");
      const res = new Response(request.method === "HEAD" ? null : obj.body, { headers });
      if (request.method === "GET") ctx.waitUntil(cache.put(request, res.clone()));
      return res;
    }

    const asset = new URL(request.url);
    // "/" serves index.html; asking for "/index.html" itself gets a redirect to "/" (outside /manneko).
    asset.pathname = path;
    const res = await env.ASSETS.fetch(new Request(asset, request));
    const loc = res.headers.get("location");
    if (res.status >= 300 && res.status < 400 && loc) {
      // Asset redirects (e.g. /index.html -> /) are relative to the assets, so keep them under /manneko.
      const target = new URL(loc, asset);
      return Response.redirect(`${url.origin}${PREFIX}${target.pathname}${target.search}`, res.status);
    }
    if (!res.ok) return res;
    const out = new Response(res.body, res);
    // build.py gives everything the page loads an address with ?v=<hash of the file>: that address
    // never serves anything else, so browsers keep it for good and a return visit fetches only the
    // page. The page itself, and anything asked for without a version, stays fresh.
    const fixed = url.searchParams.has("v") && !/(\/|\.html)$/.test(path);
    out.headers.set("cache-control", fixed ? "public, max-age=31536000, immutable" : "public, max-age=300");
    out.headers.set("x-content-type-options", "nosniff");
    out.headers.set("referrer-policy", "strict-origin-when-cross-origin");
    return out;
  },
};
