// hyoseong.dev/manneko: the public reference browser.
// The page, scripts and data are this Worker's static assets (dist/manneko/site); full views
// (img/) and grid crops (thumb/) come from the R2 bucket. Read-only: anything but GET/HEAD is refused.
const PREFIX = "/manneko";
// Crops are WebP; the .jpg ones from before 2026-12-14 stay reachable for pages cached back then.
const OBJECT = /^\/(img\/\d+\.webp|thumb\/\d+_\d+\.(?:webp|jpg))$/;

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname === PREFIX) return Response.redirect(`${url.origin}${PREFIX}/${url.search}`, 301);
    if (!url.pathname.startsWith(PREFIX + "/")) return new Response("Not found", { status: 404 });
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
