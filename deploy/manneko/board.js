// The bugs & suggestions board: /manneko/api/board/*. Threads, replies (comments), up/down votes
// and face reports (the viewer's Report button; only the maker can read them) live in
// the D1 database bound as BOARD (board.sql). Anyone may read and post without an account; the
// maker moderates with BOARD_KEY (or TRAIN_KEY when BOARD_KEY is not set), sent as x-board-key.
//
// Against spam: per-visitor rate limits (by a salted hash of the address, never the address
// itself), a hidden form field bots fill in, size limits, and, once TURNSTILE_SECRET and
// TURNSTILE_SITEKEY are set, a Cloudflare Turnstile check on every new post and reply.

const LIMITS = { title: 120, body: 4000, name: 40 };
const PER_HOUR = { threads: 5, replies: 20, votes: 60, reports: 30 };
const REASONS = ["angle", "reference", "other"];
const KINDS = ["bug", "suggestion", "other"];
const STATUSES = ["open", "planned", "fixed", "duplicate", "declined"];
const HOUR = 3600e3;

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status, headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

async function sha256(text) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const makerKey = (env) => env.BOARD_KEY || env.TRAIN_KEY || "";
const isMaker = (request, env) => !!makerKey(env) && request.headers.get("x-board-key") === makerKey(env);

// Text as people typed it, minus control characters (newlines and tabs stay) and outer space.
function clean(value, max) {
  if (typeof value !== "string") return "";
  return value.replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, "").replace(/\r\n?/g, "\n").trim().slice(0, max);
}

async function readJson(request) {
  if (!(request.headers.get("content-type") || "").startsWith("application/json")) throw new BoardError("JSON only.", 415);
  const text = await request.text();
  if (text.length > 16384) throw new BoardError("That is too long.", 413);
  try { return JSON.parse(text); } catch { throw new BoardError("Bad request.", 400); }
}

class BoardError extends Error {
  constructor(message, status = 400) { super(message); this.status = status; }
}

async function checkHuman(body, request, env) {
  if (body.website) throw new BoardError("Could not post that.", 400);   // the hidden field: a bot
  if (!env.TURNSTILE_SECRET) return;
  const form = new FormData();
  form.append("secret", env.TURNSTILE_SECRET);
  form.append("response", String(body.turnstile || ""));
  const ip = request.headers.get("cf-connecting-ip");
  if (ip) form.append("remoteip", ip);
  const res = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", { method: "POST", body: form });
  const out = await res.json().catch(() => ({}));
  if (!out.success) throw new BoardError("The spam check did not pass. Try again.", 403);
}

async function underLimit(db, table, ip, max) {
  const row = await db.prepare(`SELECT COUNT(*) AS n FROM ${table} WHERE ip = ? AND created > ?`)
    .bind(ip, Date.now() - HOUR).first();
  if (row.n >= max) throw new BoardError("You have posted a lot in the last hour. Try again later.", 429);
}

const THREAD_FIELDS = "id, kind, title, body, name, maker, status, duplicate_of, votes, replies, hidden, created, active";

export async function board(request, env, path) {
  const cors = env.DEV === "1";   // local testing only: the page on another port
  const send = (res) => {
    if (cors) {
      res.headers.set("access-control-allow-origin", "*");
      res.headers.set("access-control-allow-headers", "content-type, x-voter, x-board-key");
    }
    return res;
  };
  if (request.method === "OPTIONS") return send(new Response(null, { status: cors ? 204 : 405 }));
  try {
    return send(await route(request, env, path));
  } catch (err) {
    if (err instanceof BoardError) return send(json({ error: err.message }, err.status));
    console.error(err);
    return send(json({ error: "Something went wrong on the server." }, 500));
  }
}

async function route(request, env, path) {
  const db = env.BOARD;
  if (!db) return json({ error: "The board is not set up yet." }, 503);
  const method = request.method;
  const maker = isMaker(request, env);
  const ip = (await sha256(`manneko-board:${request.headers.get("cf-connecting-ip") || "local"}:${makerKey(env)}`)).slice(0, 32);
  const voterHeader = request.headers.get("x-voter") || "";
  const voter = /^[\w-]{16,64}$/.test(voterHeader) ? (await sha256("manneko-voter:" + voterHeader)).slice(0, 32) : "";

  if (path === "/threads" && method === "GET") {
    const { results } = await db.prepare(
      `SELECT ${THREAD_FIELDS} FROM threads ${maker ? "" : "WHERE hidden = 0"} ORDER BY id DESC LIMIT 1000`).all();
    const mine = {};   // thread id -> this browser's vote, 1 or -1
    if (voter) {
      for (const r of (await db.prepare("SELECT thread_id, value FROM votes WHERE voter = ?").bind(voter).all()).results) mine[r.thread_id] = r.value;
    }
    return json({ threads: results, mine, maker, turnstile: env.TURNSTILE_SECRET ? env.TURNSTILE_SITEKEY || null : null });
  }

  if (path === "/maker" && method === "POST") {
    if (!maker) {
      await new Promise((r) => setTimeout(r, 800));   // slows guessing
      throw new BoardError("That key is not right.", 403);
    }
    return json({ ok: true });
  }

  if (path === "/threads" && method === "POST") {
    const body = await readJson(request);
    const kind = KINDS.includes(body.kind) ? body.kind : null;
    const title = clean(body.title, LIMITS.title);
    const text = clean(body.body, LIMITS.body);
    const name = clean(body.name, LIMITS.name).replace(/\s+/g, " ");
    if (!kind) throw new BoardError("Choose Bug, Suggestion or Other.");
    if (title.length < 4) throw new BoardError("Give it a title of a few words.");
    if (!maker) {
      await checkHuman(body, request, env);
      await underLimit(db, "threads", ip, PER_HOUR.threads);
    }
    const now = Date.now();
    const row = await db.prepare(
      `INSERT INTO threads (kind, title, body, name, maker, created, active, ip) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
       RETURNING ${THREAD_FIELDS}`).bind(kind, title, text, name, maker ? 1 : 0, now, now, ip).first();
    return json({ thread: row }, 201);
  }

  const one = /^\/threads\/(\d+)(\/replies|\/vote|\/moderate)?$/.exec(path);
  if (one) {
    const id = Number(one[1]);
    const thread = await db.prepare(`SELECT ${THREAD_FIELDS} FROM threads WHERE id = ?`).bind(id).first();
    if (!thread || (thread.hidden && !maker)) throw new BoardError("That post is not here any more.", 404);
    const action = one[2];

    if (!action && method === "GET") {
      const { results } = await db.prepare(
        `SELECT id, body, name, maker, hidden, created FROM replies WHERE thread_id = ? ${maker ? "" : "AND hidden = 0"} ORDER BY created`)
        .bind(id).all();
      const mine = voter ? (await db.prepare("SELECT value FROM votes WHERE thread_id = ? AND voter = ?").bind(id, voter).first())?.value ?? 0 : 0;
      return json({ thread, replies: results, mine, maker });
    }

    if (action === "/replies" && method === "POST") {
      const body = await readJson(request);
      const text = clean(body.body, LIMITS.body);
      const name = clean(body.name, LIMITS.name).replace(/\s+/g, " ");
      if (!text) throw new BoardError("Write a comment first.");
      if (!maker) {
        await checkHuman(body, request, env);
        await underLimit(db, "replies", ip, PER_HOUR.replies);
      }
      const now = Date.now();
      const [inserted] = await db.batch([
        db.prepare(`INSERT INTO replies (thread_id, body, name, maker, created, ip) VALUES (?, ?, ?, ?, ?, ?)
                    RETURNING id, body, name, maker, hidden, created`).bind(id, text, name, maker ? 1 : 0, now, ip),
        db.prepare("UPDATE threads SET replies = replies + 1, active = ? WHERE id = ?").bind(now, id),
      ]);
      return json({ reply: inserted.results[0] }, 201);
    }

    if (action === "/vote" && method === "POST") {
      if (!voter) throw new BoardError("Bad request.");
      // value 1 is an upvote, -1 a downvote, 0 takes this browser's vote back.
      const body = await readJson(request);
      const value = [1, -1, 0].includes(body.value) ? body.value : null;
      if (value === null) throw new BoardError("Bad request.");
      if (value) await underLimit(db, "votes", ip, PER_HOUR.votes);
      await db.batch([
        value ? db.prepare(`INSERT INTO votes (thread_id, voter, value, ip, created) VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT (thread_id, voter) DO UPDATE SET value = excluded.value`).bind(id, voter, value, ip, Date.now())
              : db.prepare("DELETE FROM votes WHERE thread_id = ? AND voter = ?").bind(id, voter),
        db.prepare("UPDATE threads SET votes = (SELECT COALESCE(SUM(value), 0) FROM votes WHERE thread_id = ?) WHERE id = ?").bind(id, id),
      ]);
      const row = await db.prepare("SELECT votes FROM threads WHERE id = ?").bind(id).first();
      return json({ votes: row.votes, mine: value });
    }

    if (action === "/moderate" && method === "POST") {
      if (!maker) throw new BoardError("Only the maker can do that.", 403);
      const body = await readJson(request);
      const status = STATUSES.includes(body.status) ? body.status : thread.status;
      const dup = status === "duplicate" ? Number(body.duplicate_of) || null : null;
      if (status === "duplicate" && (!dup || dup === id)) throw new BoardError("Give the number of the post it duplicates.");
      const hidden = typeof body.hidden === "boolean" ? (body.hidden ? 1 : 0) : thread.hidden;
      const row = await db.prepare(`UPDATE threads SET status = ?, duplicate_of = ?, hidden = ? WHERE id = ? RETURNING ${THREAD_FIELDS}`)
        .bind(status, dup, hidden, id).first();
      return json({ thread: row });
    }
  }

  if (path === "/reports" && method === "POST") {
    const body = await readJson(request);
    const key = typeof body.key === "string" && /^[\w.:-]{1,80}$/.test(body.key) ? body.key : null;
    const reason = REASONS.includes(body.reason) ? body.reason : null;
    if (!key) throw new BoardError("Bad request.");
    if (!reason) throw new BoardError("Choose what is wrong with this face.");
    if (body.website) throw new BoardError("Could not send that.", 400);
    if (!maker) await underLimit(db, "reports", ip, PER_HOUR.reports);
    await db.prepare("INSERT INTO reports (key, mirrored, angle, reason, note, created, ip) VALUES (?, ?, ?, ?, ?, ?, ?)")
      .bind(key, body.mirrored ? 1 : 0, clean(body.angle, 40), reason, clean(body.note, 1000), Date.now(), ip).run();
    return json({ ok: true }, 201);
  }
  if (path === "/reports" && method === "GET") {
    if (!maker) throw new BoardError("Only the maker can do that.", 403);
    const { results } = await db.prepare(
      "SELECT id, key, mirrored, angle, reason, note, created FROM reports WHERE done = 0 ORDER BY created DESC LIMIT 2000").all();
    return json({ reports: results });
  }
  if (path === "/reports/done" && method === "POST") {
    if (!maker) throw new BoardError("Only the maker can do that.", 403);
    const body = await readJson(request);
    if (typeof body.key !== "string") throw new BoardError("Bad request.");
    await db.prepare("UPDATE reports SET done = 1 WHERE key = ? AND done = 0").bind(body.key).run();
    return json({ ok: true });
  }

  const reply = /^\/replies\/(\d+)\/moderate$/.exec(path);
  if (reply && method === "POST") {
    if (!maker) throw new BoardError("Only the maker can do that.", 403);
    const body = await readJson(request);
    const row = await db.prepare("SELECT thread_id, hidden FROM replies WHERE id = ?").bind(Number(reply[1])).first();
    if (!row) throw new BoardError("That comment is not here any more.", 404);
    const hidden = body.hidden === true ? 1 : 0;
    await db.batch([
      db.prepare("UPDATE replies SET hidden = ? WHERE id = ?").bind(hidden, Number(reply[1])),
      db.prepare("UPDATE threads SET replies = (SELECT COUNT(*) FROM replies WHERE thread_id = ? AND hidden = 0) WHERE id = ?")
        .bind(row.thread_id, row.thread_id),
    ]);
    return json({ ok: true, hidden: !!hidden });
  }

  throw new BoardError("Unknown endpoint.", 404);
}
