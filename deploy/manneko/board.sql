-- The bugs & suggestions board (worker.js, /manneko/api/board/). A Cloudflare D1 database bound
-- as BOARD in wrangler.jsonc. Safe to run again: it only creates what is missing.
--   npx wrangler d1 execute manneko-board --remote --file board.sql

CREATE TABLE IF NOT EXISTS threads (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  kind         TEXT    NOT NULL CHECK (kind IN ('bug', 'suggestion', 'other')),
  title        TEXT    NOT NULL,
  body         TEXT    NOT NULL DEFAULT '',
  name         TEXT    NOT NULL DEFAULT '',
  maker        INTEGER NOT NULL DEFAULT 0,          -- posted by the site's maker (moderator key)
  status       TEXT    NOT NULL DEFAULT 'open'
               CHECK (status IN ('open', 'planned', 'fixed', 'duplicate', 'declined')),
  duplicate_of INTEGER,                             -- with status 'duplicate'
  votes        INTEGER NOT NULL DEFAULT 0,          -- score: upvotes minus downvotes, kept in step with votes
  replies      INTEGER NOT NULL DEFAULT 0,          -- visible comments (the page calls replies comments)
  hidden       INTEGER NOT NULL DEFAULT 0,          -- removed by the maker; never deleted
  created      INTEGER NOT NULL,                    -- ms since 1970
  active       INTEGER NOT NULL,                    -- last post or reply, ms
  ip           TEXT    NOT NULL                     -- salted hash, for rate limits only
);
CREATE INDEX IF NOT EXISTS threads_ip ON threads (ip, created);

CREATE TABLE IF NOT EXISTS replies (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  thread_id INTEGER NOT NULL REFERENCES threads (id),
  body      TEXT    NOT NULL,
  name      TEXT    NOT NULL DEFAULT '',
  maker     INTEGER NOT NULL DEFAULT 0,
  hidden    INTEGER NOT NULL DEFAULT 0,
  created   INTEGER NOT NULL,
  ip        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS replies_thread ON replies (thread_id, created);
CREATE INDEX IF NOT EXISTS replies_ip ON replies (ip, created);

-- One vote per browser per thread, up (1) or down (-1) (voter: hash of a random id the page keeps).
CREATE TABLE IF NOT EXISTS votes (
  thread_id INTEGER NOT NULL,
  voter     TEXT    NOT NULL,
  value     INTEGER NOT NULL DEFAULT 1 CHECK (value IN (-1, 1)),
  ip        TEXT    NOT NULL,
  created   INTEGER NOT NULL,
  PRIMARY KEY (thread_id, voter)
);
CREATE INDEX IF NOT EXISTS votes_ip ON votes (ip, created);

-- Face reports: a visitor flags a reference from the viewer ("Report"): the angle does not match,
-- it is not a good reference, or something else. The maker sees the open ones on the board.
CREATE TABLE IF NOT EXISTS reports (
  id       INTEGER PRIMARY KEY AUTOINCREMENT,
  key      TEXT    NOT NULL,                       -- the face (refs.json key)
  mirrored INTEGER NOT NULL DEFAULT 0,             -- reported while shown mirrored
  angle    TEXT    NOT NULL DEFAULT '',            -- the angle shown, "Y+30 P-10 R+5"
  reason   TEXT    NOT NULL CHECK (reason IN ('angle', 'reference', 'other')),
  note     TEXT    NOT NULL DEFAULT '',
  done     INTEGER NOT NULL DEFAULT 0,             -- the maker has dealt with it
  created  INTEGER NOT NULL,
  ip       TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_open ON reports (done, key);
CREATE INDEX IF NOT EXISTS reports_ip ON reports (ip, created);
