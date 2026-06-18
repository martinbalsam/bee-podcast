#!/usr/bin/env python3
"""
Stage 5: Local web app for the BEE podcast film/director database.

A tiny Flask server over bee.db:
  - serves a single-page UI (web/index.html)
  - JSON API for search, browse, and entity detail
  - live TMDB / Open Library cover images (cached in-memory)
  - serves local episode audio with HTTP Range support (instant seeking)

Run:  ./.venv/bin/python app.py   then open http://127.0.0.1:5005
Needs TMDB_API_KEY in the environment for images (search/browse work without it).
"""

import json
import os
import sqlite3
from pathlib import Path

import requests
from flask import Flask, g, jsonify, request, send_file, abort

ROOT = Path(__file__).parent
DB_PATH = ROOT / "bee.db"
TMDB_KEY = os.getenv("TMDB_API_KEY")
TMDB_IMG = "https://image.tmdb.org/t/p/w185"

app = Flask(__name__, static_folder=None)
_img_cache: dict[str, str | None] = {}
_http = requests.Session()
_http.headers.update({"User-Agent": "bee-podcast-db/1.0"})


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close(_exc):
    if (conn := g.pop("db", None)):
        conn.close()


def entity_dict(row: sqlite3.Row) -> dict:
    return {
        "rid": row["rid"], "type": row["type"],
        "name": row["canonical_name"], "year": row["year"],
        "external_id": row["external_id"], "source": row["source"],
        "resolved": bool(row["resolved"]),
        "mention_count": row["mention_count"],
    }


# ---------------------------------------------------------------------------
# API: browse / search / detail
# ---------------------------------------------------------------------------

@app.get("/api/browse")
def api_browse():
    etype = request.args.get("type", "film")
    sort = request.args.get("sort", "count")
    q = request.args.get("q", "").strip()
    resolved_only = request.args.get("resolved", "1") == "1"
    limit = int(request.args.get("limit", 60))
    offset = int(request.args.get("offset", 0))

    where = ["type = ?"]
    args: list = [etype]
    if resolved_only:
        where.append("resolved = 1")
    if q:
        where.append("(canonical_name LIKE ? OR variants LIKE ?)")
        args += [f"%{q}%", f"%{q}%"]
    order = "canonical_name COLLATE NOCASE" if sort == "name" else "mention_count DESC, canonical_name COLLATE NOCASE"

    sql = f"""SELECT rowid AS rid, type, canonical_name, year, external_id,
                     source, resolved, mention_count
              FROM entities WHERE {' AND '.join(where)}
              ORDER BY {order} LIMIT ? OFFSET ?"""
    rows = db().execute(sql, args + [limit, offset]).fetchall()
    total = db().execute(
        f"SELECT COUNT(*) FROM entities WHERE {' AND '.join(where)}", args
    ).fetchone()[0]
    counts = dict(db().execute(
        "SELECT type, COUNT(*) FROM entities WHERE resolved=1 GROUP BY type"
    ).fetchall())
    return jsonify({"items": [entity_dict(r) for r in rows],
                    "total": total, "type_counts": counts,
                    "offset": offset, "limit": limit})


@app.get("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    etype = request.args.get("type", "")
    depth = request.args.get("depth", "")
    fts = request.args.get("fts", "0") == "1"
    if not q:
        return jsonify({"items": []})

    if fts:
        # Entities whose mentions match the full-text query.
        sql = """SELECT DISTINCT e.rowid AS rid, e.type, e.canonical_name,
                        e.year, e.external_id, e.source, e.resolved, e.mention_count
                 FROM mentions_fts f
                 JOIN mentions m ON m.id = f.mention_id
                 JOIN entities e ON e.id = m.entity_id
                 WHERE mentions_fts MATCH ?"""
        args = [q]
        rows = db().execute(sql + " ORDER BY e.mention_count DESC LIMIT 100", args).fetchall()
        return jsonify({"items": [entity_dict(r) for r in rows], "mode": "fts"})

    where = ["(e.canonical_name LIKE ? OR e.variants LIKE ?)"]
    args = [f"%{q}%", f"%{q}%"]
    if etype:
        where.append("e.type = ?"); args.append(etype)
    having = ""
    if depth:
        where.append("EXISTS (SELECT 1 FROM mentions m WHERE m.entity_id=e.id AND m.depth=?)")
        args.append(depth)
    sql = f"""SELECT e.rowid AS rid, e.type, e.canonical_name, e.year,
                     e.external_id, e.source, e.resolved, e.mention_count
              FROM entities e WHERE {' AND '.join(where)}
              ORDER BY e.resolved DESC, e.mention_count DESC,
                       e.canonical_name COLLATE NOCASE LIMIT 100"""
    rows = db().execute(sql, args).fetchall()
    return jsonify({"items": [entity_dict(r) for r in rows], "mode": "name"})


@app.get("/api/entity")
def api_entity():
    rid = request.args.get("rid", type=int)
    erow = db().execute(
        """SELECT rowid AS rid, id, type, canonical_name, year, external_id,
                  source, resolved, variants, mention_count
           FROM entities WHERE rowid = ?""", [rid]).fetchone()
    if not erow:
        abort(404)
    ent = entity_dict(erow)
    ent["variants"] = json.loads(erow["variants"] or "[]")

    mrows = db().execute(
        """SELECT m.id, m.start_seconds, m.end_seconds, m.depth, m.stance,
                  m.is_episode_focus, m.heard_as, m.summary, m.key_points,
                  m.notable_quote, ep.id AS episode_id, ep.title AS ep_title,
                  ep.date AS ep_date, ep.duration_seconds
           FROM mentions m JOIN episodes ep ON ep.id = m.episode_id
           WHERE m.entity_id = ?
           ORDER BY CASE m.depth WHEN 'in_depth' THEN 0 WHEN 'discussed' THEN 1
                    WHEN 'mentioned' THEN 2 ELSE 3 END, ep.date""",
        [erow["id"]]).fetchall()
    ent["mentions"] = [{
        "id": r["id"], "start": r["start_seconds"], "end": r["end_seconds"],
        "depth": r["depth"], "stance": r["stance"],
        "focus": bool(r["is_episode_focus"]), "heard_as": r["heard_as"],
        "summary": r["summary"],
        "key_points": json.loads(r["key_points"] or "[]"),
        "quote": r["notable_quote"], "episode_id": r["episode_id"],
        "episode_title": r["ep_title"], "episode_date": r["ep_date"],
        "episode_duration": r["duration_seconds"],
    } for r in mrows]
    return jsonify(ent)


@app.get("/api/episodes")
def api_episodes():
    rows = db().execute(
        """SELECT ep.id, ep.date, ep.title, ep.duration_seconds,
                  COUNT(m.id) AS mention_count,
                  COUNT(DISTINCT m.entity_id) AS topic_count
           FROM episodes ep LEFT JOIN mentions m ON m.episode_id = ep.id
           GROUP BY ep.id ORDER BY ep.date DESC""").fetchall()
    return jsonify([{
        "id": r["id"], "date": r["date"], "title": r["title"],
        "duration": r["duration_seconds"],
        "mention_count": r["mention_count"], "topic_count": r["topic_count"],
    } for r in rows])


@app.get("/api/episode")
def api_episode():
    eid = request.args.get("id", type=int)
    ep = db().execute(
        "SELECT id, date, title, duration_seconds FROM episodes WHERE id=?",
        [eid]).fetchone()
    if not ep:
        abort(404)
    rows = db().execute(
        """SELECT m.start_seconds, m.end_seconds, m.depth, m.stance,
                  m.is_episode_focus, m.heard_as, m.summary, m.key_points,
                  m.notable_quote, e.rowid AS rid, e.type, e.canonical_name,
                  e.year, e.resolved
           FROM mentions m JOIN entities e ON e.id = m.entity_id
           WHERE m.episode_id = ?
           ORDER BY (m.start_seconds IS NULL), m.start_seconds""",
        [eid]).fetchall()
    topics = [{
        "rid": r["rid"], "type": r["type"], "name": r["canonical_name"],
        "year": r["year"], "resolved": bool(r["resolved"]),
        "start": r["start_seconds"], "end": r["end_seconds"],
        "depth": r["depth"], "stance": r["stance"],
        "focus": bool(r["is_episode_focus"]), "heard_as": r["heard_as"],
        "summary": r["summary"], "key_points": json.loads(r["key_points"] or "[]"),
        "quote": r["notable_quote"],
    } for r in rows]
    return jsonify({
        "id": ep["id"], "date": ep["date"], "title": ep["title"],
        "duration": ep["duration_seconds"], "topics": topics,
    })


# ---------------------------------------------------------------------------
# API: live cover images (TMDB + Open Library), cached
# ---------------------------------------------------------------------------

@app.get("/api/image")
def api_image():
    rid = request.args.get("rid", type=int)
    row = db().execute(
        "SELECT external_id, type FROM entities WHERE rowid=?", [rid]).fetchone()
    if not row or not row["external_id"]:
        return jsonify({"url": None})
    ext = row["external_id"]
    if ext in _img_cache:
        return jsonify({"url": _img_cache[ext]})
    url = None
    try:
        if ext.startswith("tmdb:") and TMDB_KEY:
            _, kind, tid = ext.split(":")
            ep = {"movie": "movie", "tv": "tv", "person": "person"}[kind]
            data = _http.get(f"https://api.themoviedb.org/3/{ep}/{tid}",
                             params={"api_key": TMDB_KEY}, timeout=10).json()
            path = data.get("poster_path") or data.get("profile_path")
            url = f"{TMDB_IMG}{path}" if path else None
        elif ext.startswith("openlibrary:"):
            work = ext.split(":", 1)[1]
            data = _http.get(f"https://openlibrary.org{work}.json", timeout=10).json()
            covers = data.get("covers") or []
            if covers and covers[0] and covers[0] > 0:
                url = f"https://covers.openlibrary.org/b/id/{covers[0]}-M.jpg"
    except Exception:
        url = None
    _img_cache[ext] = url
    return jsonify({"url": url})


# ---------------------------------------------------------------------------
# Audio (Range-enabled via send_file conditional)
# ---------------------------------------------------------------------------

@app.get("/audio/<int:episode_id>")
def audio(episode_id):
    row = db().execute(
        "SELECT audio_path FROM episodes WHERE id=?", [episode_id]).fetchone()
    if not row or not Path(row["audio_path"]).exists():
        abort(404)
    return send_file(row["audio_path"], mimetype="audio/mpeg", conditional=True)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return send_file(ROOT / "web" / "index.html")


if __name__ == "__main__":
    if not DB_PATH.exists():
        raise SystemExit("bee.db not found — run build_db.py first.")
    print("BEE podcast DB — open http://127.0.0.1:5005")
    if not TMDB_KEY:
        print("(no TMDB_API_KEY: images disabled, search/browse still work)")
    app.run(host="127.0.0.1", port=5005, debug=False, threaded=True)
