#!/usr/bin/env python3
"""
Stage 4: Build the searchable SQLite database.

Joins mentions/ (span-level discussions: timestamps, depth, stance, summaries)
with grounding_cache.json (canonical IDs + resolved_type) into a clean schema:

  episodes(id, filename, audio_path, date, title, duration_seconds)
  entities(id, type, canonical_name, external_id, year, source, resolved,
           variants, mention_count)
  mentions(id, episode_id, entity_id, heard_as, start_seconds, end_seconds,
           depth, stance, is_episode_focus, summary, key_points, notable_quote)
  mentions_fts  -- FTS5 over entity name + summary + key_points + quote

Entities dedupe by their resolved ID, so "PT Anderson" and "Paul Thomas
Anderson" collapse to one row. Unresolved entities (likely hallucinations /
mishears) are kept but flagged resolved=0 so the UI can hide them by default.

Idempotent: rebuilds from scratch each run. Re-run after re-extraction or after
filling the missing episodes.

Usage: python build_db.py
"""

import json
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent
MENTIONS_DIR = ROOT / "mentions"
TRANSCRIPT_DIR = ROOT / "transcripts"
AUDIO_DIR = ROOT / "episodes_audio_files"
CACHE_PATH = ROOT / "grounding_cache.json"
DB_PATH = ROOT / "bee.db"


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower().strip()


def load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def cache_lookup(cache: dict, name: str, etype: str) -> dict | None:
    return cache.get(f"{etype}::{name}")


def entity_identity(rec: dict | None, name: str, etype: str) -> tuple[str, dict]:
    """Return (entity_id, fields) for a discussion's entity.

    Resolved entities key by their external ID so variants collapse. Unresolved
    ones key by (type, normalized name) so they still dedupe within themselves.
    """
    if rec and rec.get("resolved") and rec.get("id"):
        rtype = rec.get("resolved_type", etype)
        return rec["id"], {
            "type": rtype,
            "canonical_name": rec.get("canonical_name", name),
            "external_id": rec["id"],
            "year": rec.get("year"),
            "source": rec.get("source"),
            "resolved": 1,
        }
    rtype = (rec or {}).get("resolved_type", etype)
    return f"unresolved:{rtype}:{normalize(name)}", {
        "type": rtype,
        "canonical_name": name,
        "external_id": None,
        "year": None,
        "source": None,
        "resolved": 0,
    }


def episode_duration(stem: str) -> float | None:
    tpath = TRANSCRIPT_DIR / f"{stem}.json"
    if not tpath.exists():
        return None
    segs = json.loads(tpath.read_text()).get("segments", [])
    return segs[-1]["end"] if segs else None


SCHEMA = """
DROP TABLE IF EXISTS mentions;
DROP TABLE IF EXISTS entities;
DROP TABLE IF EXISTS episodes;
DROP TABLE IF EXISTS mentions_fts;

CREATE TABLE episodes (
    id               INTEGER PRIMARY KEY,
    filename         TEXT UNIQUE,
    audio_path       TEXT,
    date             TEXT,
    title            TEXT,
    duration_seconds REAL
);

CREATE TABLE entities (
    id            TEXT PRIMARY KEY,   -- external id, or unresolved:type:name
    type          TEXT,               -- film | tv | book | person
    canonical_name TEXT,
    external_id   TEXT,
    year          TEXT,
    source        TEXT,               -- tmdb | wikidata | openlibrary
    resolved      INTEGER,
    variants      TEXT,               -- json list of raw names seen
    mention_count INTEGER DEFAULT 0
);

CREATE TABLE mentions (
    id               INTEGER PRIMARY KEY,
    episode_id       INTEGER REFERENCES episodes(id),
    entity_id        TEXT REFERENCES entities(id),
    heard_as         TEXT,
    start_seconds    INTEGER,
    end_seconds      INTEGER,
    depth            TEXT,            -- passing | mentioned | discussed | in_depth
    stance           TEXT,
    is_episode_focus INTEGER,
    summary          TEXT,
    key_points       TEXT,           -- json list
    notable_quote    TEXT
);

CREATE INDEX idx_mentions_entity  ON mentions(entity_id);
CREATE INDEX idx_mentions_episode ON mentions(episode_id);
CREATE INDEX idx_mentions_depth   ON mentions(depth);
CREATE INDEX idx_entities_type    ON entities(type);
CREATE INDEX idx_entities_name    ON entities(canonical_name);

CREATE VIRTUAL TABLE mentions_fts USING fts5(
    canonical_name, summary, key_points, notable_quote,
    mention_id UNINDEXED,
    tokenize = 'unicode61'
);
"""

DEPTH_ORDER = {"passing": 0, "mentioned": 1, "discussed": 2, "in_depth": 3}


def main():
    cache = load_cache()
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    cur = con.cursor()

    entities: dict[str, dict] = {}   # entity_id -> fields (+ variants set)
    ep_rows = []
    mention_rows = []
    fts_rows = []
    mention_id = 0

    for ep_id, mpath in enumerate(sorted(MENTIONS_DIR.glob("*.json")), 1):
        data = json.loads(mpath.read_text())
        ep = data["episode"]
        stem = mpath.stem
        audio = AUDIO_DIR / f"{stem}.mp3"
        ep_rows.append((ep_id, ep["filename"], str(audio), ep.get("date"),
                        ep.get("title"), episode_duration(stem)))

        for d in data["discussions"]:
            name = d["entity_name"]
            etype = d["entity_type"]
            rec = cache_lookup(cache, name, etype)
            eid, fields = entity_identity(rec, name, etype)

            ent = entities.setdefault(eid, {**fields, "variants": set(), "count": 0})
            ent["variants"].add(name)
            ent["count"] += 1
            # Prefer a resolved record's canonical fields if any variant resolved.
            if fields["resolved"] and not ent.get("resolved"):
                ent.update({k: fields[k] for k in
                            ("type", "canonical_name", "external_id", "year",
                             "source", "resolved")})

            mention_id += 1
            kp = json.dumps(d.get("key_points", []), ensure_ascii=False)
            mention_rows.append((
                mention_id, ep_id, eid, d.get("heard_as"),
                d.get("start_seconds"), d.get("end_seconds"),
                d.get("depth"), d.get("stance"),
                1 if d.get("is_episode_focus") else 0,
                d.get("summary"), kp, d.get("notable_quote"),
            ))
            fts_rows.append((
                ent["canonical_name"], d.get("summary") or "",
                " ".join(d.get("key_points", [])), d.get("notable_quote") or "",
                mention_id,
            ))

    cur.executemany(
        "INSERT INTO episodes VALUES (?,?,?,?,?,?)", ep_rows)
    cur.executemany(
        "INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?)",
        [(eid, e["type"], e["canonical_name"], e["external_id"], e["year"],
          e["source"], e["resolved"], json.dumps(sorted(e["variants"]),
          ensure_ascii=False), e["count"])
         for eid, e in entities.items()])
    cur.executemany(
        "INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", mention_rows)
    cur.executemany(
        "INSERT INTO mentions_fts VALUES (?,?,?,?,?)", fts_rows)

    con.commit()

    # Report
    n_ep = len(ep_rows)
    n_ent = len(entities)
    n_men = len(mention_rows)
    by_type = cur.execute(
        "SELECT type, COUNT(*) FROM entities GROUP BY type ORDER BY 2 DESC"
    ).fetchall()
    n_resolved = cur.execute(
        "SELECT COUNT(*) FROM entities WHERE resolved=1").fetchone()[0]
    print(f"Built {DB_PATH.name}: {n_ep} episodes, {n_ent} entities "
          f"({n_resolved} resolved), {n_men} mentions.")
    print("Entities by type:", dict(by_type))
    con.close()


if __name__ == "__main__":
    main()
