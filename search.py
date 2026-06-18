#!/usr/bin/env python3
"""
Stage 4 (CLI): Search the BEE podcast database.

  python search.py "Blair Witch"        # find an entity, show every discussion
  python search.py --person "De Palma"   # restrict to people
  python search.py --fts "found footage" # full-text over summaries/quotes
  python search.py --depth in_depth "Heat"

Each result shows episode + timestamp (jump-to-second) + depth/stance + summary.
"""

import argparse
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "bee.db"


def ts(seconds) -> str:
    if seconds is None:
        return "??:??"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def search_entity(con, term, etype=None, depth=None):
    q = """
    SELECT e.canonical_name, e.type, e.year, e.resolved,
           ep.title, ep.date, m.start_seconds, m.end_seconds,
           m.depth, m.stance, m.is_episode_focus, m.summary
    FROM mentions m
    JOIN entities e  ON e.id = m.entity_id
    JOIN episodes ep ON ep.id = m.episode_id
    WHERE (e.canonical_name LIKE ? OR e.variants LIKE ?)
    """
    args = [f"%{term}%", f"%{term}%"]
    if etype:
        q += " AND e.type = ?"
        args.append(etype)
    if depth:
        q += " AND m.depth = ?"
        args.append(depth)
    q += """ ORDER BY CASE m.depth WHEN 'in_depth' THEN 0 WHEN 'discussed'
             THEN 1 WHEN 'mentioned' THEN 2 ELSE 3 END, ep.date"""
    return con.execute(q, args).fetchall()


def search_fts(con, term):
    q = """
    SELECT e.canonical_name, e.type, e.year, e.resolved,
           ep.title, ep.date, m.start_seconds, m.end_seconds,
           m.depth, m.stance, m.is_episode_focus, m.summary
    FROM mentions_fts f
    JOIN mentions m  ON m.id = f.mention_id
    JOIN entities e  ON e.id = m.entity_id
    JOIN episodes ep ON ep.id = m.episode_id
    WHERE mentions_fts MATCH ?
    ORDER BY rank
    """
    return con.execute(q, [term]).fetchall()


def render(rows):
    if not rows:
        print("  (no results)")
        return
    for (name, etype, year, resolved, ep_title, date, start, end,
         depth, stance, focus, summary) in rows:
        yr = f" ({year})" if year else ""
        flag = "" if resolved else " [unresolved]"
        star = " ★focus" if focus else ""
        print(f"\n● {name}{yr} [{etype}]{flag} — {depth}/{stance}{star}")
        print(f"  {date}  {ep_title}")
        print(f"  ⏱  {ts(start)}–{ts(end)}")
        if summary:
            print(f"  {summary}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("term")
    ap.add_argument("--person", action="store_true")
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--fts", action="store_true")
    ap.add_argument("--depth", choices=["passing", "mentioned", "discussed", "in_depth"])
    args = ap.parse_args()

    con = sqlite3.connect(DB_PATH)
    if args.fts:
        rows = search_fts(con, args.term)
    else:
        etype = "person" if args.person else "film" if args.film else None
        rows = search_entity(con, args.term, etype, args.depth)
    print(f"Results for {args.term!r}: {len(rows)} discussion(s)")
    render(rows)
    con.close()


if __name__ == "__main__":
    main()
