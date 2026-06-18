#!/usr/bin/env python3
"""
Stage 3b: Recover TV shows and books that Stage 2 captured under the "film"
label (the original schema only had film|person).

For every entity currently typed "film" in grounding_cache.json:
  1. Compare its movie match against a TMDB /search/tv match. If TV wins
     (better score, or similar score + higher popularity), relabel -> "tv".
  2. If it resolves to neither movie nor TV, try Open Library -> relabel "book".

Writes the corrected type/id back into grounding_cache.json under new fields:
  resolved_type: film | tv | book | person
  (the original record is preserved; id/canonical_name updated on a flip)

Free, no LLM, resumable. Books that were never extracted at all are NOT
recoverable here — that needs a re-extraction with an expanded schema.

Usage:
    python reclassify.py
    python reclassify.py --report
"""

import json
import sys
import time

from ground import (CACHE_PATH, load_cache, resolve_tmdb_film, resolve_tmdb_tv,
                    resolve_openlibrary_book, MATCH_THRESHOLD)


BOOK_MIN_SCORE = 92  # books need a near-exact title (title-only is unreliable)


def decide(rec: dict) -> tuple[str, dict]:
    """Return (resolved_type, updated_record) for a film-typed entity.

    High-precision rule: a title that matches a real MOVIE stays a film
    (context is needed to override that, which we don't have here). We only
    recover TV/book for titles that match NO movie — that's where the genuine
    TV shows and books live, and it avoids flipping famous films that merely
    have a same-name remake. The movie is re-resolved fresh so the decision is
    correct even if an earlier run clobbered the record.
    """
    movie = resolve_tmdb_film(rec["query"])
    if movie:
        # Restore/keep the movie record (repairs prior bad flips).
        return "film", {**rec, **movie, "resolved": True}

    tv = resolve_tmdb_tv(rec["query"])
    if tv:
        return "tv", {**rec, **tv, "resolved": True}

    book = resolve_openlibrary_book(rec["query"])
    if book and book["score"] >= BOOK_MIN_SCORE:
        # Flag low-confidence so a later context-aware pass can review.
        return "book", {**rec, **book, "resolved": True, "low_confidence": True}
    return "film", {**rec, "resolved": False}  # genuinely unresolved


def report(cache: dict) -> None:
    from collections import Counter
    by_type = Counter(v.get("resolved_type", v["entity_type"]) for v in cache.values())
    flips = [(v["query"], v["resolved_type"]) for v in cache.values()
             if v.get("resolved_type") and v.get("resolved_type") != v["entity_type"]]
    print(f"\nTypes after reclassification: {dict(by_type)}")
    print(f"Relabeled away from 'film': {len(flips)}")
    for q, t in sorted(flips, key=lambda x: x[1]):
        print(f"  {t:5}  {q}")


def main():
    cache = load_cache()
    if "--report" in sys.argv:
        report(cache)
        return

    if "--reset" in sys.argv:
        # Clear prior reclassification so films are re-evaluated from scratch
        # (decide() re-resolves the movie, repairing any earlier bad flip).
        for v in cache.values():
            if v["entity_type"] == "film":
                v.pop("resolved_type", None)

    films = [(k, v) for k, v in cache.items()
             if v["entity_type"] == "film" and "resolved_type" not in v]
    print(f"Reclassifying {len(films)} film-typed entities (TV + book recovery)...")

    flips = 0
    for i, (key, rec) in enumerate(films, 1):
        try:
            rtype, updated = decide(rec)
        except Exception as e:
            print(f"  ERROR on {rec['query']}: {e}")
            rtype, updated = "film", rec
        updated["resolved_type"] = rtype
        cache[key] = updated
        if rtype != "film":
            flips += 1
            print(f"[{i}/{len(films)}] {rec['query'][:40]:40} film -> {rtype}")
        if i % 25 == 0:
            CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
        time.sleep(0.05)

    # Mark non-film entities with their resolved_type for a uniform schema.
    for v in cache.values():
        v.setdefault("resolved_type", v["entity_type"])

    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    print(f"\nDone. {flips} entities relabeled away from 'film'.")
    report(cache)


if __name__ == "__main__":
    main()
