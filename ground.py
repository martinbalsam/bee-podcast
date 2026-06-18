#!/usr/bin/env python3
"""
Stage 3: Ground extracted entities against authoritative databases.

Collects every unique (name, type) from the Stage 2 mention files and resolves
each to a stable ID:
  - films  -> TMDB /search/movie
  - people -> TMDB /search/person, falling back to Wikidata for literary
              figures (novelists, critics) that TMDB covers poorly

Variants collapse because they resolve to the same ID. Names that match nothing
are left unresolved (likely hallucinations or bad mishears) and reported.

Results are cached to grounding_cache.json so the run is resumable and we never
re-query the same name twice. Re-run anytime to pick up new mention files.

Env: TMDB_API_KEY (free v3 key from themoviedb.org -> Settings -> API).

Usage:
    python ground.py            # resolve all unresolved entities
    python ground.py --report   # just print a summary of the current cache
"""

import json
import os
import sys
import time
import unicodedata
from pathlib import Path

import requests
from rapidfuzz import fuzz

MENTIONS_DIR = Path(__file__).parent / "mentions"
CACHE_PATH = Path(__file__).parent / "grounding_cache.json"

TMDB_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE = "https://api.themoviedb.org/3"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "bee-podcast-db/1.0 (personal research project)"

# Fuzzy acceptance threshold (0-100). Below this, a candidate is rejected.
MATCH_THRESHOLD = 82

# Wikidata descriptions that indicate a relevant literary/critical person.
PERSON_KEYWORDS = (
    "writer", "author", "novelist", "critic", "journalist", "essayist",
    "poet", "playwright", "screenwriter", "director", "filmmaker",
    "actor", "actress", "producer", "musician", "screenwriter",
)

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# ---------------------------------------------------------------------------
# Normalization / matching
# ---------------------------------------------------------------------------

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower().strip()


def score(a: str, b: str) -> float:
    return fuzz.token_sort_ratio(normalize(a), normalize(b))


def title_score(query: str, candidate: str) -> float:
    """Match score for films/TV. For multi-word titles, also allow subset
    matching so a short title scores high against its subtitled full form
    ("Kill Bill" vs "Kill Bill: Vol. 1"). Single-word titles stay strict to
    avoid over-matching ("Heat" vs "Heat Wave")."""
    a, b = normalize(query), normalize(candidate)
    sc = fuzz.token_sort_ratio(a, b)
    if len(a.split()) >= 2:
        sc = max(sc, fuzz.token_set_ratio(a, b))
    return sc


# ---------------------------------------------------------------------------
# TMDB
# ---------------------------------------------------------------------------

def tmdb_get(path: str, params: dict) -> dict:
    params = {**params, "api_key": TMDB_KEY}
    for attempt in range(4):
        r = session.get(f"{TMDB_BASE}{path}", params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 2)))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def resolve_tmdb_film(name: str) -> dict | None:
    data = tmdb_get("/search/movie", {"query": name, "include_adult": "true"})
    best = None
    for res in data.get("results", []):  # already popularity-ranked
        sc = max(title_score(name, res["title"]),
                 title_score(name, res.get("original_title", "")))
        if sc >= MATCH_THRESHOLD and (best is None or sc > best["score"]):
            year = (res.get("release_date") or "")[:4]
            best = {
                "source": "tmdb", "id": f"tmdb:movie:{res['id']}",
                "canonical_name": res["title"], "year": year or None,
                "score": sc, "popularity": res.get("popularity", 0),
            }
        # Stop early once we have a strong hit among the most popular results.
        if best and best["score"] >= 95:
            break
    return best


def resolve_tmdb_tv(name: str) -> dict | None:
    data = tmdb_get("/search/tv", {"query": name})
    best = None
    for res in data.get("results", []):  # popularity-ranked
        sc = max(title_score(name, res.get("name", "")),
                 title_score(name, res.get("original_name", "")))
        if sc >= MATCH_THRESHOLD and (best is None or sc > best["score"]):
            year = (res.get("first_air_date") or "")[:4]
            best = {
                "source": "tmdb", "id": f"tmdb:tv:{res['id']}",
                "canonical_name": res["name"], "year": year or None,
                "score": sc, "popularity": res.get("popularity", 0),
            }
        if best and best["score"] >= 95:
            break
    return best


def resolve_openlibrary_book(name: str) -> dict | None:
    r = session.get("https://openlibrary.org/search.json",
                    params={"q": name, "limit": 5, "fields": "title,author_name,first_publish_year,key"},
                    timeout=20)
    r.raise_for_status()
    for res in r.json().get("docs", []):
        sc = score(name, res.get("title", ""))
        if sc >= MATCH_THRESHOLD:
            authors = res.get("author_name", [])[:2]
            return {
                "source": "openlibrary", "id": f"openlibrary:{res['key']}",
                "canonical_name": res["title"], "author": authors,
                "year": res.get("first_publish_year"), "score": sc,
            }
    return None


def resolve_tmdb_person(name: str) -> dict | None:
    data = tmdb_get("/search/person", {"query": name})
    for res in data.get("results", []):  # popularity-ranked
        sc = score(name, res["name"])
        if sc >= MATCH_THRESHOLD:
            known = [k.get("title") or k.get("name")
                     for k in res.get("known_for", [])][:3]
            return {
                "source": "tmdb", "id": f"tmdb:person:{res['id']}",
                "canonical_name": res["name"],
                "known_for_dept": res.get("known_for_department"),
                "known_for": [k for k in known if k],
                "score": sc, "popularity": res.get("popularity", 0),
            }
    return None


# ---------------------------------------------------------------------------
# Wikidata (fallback for people TMDB can't place)
# ---------------------------------------------------------------------------

def resolve_wikidata_person(name: str) -> dict | None:
    params = {
        "action": "wbsearchentities", "search": name, "language": "en",
        "format": "json", "type": "item", "limit": 7,
    }
    r = session.get(WIKIDATA_API, params=params, timeout=20)
    r.raise_for_status()
    for res in r.json().get("search", []):
        label = res.get("label", "")
        desc = (res.get("description") or "").lower()
        sc = score(name, label)
        if sc >= MATCH_THRESHOLD and any(k in desc for k in PERSON_KEYWORDS):
            return {
                "source": "wikidata", "id": f"wikidata:{res['id']}",
                "canonical_name": label, "description": res.get("description"),
                "score": sc,
            }
    return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def collect_entities() -> dict[str, str]:
    """Return {entity_name: entity_type} across all mention files."""
    entities = {}
    for f in sorted(MENTIONS_DIR.glob("*.json")):
        for d in json.loads(f.read_text())["discussions"]:
            entities.setdefault(d["entity_name"], d["entity_type"])
    return entities


def cache_key(name: str, etype: str) -> str:
    return f"{etype}::{name}"


def load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def resolve_one(name: str, etype: str) -> dict:
    try:
        if etype == "film":
            hit = resolve_tmdb_film(name)
        else:
            hit = resolve_tmdb_person(name) or resolve_wikidata_person(name)
    except requests.RequestException as e:
        return {"query": name, "entity_type": etype, "resolved": False,
                "error": str(e)}
    if hit:
        return {"query": name, "entity_type": etype, "resolved": True, **hit}
    return {"query": name, "entity_type": etype, "resolved": False}


def report(cache: dict) -> None:
    total = len(cache)
    resolved = [v for v in cache.values() if v.get("resolved")]
    by_source = {}
    for v in resolved:
        by_source[v.get("source")] = by_source.get(v.get("source"), 0) + 1
    print(f"\nGrounding cache: {len(resolved)}/{total} resolved")
    print(f"  by source: {by_source}")
    unresolved = [v["query"] for v in cache.values() if not v.get("resolved")]
    print(f"  unresolved ({len(unresolved)}) e.g.: {unresolved[:25]}")


def main():
    if "--report" in sys.argv:
        report(load_cache())
        return

    if not TMDB_KEY:
        print("ERROR: TMDB_API_KEY not set. Get a free key at "
              "themoviedb.org -> Settings -> API, then add it to ~/.zshrc.")
        sys.exit(1)

    entities = collect_entities()
    cache = load_cache()
    todo = [(n, t) for n, t in entities.items()
            if cache_key(n, t) not in cache]
    print(f"{len(entities)} unique entities; {len(cache)} cached; "
          f"{len(todo)} to resolve.")

    for i, (name, etype) in enumerate(todo, 1):
        rec = resolve_one(name, etype)
        cache[cache_key(name, etype)] = rec
        tag = (rec.get("source") or "—") if rec["resolved"] else "UNRESOLVED"
        print(f"[{i}/{len(todo)}] {etype:6} {name[:40]:40} -> {tag}")
        # Persist incrementally so an interruption never loses progress.
        if i % 25 == 0:
            CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
        time.sleep(0.05)  # gentle on the APIs

    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    report(cache)


if __name__ == "__main__":
    main()
