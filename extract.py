#!/usr/bin/env python3
"""
Stage 2: LLM correction + depth extraction (Anthropic API).

For each transcript JSON, sends the WHOLE episode (no chunking) to Claude and
gets back structured "discussions": every film/person discussed, with a time
SPAN, a depth label, BEE's stance, and a summary. Corrects mangled proper
nouns along the way.

Writes one JSON per episode to mentions/. Skips episodes already done (resume).

Usage:
    python extract.py            # all episodes
    python extract.py "Coyote"   # only episodes whose filename contains "Coyote"
"""

import json
import sys
from pathlib import Path

import anthropic

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRANSCRIPT_DIR = Path(__file__).parent / "transcripts"
OUTPUT_DIR = Path(__file__).parent / "mentions"
MODEL = "claude-sonnet-4-6"
MAX_OUTPUT_TOKENS = 32000

# Anthropic pricing (USD per million tokens) for cost reporting only.
PRICE_IN = 3.00
PRICE_OUT = 15.00

SYSTEM_PROMPT = """You are a film and literary historian with deep knowledge of \
cinema, directors, actors, screenwriters, critics, and novelists. You are \
analyzing transcripts of the Bret Easton Ellis (BEE) Podcast, where BEE and his \
guests discuss film, culture, and literature in depth.

The transcript was produced by speech-to-text and WILL contain misheard proper \
nouns. Your job has two parts:

1. CORRECT mangled film titles and people's names using your knowledge. For \
example "Daniel Merrick" -> "Daniel Myrick", "Heather Donohoe" -> "Heather \
Donahue". Only correct to real, verifiable films/people. If you genuinely \
cannot identify what was meant, omit it rather than guess.

2. EXTRACT every distinct film and notable person discussed, as time-anchored \
DISCUSSIONS. The transcript has [mm:ss] timestamp markers before each line. \
Group a continuous conversation about one entity into a SINGLE discussion \
spanning from where it starts to where it ends. The same film discussed again \
later in the episode is a SEPARATE discussion.

Depth guidance:
- "passing": named once in a list or aside, no elaboration.
- "mentioned": a sentence or two, minor detail or opinion.
- "discussed": a real back-and-forth, several exchanges, clear opinions.
- "in_depth": an extended segment (often many minutes) with analysis, history, \
anecdotes, or critique. The episode's main subjects are usually in_depth.

Be thorough — capture passing mentions too, not just the big topics. Report \
BEE's stance specifically (not the guest's) when it is discernible."""

DISCUSSION_TOOL = {
    "name": "record_discussions",
    "description": "Record every film and notable person discussed in this episode, as time-anchored discussions.",
    "input_schema": {
        "type": "object",
        "properties": {
            "discussions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "entity_name": {
                            "type": "string",
                            "description": "Corrected canonical name of the film or person.",
                        },
                        "entity_type": {
                            "type": "string",
                            "enum": ["film", "person"],
                        },
                        "person_role": {
                            "type": "string",
                            "enum": ["director", "actor", "writer", "critic", "musician", "other"],
                            "description": "Only for entity_type=person.",
                        },
                        "heard_as": {
                            "type": "string",
                            "description": "What the transcript wrote, IF it was misheard and you corrected it. Omit if already correct.",
                        },
                        "start_time": {
                            "type": "string",
                            "description": "Start of the discussion as mm:ss, matching a transcript marker.",
                        },
                        "end_time": {
                            "type": "string",
                            "description": "End of the discussion as mm:ss.",
                        },
                        "depth": {
                            "type": "string",
                            "enum": ["passing", "mentioned", "discussed", "in_depth"],
                        },
                        "is_episode_focus": {
                            "type": "boolean",
                            "description": "True if a large part of the episode is about this entity.",
                        },
                        "stance": {
                            "type": "string",
                            "enum": ["positive", "negative", "mixed", "neutral", "unclear"],
                            "description": "BEE's stance specifically.",
                        },
                        "summary": {
                            "type": "string",
                            "description": "1-2 sentences on what was actually said. For 'passing' depth this can be brief or omitted.",
                        },
                        "key_points": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Specific claims/facts/opinions stated. Mainly for discussed/in_depth.",
                        },
                        "notable_quote": {
                            "type": "string",
                            "description": "A memorable verbatim line from the discussion, if any.",
                        },
                    },
                    "required": ["entity_name", "entity_type", "start_time", "end_time", "depth", "stance"],
                },
            }
        },
        "required": ["discussions"],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def build_transcript_view(transcript: dict) -> str:
    """Render segments as '[mm:ss] text' lines — readable, lightly anchored."""
    lines = []
    for seg in transcript["segments"]:
        text = seg["text"].strip()
        if text:
            lines.append(f"[{fmt_ts(seg['start'])}] {text}")
    return "\n".join(lines)


def extract_episode(client: anthropic.Anthropic, transcript_path: Path, output_path: Path) -> None:
    transcript = json.loads(transcript_path.read_text())
    ep = transcript["episode"]
    view = build_transcript_view(transcript)

    print(f"  Episode: {ep['title']}")
    print(f"  Sending {len(view.split()):,} words to {MODEL}...")

    user_msg = (
        f"Episode: {ep['title']} (aired {ep['date']})\n\n"
        f"Below is the full transcript with [mm:ss] markers. Analyze the entire "
        f"episode and record every film and notable person discussed.\n\n"
        f"--- TRANSCRIPT ---\n{view}"
    )

    # Stream to avoid the SDK's long-request timeout on large max_tokens.
    with client.messages.stream(
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=SYSTEM_PROMPT,
        tools=[DISCUSSION_TOOL],
        tool_choice={"type": "tool", "name": "record_discussions"},
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        response = stream.get_final_message()

    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            f"Output hit max_tokens ({MAX_OUTPUT_TOKENS}); tool JSON truncated. "
            f"Raise MAX_OUTPUT_TOKENS and retry."
        )

    discussions = []
    for block in response.content:
        if block.type == "tool_use" and block.name == "record_discussions":
            discussions = block.input.get("discussions", [])

    # Attach start/end in seconds for downstream use (jump-to-timestamp).
    for d in discussions:
        d["start_seconds"] = _parse_ts(d.get("start_time"))
        d["end_seconds"] = _parse_ts(d.get("end_time"))

    out = {
        "episode": ep,
        "model": MODEL,
        "discussions": discussions,
    }
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    u = response.usage
    cost = u.input_tokens / 1e6 * PRICE_IN + u.output_tokens / 1e6 * PRICE_OUT
    n_films = sum(1 for d in discussions if d["entity_type"] == "film")
    n_people = sum(1 for d in discussions if d["entity_type"] == "person")
    n_deep = sum(1 for d in discussions if d["depth"] == "in_depth")
    print(f"  -> {len(discussions)} discussions ({n_films} films, {n_people} people, {n_deep} in-depth)")
    print(f"     tokens in/out: {u.input_tokens:,}/{u.output_tokens:,}  ~${cost:.3f}")


def _parse_ts(ts) -> int | None:
    if not ts or ":" not in str(ts):
        return None
    try:
        parts = [int(x) for x in str(ts).split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
    except ValueError:
        return None
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    client = anthropic.Anthropic()

    transcripts = sorted(TRANSCRIPT_DIR.glob("*.json"))
    if not transcripts:
        print(f"No transcripts found in {TRANSCRIPT_DIR}")
        sys.exit(1)

    filter_name = sys.argv[1] if len(sys.argv) > 1 else None
    total = len(transcripts)
    processed = skipped = 0
    failed = []

    for i, tpath in enumerate(transcripts, 1):
        if filter_name and filter_name not in tpath.name:
            continue
        opath = OUTPUT_DIR / tpath.name
        if opath.exists():
            print(f"[{i}/{total}] SKIP (exists): {tpath.stem}")
            skipped += 1
            continue
        print(f"[{i}/{total}] {tpath.stem}")
        try:
            extract_episode(client, tpath, opath)
            processed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append((tpath.name, str(e)))

    print(f"\nDone. Processed: {processed}, Skipped: {skipped}, Failed: {len(failed)}")
    for name, err in failed:
        print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
