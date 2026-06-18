#!/usr/bin/env python3
"""
Stage 1: Transcribe BEE podcast episodes with mlx-whisper (Apple Silicon).
Outputs one JSON per episode with full segments and word-level timestamps.
Skips episodes that already have a JSON output file.
"""

import json
import os
import sys
from pathlib import Path

import mlx_whisper

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AUDIO_DIR = Path(__file__).parent / "episodes_audio_files"
OUTPUT_DIR = Path(__file__).parent / "transcripts"
MODEL = "mlx-community/whisper-large-v3-turbo"

# Seed prompt: biases Whisper toward correct proper nouns.
# Keep under ~224 tokens (Whisper's context limit for this field).
INITIAL_PROMPT = (
    "Quentin Tarantino, Paul Schrader, Brian De Palma, Stanley Kubrick, "
    "Martin Scorsese, Alfred Hitchcock, William Friedkin, Michael Mann, "
    "Walter Hill, David Lynch, Richard Linklater, James Gray, Alex Ross Perry, "
    "Todd Field, Sean Baker, Nicolas Winding Refn, Eli Roth, Brandon Cronenberg, "
    "David Cronenberg, John Carpenter, John Waters, Christopher Nolan, "
    "Steven Soderbergh, Larry Clark, Greg Araki, Kevin Smith, Matthew Weiner, "
    "Joan Didion, John Updike, Philip Roth, Don DeLillo, Thomas Pynchon, "
    "Norman Mailer, Truman Capote, Chuck Klosterman, Bruce Wagner, Diablo Cody, "
    "Gore Vidal, Tom Cruise, Leonardo DiCaprio, Brad Pitt, Al Pacino, "
    "Robert De Niro, Warren Beatty, Jack Nicholson, James Franco, Craig Bierko, "
    "Richard Burton, Elizabeth Taylor, Marlon Brando, Pauline Kael, Andrew Sarris, "
    "Renata Adler, Manny Farber, David Thomson, Roger Ebert, "
    "Karyn Kusama, Duncan Jones, Mick Garris, Joe Swanberg, Ti West, "
    "Larry Fessenden, Whit Stillman, "
    "Cruising, Sorcerer, Taxi Driver, Vertigo, Manhunter, The Shining, "
    "Barry Lyndon, Eyes Wide Shut, The Godfather, Apocalypse Now, Chinatown, "
    "Rosemary's Baby, American Gigolo, Blow Out, Dressed to Kill, Body Double, "
    "Scarface, Blue Velvet, Mulholland Drive, Thief, Heat, "
    "To Live and Die in L.A., The French Connection, The Exorcist, "
    "The Night of the Hunter, Psycho, Rear Window, Pulp Fiction, "
    "Reservoir Dogs, Jackie Brown, Once Upon a Time in Hollywood, "
    "The Canyons, American Psycho, Less Than Zero, The Rules of Attraction, "
    "The Informers, The Shards. "
    "Bret Easton Ellis discusses film, culture, and literature."
)

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".mp4", ".wav", ".flac", ".ogg"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_episode_meta(filename: str) -> dict:
    """Extract date and title from filename like '20250617 - S9E24： Title.mp3'"""
    stem = Path(filename).stem
    parts = stem.split(" - ", 1)
    date_str = parts[0].strip() if parts else ""
    title = parts[1].strip() if len(parts) > 1 else stem
    # Normalize the fullwidth colon (：) that appears in episode filenames
    title = title.replace("：", ":")
    return {"date": date_str, "title": title}


def transcribe_episode(audio_path: Path, output_path: Path) -> None:
    meta = parse_episode_meta(audio_path.name)
    print(f"\n{'='*60}")
    print(f"Transcribing: {audio_path.name}")
    print(f"  Date : {meta['date']}")
    print(f"  Title: {meta['title']}")
    print(f"  -> {output_path}")

    print("  Transcribing... (this takes 5–10 min per episode, no progress bar)")
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=MODEL,
        word_timestamps=True,
        initial_prompt=INITIAL_PROMPT,
        language="en",
        verbose=False,
    )

    # Build a lean output: keep segments with word-level timing; drop raw audio arrays.
    segments = []
    for seg in result.get("segments", []):
        words = [
            {
                "word": w.get("word", "").strip(),
                "start": round(w.get("start", 0), 3),
                "end": round(w.get("end", 0), 3),
            }
            for w in seg.get("words", [])
        ]
        segments.append(
            {
                "id": seg.get("id"),
                "start": round(seg.get("start", 0), 3),
                "end": round(seg.get("end", 0), 3),
                "text": seg.get("text", "").strip(),
                "words": words,
            }
        )

    output = {
        "episode": {
            "filename": audio_path.name,
            "date": meta["date"],
            "title": meta["title"],
        },
        "language": result.get("language", "en"),
        "segments": segments,
    }

    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    duration = segments[-1]["end"] if segments else 0
    print(f"  Done. {len(segments)} segments, ~{duration/60:.1f} min of audio.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    audio_files = sorted(
        f for f in AUDIO_DIR.iterdir()
        if f.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not audio_files:
        print(f"No audio files found in {AUDIO_DIR}")
        sys.exit(1)

    total = len(audio_files)
    skipped = 0
    processed = 0
    failed = []

    # Allow filtering to a single file for testing: python transcribe.py <filename>
    filter_name = sys.argv[1] if len(sys.argv) > 1 else None

    for i, audio_path in enumerate(audio_files, 1):
        if filter_name and filter_name not in audio_path.name:
            continue

        output_path = OUTPUT_DIR / (audio_path.stem + ".json")

        if output_path.exists():
            print(f"[{i}/{total}] SKIP (exists): {audio_path.name}")
            skipped += 1
            continue

        print(f"[{i}/{total}]", end=" ")
        try:
            transcribe_episode(audio_path, output_path)
            processed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append((audio_path.name, str(e)))

    print(f"\n{'='*60}")
    print(f"Done. Processed: {processed}, Skipped: {skipped}, Failed: {len(failed)}")
    if failed:
        print("Failed episodes:")
        for name, err in failed:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
