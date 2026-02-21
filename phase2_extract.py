"""
phase2_extract.py
Claude reads each chapter and writes structured knowledge to DuckDB.

Usage:
    python phase2_extract.py --title "Never Split the Difference" --author "Chris Voss"
    python phase2_extract.py --title "..." --author "..." --chapters chapters_raw.json
"""
import json
import time
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import database as db
import anthropic

client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env

EXTRACTION_PROMPT = """Read this book chapter carefully and extract structured knowledge.
Return ONLY valid JSON — no explanation, no markdown fences.

{
  "core_principle": "The single most important idea (1-2 sentences)",
  "key_tactics": ["tactic 1", "tactic 2"],
  "important_concepts": [{"term": "...", "definition": "..."}],
  "when_to_apply": ["situation or context where this chapter applies"],
  "practical_examples": ["concrete real-world example"],
  "key_quotes": ["memorable quote from the chapter"],
  "tags": ["keyword1", "keyword2"]
}"""

MODEL     = "claude-opus-4-5-20251101"
MAX_WORDS = 8000


def extract_chapter(chapter: dict) -> dict:
    text = chapter["text"]
    if chapter["word_count"] > MAX_WORDS:
        text = " ".join(text.split()[:MAX_WORDS]) + "\n\n[truncated]"

    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{
            "role": "user",
            "content": f"{EXTRACTION_PROMPT}\n\nCHAPTER {chapter['chapter_num']}: {chapter['title']}\n\n{text}"
        }]
    )

    raw = response.content[0].text.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.split("```")[0].strip()

    return json.loads(raw)


def run(title: str, author: str, chapters_path: str, db_path: str):
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ ANTHROPIC_API_KEY not set.")
        return

    # Ensure schema exists
    db.create_schema(db_path)

    with open(chapters_path, encoding="utf-8") as f:
        chapters = json.load(f)

    with db.open_session(db_path) as session:
        book_id = db.insert_book(session, title, author, chapters_path, len(chapters))
        print(f"📚 Book: '{title}' by {author} (id={book_id})")

        for i, chapter in enumerate(chapters):
            print(f"\n[{i+1}/{len(chapters)}] Ch {chapter['chapter_num']}: {chapter['title'][:55]}...")

            chapter_id = db.insert_chapter(
                session,
                book_id,
                chapter["chapter_num"],
                chapter["title"],
                chapter["text"],
                chapter["word_count"],
            )

            try:
                knowledge = extract_chapter(chapter)
                db.insert_knowledge(session, chapter_id, knowledge)
                print(f"     ✅  {len(knowledge.get('key_tactics', []))} tactics · "
                      f"{len(knowledge.get('tags', []))} tags")
                session.save()   # save after each chapter so progress isn't lost
            except json.JSONDecodeError as e:
                print(f"     ⚠️  JSON parse failed: {e}")
            except Exception as e:
                print(f"     ❌  Error: {e}")

            if i < len(chapters) - 1:
                time.sleep(2)

    print(f"\n✅  All knowledge stored → {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--title",    required=True)
    parser.add_argument("--author",   default="Unknown")
    parser.add_argument("--chapters", default="chapters_raw.json")
    parser.add_argument("--db",       default=db.STORE_FILE)
    args = parser.parse_args()
    run(args.title, args.author, args.chapters, args.db)
