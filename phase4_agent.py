"""
phase4_agent.py
Interactive agent — describe any situation, get book-grounded advice.
Every Q&A is logged to DuckDB for review.

Usage:
    python phase4_agent.py
    python phase4_agent.py --db knowledge.duckdb --store ./vector_store
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import database as db
import chromadb
import anthropic
from chromadb.utils.embedding_functions import FastEmbedEmbeddingFunction

EMBED_MODEL  = "BAAI/bge-small-en-v1.5"
QUERY_MODEL  = "claude-sonnet-4-5-20250929"
N_RESULTS    = 10
TOP_CHAPTERS = 3

SYSTEM = (
    "You are an expert advisor who has deeply studied this book. "
    "Give SPECIFIC, ACTIONABLE advice — not vague platitudes. "
    "Show exact phrases, scripts, or step-by-step approaches the person can use right now. "
    "Reference concepts from the book by name. "
    "Ground every recommendation in the chapter content provided."
)


def load_components(db_path: str, store_path: str):
    print("🔧 Loading components...")
    embed_fn   = FastEmbedEmbeddingFunction(model_name=EMBED_MODEL)
    chroma     = chromadb.PersistentClient(path=store_path)
    collection = chroma.get_collection("book_knowledge", embedding_function=embed_fn)
    claude     = anthropic.Anthropic()
    print("✅ Ready\n")
    return embed_fn, collection, claude


def retrieve(query: str, collection, db_path: str) -> list[dict]:
    results = collection.query(
        query_texts=[query],
        n_results=N_RESULTS,
        include=["metadatas", "distances"],
    )
    scores: dict[int, float] = {}
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        ch_id = meta["chapter_id"]
        scores[ch_id] = scores.get(ch_id, 0) + (1 - dist)

    top_ids = sorted(scores, key=scores.get, reverse=True)[:TOP_CHAPTERS]
    return db.get_chapters_by_ids(db_path, top_ids)


def format_context(chapters: list[dict]) -> str:
    parts = []
    for ch in chapters:
        tactics  = "\n".join(f"  • {t}" for t in ch["tactics"])  or "  (none)"
        examples = "\n".join(f"  • {e}" for e in ch["examples"]) or "  (none)"
        quotes   = "\n".join(f'  "{q}"' for q in ch["quotes"])   or "  (none)"
        parts.append(
            f"## Chapter {ch['chapter_num']}: {ch['title']}\n"
            f"**Core Principle:** {ch['core_principle']}\n\n"
            f"**Tactics:**\n{tactics}\n\n"
            f"**Examples:**\n{examples}\n\n"
            f"**Quotes:**\n{quotes}"
        )
    return "\n\n---\n\n".join(parts)


def ask(situation: str, collection, claude, db_path: str) -> str:
    chapters = retrieve(situation, collection, db_path)
    titles   = [f"Ch {c['chapter_num']}: {c['title']}" for c in chapters]
    print(f"📚 {' | '.join(titles)}")

    response = claude.messages.create(
        model=QUERY_MODEL,
        max_tokens=1500,
        system=SYSTEM,
        messages=[{
            "role": "user",
            "content": (
                f"Relevant knowledge from the book:\n\n{format_context(chapters)}\n\n"
                f"---\n\nMy situation:\n{situation}\n\n"
                "Give me specific, practical advice based on these chapters."
            ),
        }],
    )

    answer = response.content[0].text
    db.log_query(db_path, situation, chapters, answer, QUERY_MODEL)
    return answer


def show_history(db_path: str, limit: int = 5):
    with db.open_session(db_path, readonly=True) as s:
        rows = s.execute(
            "SELECT queried_at, query_text, retrieved_chapter_titles FROM query_log ORDER BY queried_at DESC LIMIT ?",
            [limit]
        ).fetchall()
    if not rows:
        print("No queries logged yet.")
        return
    print(f"\nLast {limit} queries:")
    for ts, query, chapters in rows:
        print(f"  [{str(ts)[:16]}] {query[:70]}")
        print(f"    → {chapters}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",    default=db.STORE_FILE)
    parser.add_argument("--store", default="./vector_store")
    args = parser.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ Set ANTHROPIC_API_KEY in your environment.")
        return

    _, collection, claude = load_components(args.db, args.store)

    with db.open_session(args.db, readonly=True) as s:
        book = s.execute("SELECT title, author FROM books LIMIT 1").fetchone()
    if book:
        print(f"Loaded: {book[0]} by {book[1]}\n")

    print("=" * 60)
    print("📖  Describe any situation for grounded advice.")
    print("     Commands: 'history' · 'quit'")
    print("=" * 60 + "\n")

    while True:
        try:
            situation = input("Your situation: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not situation:
            continue
        if situation.lower() in ("quit", "exit", "q"):
            break
        if situation.lower() == "history":
            show_history(args.db)
            continue

        print()
        answer = ask(situation, collection, claude, args.db)
        print(f"\n💡 {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
