"""
db_explorer.py  —  Query your knowledge base directly. No agent needed.

Usage:
    python db_explorer.py stats
    python db_explorer.py tactics
    python db_explorer.py concepts
    python db_explorer.py situations
    python db_explorer.py tag <word>
    python db_explorer.py chapter <num>
    python db_explorer.py history [limit]
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import database as db


def stats():
    with db.open_session(readonly=True) as s:
        books    = s.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        chapters = s.execute("SELECT COUNT(*) FROM chapters").fetchone()[0]
        tactics  = s.execute("SELECT COUNT(*) FROM tactics").fetchone()[0]
        concepts = s.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        tags     = s.execute("SELECT COUNT(DISTINCT tag) FROM tags").fetchone()[0]
        queries  = s.execute("SELECT COUNT(*) FROM query_log").fetchone()[0]
    print(f"""
📊 Knowledge Base Stats
─────────────────────────
  Books          {books}
  Chapters       {chapters}
  Tactics        {tactics}
  Concepts       {concepts}
  Unique tags    {tags}
  Queries logged {queries}
""")


def all_tactics():
    with db.open_session(readonly=True) as s:
        rows = s.execute("""
            SELECT c.chapter_num, c.title, t.tactic_text
            FROM tactics t JOIN chapters c ON c.id = t.chapter_id
            ORDER BY c.chapter_num, t.order_num
        """).fetchall()
    cur = None
    for ch_num, title, tactic in rows:
        if ch_num != cur:
            print(f"\nCh {ch_num}: {title}")
            cur = ch_num
        print(f"  • {tactic}")


def all_concepts():
    with db.open_session(readonly=True) as s:
        rows = s.execute("""
            SELECT c.chapter_num, c.title, con.term, con.definition
            FROM concepts con JOIN chapters c ON c.id = con.chapter_id
            ORDER BY c.chapter_num
        """).fetchall()
    cur = None
    for ch_num, title, term, defn in rows:
        if ch_num != cur:
            print(f"\nCh {ch_num}: {title}")
            cur = ch_num
        print(f"  [{term}]  {defn}")


def all_situations():
    with db.open_session(readonly=True) as s:
        rows = s.execute("""
            SELECT c.chapter_num, c.title, w.situation_text
            FROM when_to_apply w JOIN chapters c ON c.id = w.chapter_id
            ORDER BY c.chapter_num
        """).fetchall()
    cur = None
    for ch_num, title, sit in rows:
        if ch_num != cur:
            print(f"\nCh {ch_num}: {title}")
            cur = ch_num
        print(f"  → {sit}")


def search_tag(tag: str):
    with db.open_session(readonly=True) as s:
        rows = s.execute("""
            SELECT DISTINCT c.chapter_num, c.title, ck.core_principle
            FROM tags t
            JOIN chapters c ON c.id = t.chapter_id
            LEFT JOIN chapter_knowledge ck ON ck.chapter_id = c.id
            WHERE t.tag LIKE ?
            ORDER BY c.chapter_num
        """, [f"%{tag}%"]).fetchall()
    if not rows:
        print(f"No chapters tagged '{tag}'")
        return
    print(f"\nChapters tagged '{tag}':")
    for ch_num, title, principle in rows:
        print(f"\n  Ch {ch_num}: {title}")
        print(f"  → {principle}")


def show_chapter(num: int):
    with db.open_session(readonly=True) as s:
        row = s.execute("""
            SELECT c.id, c.chapter_num, c.title, ck.core_principle
            FROM chapters c
            LEFT JOIN chapter_knowledge ck ON ck.chapter_id = c.id
            WHERE c.chapter_num = ?
        """, [num]).fetchone()

        if not row:
            print(f"Chapter {num} not found.")
            return

        ch_id, ch_num, title, principle = row
        tactics  = s.execute("SELECT tactic_text FROM tactics  WHERE chapter_id=? ORDER BY order_num", [ch_id]).fetchall()
        concepts = s.execute("SELECT term, definition FROM concepts WHERE chapter_id=?", [ch_id]).fetchall()
        examples = s.execute("SELECT example_text FROM examples WHERE chapter_id=?", [ch_id]).fetchall()
        quotes   = s.execute("SELECT quote_text FROM quotes WHERE chapter_id=?", [ch_id]).fetchall()
        tags     = s.execute("SELECT tag FROM tags WHERE chapter_id=?", [ch_id]).fetchall()

    print(f"\n{'='*60}")
    print(f"Chapter {ch_num}: {title}")
    print(f"{'='*60}")
    print(f"\nCore Principle:\n  {principle}\n")
    print("Tactics:")
    for (t,) in tactics: print(f"  • {t}")
    print("\nConcepts:")
    for (term, defn) in concepts: print(f"  [{term}] {defn}")
    print("\nExamples:")
    for (e,) in examples: print(f"  • {e}")
    print("\nQuotes:")
    for (q,) in quotes: print(f'  "{q}"')
    print(f"\nTags: {', '.join(t[0] for t in tags)}")


def query_history(limit: int = 10):
    with db.open_session(readonly=True) as s:
        rows = s.execute(
            "SELECT queried_at, query_text, retrieved_chapter_titles FROM query_log ORDER BY queried_at DESC LIMIT ?",
            [limit]
        ).fetchall()
    if not rows:
        print("No queries logged yet.")
        return
    print(f"\nLast {limit} queries:")
    for ts, query, chapters in rows:
        print(f"\n  [{str(ts)[:16]}] {query[:80]}")
        print(f"  Chapters used: {chapters}")


HELP = """
Commands:
  stats              Database summary
  tactics            All tactics from all chapters
  concepts           All named terms and definitions
  situations         When to apply each chapter
  tag <word>         Chapters matching a tag
  chapter <num>      Full knowledge for one chapter
  history [limit]    Recent agent queries
"""

if __name__ == "__main__":
    cmd  = sys.argv[1] if len(sys.argv) > 1 else "stats"
    arg2 = sys.argv[2] if len(sys.argv) > 2 else None

    if   cmd == "stats":       stats()
    elif cmd == "tactics":     all_tactics()
    elif cmd == "concepts":    all_concepts()
    elif cmd == "situations":  all_situations()
    elif cmd == "tag":         search_tag(arg2 or "negotiation")
    elif cmd == "chapter":     show_chapter(int(arg2 or 1))
    elif cmd == "history":     query_history(int(arg2 or 10))
    else:                      print(HELP)
