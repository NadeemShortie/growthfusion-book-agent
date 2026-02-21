"""
database.py
Central database layer — all reads/writes go through here.

Uses DuckDB in-memory + JSON file for persistence.
This avoids all file-locking issues on network/bindfs filesystems.

Storage layout on disk:
    knowledge_store.json  ← single JSON file, all tables, fully portable
"""
import duckdb
import json
import os
from pathlib import Path

STORE_FILE = os.getenv("BOOK_AGENT_STORE", "knowledge_store.json")

# ── Schema (in-memory DuckDB) ─────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS books (
    id            INTEGER PRIMARY KEY,
    title         VARCHAR NOT NULL,
    author        VARCHAR,
    pdf_filename  VARCHAR,
    total_chapters INTEGER,
    processed_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chapters (
    id           INTEGER PRIMARY KEY,
    book_id      INTEGER NOT NULL,
    chapter_num  INTEGER NOT NULL,
    title        VARCHAR,
    raw_text     VARCHAR,
    word_count   INTEGER,
    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chapter_knowledge (
    id              INTEGER PRIMARY KEY,
    chapter_id      INTEGER NOT NULL,
    core_principle  VARCHAR,
    extracted_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tactics (
    id           INTEGER PRIMARY KEY,
    chapter_id   INTEGER NOT NULL,
    tactic_text  VARCHAR NOT NULL,
    order_num    INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS concepts (
    id          INTEGER PRIMARY KEY,
    chapter_id  INTEGER NOT NULL,
    term        VARCHAR NOT NULL,
    definition  VARCHAR
);
CREATE TABLE IF NOT EXISTS when_to_apply (
    id              INTEGER PRIMARY KEY,
    chapter_id      INTEGER NOT NULL,
    situation_text  VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS examples (
    id           INTEGER PRIMARY KEY,
    chapter_id   INTEGER NOT NULL,
    example_text VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS quotes (
    id          INTEGER PRIMARY KEY,
    chapter_id  INTEGER NOT NULL,
    quote_text  VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS tags (
    id         INTEGER PRIMARY KEY,
    chapter_id INTEGER NOT NULL,
    tag        VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS query_log (
    id                       INTEGER PRIMARY KEY,
    query_text               VARCHAR NOT NULL,
    retrieved_chapter_ids    VARCHAR,
    retrieved_chapter_titles VARCHAR,
    response_text            VARCHAR,
    model_used               VARCHAR,
    queried_at               TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

TABLES = [
    "books", "chapters", "chapter_knowledge",
    "tactics", "concepts", "when_to_apply",
    "examples", "quotes", "tags", "query_log",
]


# ── Session class ─────────────────────────────────────────────────────────────

class Session:
    """
    In-memory DuckDB session backed by a JSON file on disk.

    Usage:
        with Session() as s:
            s.execute("INSERT ...")
        # JSON file is saved automatically on exit

    Or for read-only:
        with Session(readonly=True) as s:
            rows = s.execute("SELECT ...").fetchall()
    """

    def __init__(self, store_path: str = STORE_FILE, readonly: bool = False):
        self.store_path = store_path
        self.readonly   = readonly
        self.conn       = duckdb.connect(":memory:")
        self._ids       = {t: 0 for t in TABLES}   # auto-increment counters
        self._setup()

    def _setup(self):
        for stmt in _SCHEMA_SQL.strip().split(";"):
            s = stmt.strip()
            if s:
                self.conn.execute(s)
        self._load()

    def _load(self):
        """Load all tables from JSON file into in-memory DuckDB."""
        path = Path(self.store_path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, IOError):
            return

        for table in TABLES:
            rows = data.get(table, [])
            if not rows:
                continue
            cols    = list(rows[0].keys())
            col_str = ", ".join(cols)
            ph      = ", ".join("?" * len(cols))
            for row in rows:
                self.conn.execute(
                    f"INSERT OR IGNORE INTO {table} ({col_str}) VALUES ({ph})",
                    [row.get(c) for c in cols],
                )
            # Track max id for auto-increment
            max_id = max((r.get("id") or 0) for r in rows)
            self._ids[table] = max(self._ids[table], max_id)

    def save(self):
        """Export all tables to JSON file."""
        if self.readonly:
            return
        data = {}
        for table in TABLES:
            try:
                cur  = self.conn.execute(f"SELECT * FROM {table}")
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, row)) for row in cur.fetchall()]
                # Convert non-serializable types
                for row in rows:
                    for k, v in row.items():
                        if hasattr(v, "isoformat"):
                            row[k] = v.isoformat()
                data[table] = rows
            except Exception:
                data[table] = []

        Path(self.store_path).write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def next_id(self, table: str) -> int:
        self._ids[table] += 1
        return self._ids[table]

    def execute(self, sql: str, params=None):
        if params is not None:
            return self.conn.execute(sql, params)
        return self.conn.execute(sql)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.save()
        self.conn.close()


# ── Convenience function ──────────────────────────────────────────────────────

def open_session(store_path: str = STORE_FILE, readonly: bool = False) -> Session:
    return Session(store_path, readonly)


# ── Schema init ───────────────────────────────────────────────────────────────

def create_schema(store_path: str = STORE_FILE):
    """Initialise an empty store file (safe to call multiple times)."""
    path = Path(store_path)
    if not path.exists():
        path.write_text(json.dumps({t: [] for t in TABLES}, indent=2), encoding="utf-8")
        print(f"✅ Store created: {store_path}")
    else:
        print(f"✅ Store already exists: {store_path}")


# ── Write helpers ─────────────────────────────────────────────────────────────

def insert_book(s: Session, title: str, author: str, pdf_filename: str, total_chapters: int) -> int:
    book_id = s.next_id("books")
    s.execute(
        "INSERT INTO books VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [book_id, title, author, pdf_filename, total_chapters],
    )
    return book_id


def insert_chapter(s: Session, book_id: int, chapter_num: int,
                   title: str, raw_text: str, word_count: int) -> int:
    ch_id = s.next_id("chapters")
    s.execute(
        "INSERT INTO chapters VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
        [ch_id, book_id, chapter_num, title, raw_text, word_count],
    )
    return ch_id


def insert_knowledge(s: Session, chapter_id: int, knowledge: dict):
    k_id = s.next_id("chapter_knowledge")
    s.execute(
        "INSERT INTO chapter_knowledge VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
        [k_id, chapter_id, knowledge.get("core_principle")],
    )
    for i, t in enumerate(knowledge.get("key_tactics", [])):
        tid = s.next_id("tactics")
        s.execute("INSERT INTO tactics VALUES (?, ?, ?, ?)", [tid, chapter_id, t, i])

    for c in knowledge.get("important_concepts", []):
        cid = s.next_id("concepts")
        s.execute("INSERT INTO concepts VALUES (?, ?, ?, ?)",
                  [cid, chapter_id, c.get("term"), c.get("definition")])

    for sit in knowledge.get("when_to_apply", []):
        wid = s.next_id("when_to_apply")
        s.execute("INSERT INTO when_to_apply VALUES (?, ?, ?)", [wid, chapter_id, sit])

    for ex in knowledge.get("practical_examples", []):
        eid = s.next_id("examples")
        s.execute("INSERT INTO examples VALUES (?, ?, ?)", [eid, chapter_id, ex])

    for q in knowledge.get("key_quotes", []):
        qid = s.next_id("quotes")
        s.execute("INSERT INTO quotes VALUES (?, ?, ?)", [qid, chapter_id, q])

    for tag in knowledge.get("tags", []):
        tgid = s.next_id("tags")
        s.execute("INSERT INTO tags VALUES (?, ?, ?)", [tgid, chapter_id, tag.lower().strip()])


def log_query(store_path: str, query: str, chapters: list[dict], response: str, model: str):
    with open_session(store_path) as s:
        qid = s.next_id("query_log")
        s.execute(
            "INSERT INTO query_log VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
            [
                qid, query,
                json.dumps([c["chapter_id"] for c in chapters]),
                ", ".join(f"Ch {c['chapter_num']}: {c['title']}" for c in chapters),
                response, model,
            ],
        )


# ── Read helpers ──────────────────────────────────────────────────────────────

def get_all_chapters_with_knowledge(store_path: str) -> list[dict]:
    with open_session(store_path, readonly=True) as s:
        cur      = s.execute("""
            SELECT c.id, c.chapter_num, c.title, ck.core_principle
            FROM chapters c
            LEFT JOIN chapter_knowledge ck ON ck.chapter_id = c.id
            ORDER BY c.chapter_num
        """)
        cols     = [d[0] for d in cur.description]
        chapters = [dict(zip(cols, row)) for row in cur.fetchall()]

        for ch in chapters:
            ch_id = ch["id"]
            ch["tactics"]    = [r[0] for r in s.execute("SELECT tactic_text FROM tactics  WHERE chapter_id=? ORDER BY order_num", [ch_id]).fetchall()]
            ch["situations"] = [r[0] for r in s.execute("SELECT situation_text FROM when_to_apply WHERE chapter_id=?", [ch_id]).fetchall()]
            ch["examples"]   = [r[0] for r in s.execute("SELECT example_text FROM examples WHERE chapter_id=?", [ch_id]).fetchall()]
            ch["tags"]       = [r[0] for r in s.execute("SELECT tag FROM tags WHERE chapter_id=?", [ch_id]).fetchall()]

    return chapters


def get_chapters_by_ids(store_path: str, chapter_ids: list[int]) -> list[dict]:
    with open_session(store_path, readonly=True) as s:
        results = []
        for ch_id in chapter_ids:
            cur = s.execute("""
                SELECT c.id AS chapter_id, c.chapter_num, c.title, ck.core_principle
                FROM chapters c
                LEFT JOIN chapter_knowledge ck ON ck.chapter_id = c.id
                WHERE c.id = ?
            """, [ch_id])
            row = cur.fetchone()
            if not row:
                continue
            cols = [d[0] for d in cur.description]
            ch   = dict(zip(cols, row))
            ch["tactics"]  = [r[0] for r in s.execute("SELECT tactic_text FROM tactics  WHERE chapter_id=? ORDER BY order_num", [ch_id]).fetchall()]
            ch["examples"] = [r[0] for r in s.execute("SELECT example_text FROM examples WHERE chapter_id=?", [ch_id]).fetchall()]
            ch["quotes"]   = [r[0] for r in s.execute("SELECT quote_text   FROM quotes   WHERE chapter_id=?", [ch_id]).fetchall()]
            results.append(ch)
    return results
