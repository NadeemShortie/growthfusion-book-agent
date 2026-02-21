"""
app.py — Book Agent Web UI
Streamlit admin tool for uploading books, running the AI extraction pipeline,
and studying structured knowledge. All data stored in Supabase PostgreSQL.

Run locally:
    SUPABASE_ANON_KEY=... ANTHROPIC_API_KEY=... py -3.11 -m streamlit run app.py

Or via .streamlit/secrets.toml (see secrets.toml.example).
"""

import io
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import streamlit as st

# ── Force UTF-8 stdout so emoji in phase1/2 print() calls don't crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── Paths (phase1 still needs a local temp file for chapters_raw.json) ─────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
CHAPTERS_PATH = os.path.join(SCRIPT_DIR, "chapters_raw.json")

sys.path.insert(0, SCRIPT_DIR)


# ── Supabase client ───────────────────────────────────────────────────────────

def _get_secret(key: str, default: str = "") -> str:
    """Read from env vars first, then Streamlit secrets."""
    val = os.environ.get(key, "")
    if not val:
        try:
            val = st.secrets.get(key, default)
        except Exception:
            val = default
    return val


SUPABASE_URL  = _get_secret("SUPABASE_URL", "https://cdxjojajhexqakhtlnxg.supabase.co")
SUPABASE_KEY  = _get_secret("SUPABASE_ANON_KEY")
ANTHROPIC_KEY = _get_secret("ANTHROPIC_API_KEY")

_supa = None
if SUPABASE_URL and SUPABASE_KEY:
    from supabase import create_client
    _supa = create_client(SUPABASE_URL, SUPABASE_KEY)


# ── Supabase read helpers ─────────────────────────────────────────────────────

def get_all_books() -> list[dict]:
    if not _supa:
        return []
    try:
        return _supa.table("ba_books").select("*").order("processed_at", desc=True).execute().data
    except Exception:
        return []


def get_book_chapters(book_id: int) -> list[dict]:
    """Return chapters for a book with all knowledge merged in."""
    if not _supa:
        return []
    try:
        chapters = (
            _supa.table("ba_chapters")
            .select("*")
            .eq("book_id", book_id)
            .order("chapter_num")
            .execute()
            .data
        )
        if not chapters:
            return []

        ch_ids = [c["id"] for c in chapters]

        def fetch_by_ids(table, id_list):
            return _supa.table(table).select("*").in_("chapter_id", id_list).execute().data

        knowledge    = {k["chapter_id"]: k for k in fetch_by_ids("ba_chapter_knowledge", ch_ids)}
        tactics_raw  = fetch_by_ids("ba_tactics", ch_ids)
        concepts_raw = fetch_by_ids("ba_concepts", ch_ids)
        when_raw     = fetch_by_ids("ba_when_to_apply", ch_ids)
        examples_raw = fetch_by_ids("ba_examples", ch_ids)
        quotes_raw   = fetch_by_ids("ba_quotes", ch_ids)
        tags_raw     = fetch_by_ids("ba_tags", ch_ids)

        def idx(rows, key, val_key):
            d = {}
            for r in rows:
                d.setdefault(r[key], []).append(r[val_key])
            return d

        def idx_obj(rows, key):
            d = {}
            for r in rows:
                d.setdefault(r[key], []).append(r)
            return d

        tactics    = idx(sorted(tactics_raw, key=lambda x: x.get("order_num", 0)), "chapter_id", "tactic_text")
        situations = idx(when_raw,     "chapter_id", "situation_text")
        examples   = idx(examples_raw, "chapter_id", "example_text")
        quotes     = idx(quotes_raw,   "chapter_id", "quote_text")
        tags       = idx(tags_raw,     "chapter_id", "tag")
        concepts   = idx_obj(concepts_raw, "chapter_id")

        result = []
        for ch in chapters:
            ch_id = ch["id"]
            ck = knowledge.get(ch_id, {})
            result.append({
                **ch,
                "core_principle": ck.get("core_principle"),
                "tactics":        tactics.get(ch_id, []),
                "when_to_apply":  situations.get(ch_id, []),
                "examples":       examples.get(ch_id, []),
                "quotes":         quotes.get(ch_id, []),
                "tags":           tags.get(ch_id, []),
                "concepts":       [{"term": c["term"], "definition": c["definition"]}
                                   for c in concepts.get(ch_id, [])],
            })
        return result
    except Exception as e:
        st.error(f"Error loading chapters: {e}")
        return []


def get_query_log(limit: int = 100) -> list[dict]:
    if not _supa:
        return []
    try:
        return (
            _supa.table("ba_query_log")
            .select("*")
            .order("queried_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )
    except Exception:
        return []


# ── Extraction helpers ────────────────────────────────────────────────────────

EXTRACT_PROMPT = """Read this book chapter carefully and extract structured knowledge.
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

MAX_WORDS     = 8000
EXTRACT_MODEL = "claude-opus-4-5-20251101"


def _clean_json(raw: str) -> dict:
    raw = raw.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.split("```")[0].strip()
    return json.loads(raw)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(pdf_path: str, title: str, author: str, subject: str, description: str):
    """
    Run the full book agent pipeline with Streamlit progress feedback.
    All extracted knowledge is saved directly to Supabase.
    Returns (True, book_id) on success, (False, None) on failure.
    """
    import anthropic
    import phase1_ingest as p1

    if not _supa:
        st.error("Supabase not connected. Set SUPABASE_ANON_KEY in secrets.")
        return False, None

    api_key = ANTHROPIC_KEY or st.session_state.get("api_key", "")
    if not api_key:
        st.error("Set your Anthropic API Key in the sidebar first.")
        return False, None

    os.environ["ANTHROPIC_API_KEY"] = api_key
    client = anthropic.Anthropic(api_key=api_key)

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    st.markdown("#### Phase 1 — Extracting chapters from PDF")
    p1_prog = st.progress(0, text="Reading PDF...")
    try:
        _buf = io.StringIO()
        _old_stdout, sys.stdout = sys.stdout, _buf
        try:
            chapters = p1.ingest(pdf_path, CHAPTERS_PATH)
        finally:
            sys.stdout = _old_stdout
        p1_prog.progress(100, text=f"Done — {len(chapters)} chapters detected")
        st.success(f"Phase 1 complete: {len(chapters)} chapters")
    except Exception as e:
        st.error(f"Phase 1 failed: {e}")
        return False, None

    # ── Phase 2 — Extract knowledge & save to Supabase ────────────────────────
    st.markdown("#### Phase 2 — Extracting knowledge with Claude → Supabase")
    p2_prog   = st.progress(0, text="Starting...")
    p2_status = st.empty()
    book_id   = None

    try:
        res = _supa.table("ba_books").insert({
            "title":          title,
            "author":         author,
            "pdf_filename":   os.path.basename(pdf_path),
            "total_chapters": len(chapters),
            "subject_matter": subject,
            "description":    description,
        }).execute()
        book_id = res.data[0]["id"]

        for i, chapter in enumerate(chapters):
            ch_label = f"Ch {chapter['chapter_num']}: {chapter['title'][:55]}..."
            p2_status.markdown(f"Processing **{ch_label}**")

            ch_res = _supa.table("ba_chapters").insert({
                "book_id":     book_id,
                "chapter_num": chapter["chapter_num"],
                "title":       chapter["title"],
                "raw_text":    chapter["text"],
                "word_count":  chapter["word_count"],
            }).execute()
            chapter_id = ch_res.data[0]["id"]

            text = chapter["text"]
            if chapter["word_count"] > MAX_WORDS:
                text = " ".join(text.split()[:MAX_WORDS]) + "\n\n[truncated]"

            try:
                response = client.messages.create(
                    model=EXTRACT_MODEL,
                    max_tokens=2000,
                    messages=[{
                        "role": "user",
                        "content": (
                            f"{EXTRACT_PROMPT}\n\n"
                            f"CHAPTER {chapter['chapter_num']}: {chapter['title']}\n\n"
                            f"{text}"
                        ),
                    }],
                )
                knowledge = _clean_json(response.content[0].text)

                _supa.table("ba_chapter_knowledge").insert({
                    "chapter_id":     chapter_id,
                    "core_principle": knowledge.get("core_principle"),
                }).execute()

                if knowledge.get("key_tactics"):
                    _supa.table("ba_tactics").insert([
                        {"chapter_id": chapter_id, "tactic_text": t, "order_num": idx}
                        for idx, t in enumerate(knowledge["key_tactics"])
                    ]).execute()

                if knowledge.get("important_concepts"):
                    _supa.table("ba_concepts").insert([
                        {"chapter_id": chapter_id, "term": c.get("term", ""), "definition": c.get("definition", "")}
                        for c in knowledge["important_concepts"]
                    ]).execute()

                if knowledge.get("when_to_apply"):
                    _supa.table("ba_when_to_apply").insert([
                        {"chapter_id": chapter_id, "situation_text": s}
                        for s in knowledge["when_to_apply"]
                    ]).execute()

                if knowledge.get("practical_examples"):
                    _supa.table("ba_examples").insert([
                        {"chapter_id": chapter_id, "example_text": e}
                        for e in knowledge["practical_examples"]
                    ]).execute()

                if knowledge.get("key_quotes"):
                    _supa.table("ba_quotes").insert([
                        {"chapter_id": chapter_id, "quote_text": q}
                        for q in knowledge["key_quotes"]
                    ]).execute()

                if knowledge.get("tags"):
                    _supa.table("ba_tags").insert([
                        {"chapter_id": chapter_id, "tag": t.lower().strip()}
                        for t in knowledge["tags"]
                    ]).execute()

            except json.JSONDecodeError as e:
                st.warning(f"JSON parse failed for chapter {chapter['chapter_num']}: {e}")
            except Exception as e:
                st.warning(f"Chapter {chapter['chapter_num']} error: {e}")

            p2_prog.progress(
                int((i + 1) / len(chapters) * 100),
                text=f"{i + 1}/{len(chapters)} chapters saved to Supabase",
            )
            if i < len(chapters) - 1:
                time.sleep(1)

        p2_status.empty()
        st.success(f"Phase 2 complete — all chapters saved to Supabase (book id={book_id})")

    except Exception as e:
        st.error(f"Phase 2 failed: {e}")
        return False, None

    # ── Phase 3 skipped ───────────────────────────────────────────────────────
    st.info(
        "Phase 3 (local vector store) skipped — Study Results is fully functional. "
        "The CLI query agent requires running phase3_vectorize.py separately."
    )

    return True, book_id


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Book Agent",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("📖 Book Agent")
st.sidebar.caption("Private knowledge extraction tool")
st.sidebar.markdown("---")

if _supa:
    st.sidebar.success("✅ Supabase connected")
else:
    st.sidebar.error("❌ Supabase not connected — set SUPABASE_ANON_KEY")

if ANTHROPIC_KEY:
    st.sidebar.success("✅ Anthropic API Key loaded")
else:
    typed_key = st.sidebar.text_input(
        "Anthropic API Key", type="password", key="api_key_input",
        help="Paste your sk-ant-... key here"
    )
    if typed_key:
        st.session_state["api_key"] = typed_key
        os.environ["ANTHROPIC_API_KEY"] = typed_key
        st.sidebar.success("✅ API Key set")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📤 Process Book", "📚 Study Results", "🔍 Query Log"],
    label_visibility="collapsed",
)

books = get_all_books()
if books:
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{len(books)} book{'s' if len(books) != 1 else ''} in database**")
    for b in books[-5:]:
        st.sidebar.markdown(f"- {b['title'][:30]}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Process Book
# ═══════════════════════════════════════════════════════════════════════════════

if page == "📤 Process Book":
    st.title("Process a New Book")
    st.markdown(
        "Upload a PDF, fill in the details, and the pipeline will extract structured "
        "knowledge chapter-by-chapter using Claude, then save everything to Supabase."
    )

    with st.form("book_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            title  = st.text_input("Book Title *", placeholder="Never Split the Difference")
            author = st.text_input("Author *",     placeholder="Chris Voss")
        with col2:
            subject     = st.text_input("Subject Matter", placeholder="Negotiation, Sales, Communication")
            description = st.text_area(
                "Description",
                placeholder="What is this book about? What do you hope to learn from it?",
                height=100,
            )

        pdf_file  = st.file_uploader("Upload PDF *", type=["pdf"])
        submitted = st.form_submit_button("🚀 Run Pipeline", type="primary", use_container_width=True)

    if submitted:
        if not title or not author or not pdf_file:
            st.error("Book Title, Author, and PDF are required.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.read())
                tmp_path = tmp.name

            st.markdown("---")
            st.subheader("Pipeline Progress")

            try:
                success, book_id = run_pipeline(tmp_path, title, author, subject, description)
                if success:
                    st.markdown("---")
                    st.success(
                        f"✅ **'{title}' processed successfully!** "
                        f"Switch to **Study Results** to explore the extracted knowledge."
                    )
                    st.balloons()
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Study Results
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📚 Study Results":
    st.title("Study Results")

    books = get_all_books()

    if not books:
        st.info("No books processed yet. Go to **Process Book** to upload your first book.")
        st.stop()

    book_labels = {f"{b['title']} — {b['author']}": b["id"] for b in books}
    selected    = st.selectbox("Select a book", list(book_labels.keys()))
    book_id     = book_labels[selected]
    book        = next(b for b in books if b["id"] == book_id)

    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chapters",  book.get("total_chapters", "?"))
    c2.metric("Author",    book.get("author", "?"))
    c3.metric("Subject",   book.get("subject_matter") or "—")
    c4.metric("Processed", str(book.get("processed_at", ""))[:10] or "?")

    if book.get("description"):
        st.info(book["description"])

    st.markdown("---")

    with st.spinner("Loading chapters from Supabase..."):
        chapters = get_book_chapters(book_id)

    if not chapters:
        st.warning("No chapters found for this book.")
        st.stop()

    all_tags = []
    for ch in chapters:
        all_tags.extend(ch.get("tags", []))

    tab_chapters, tab_tags, tab_concepts = st.tabs(
        [f"📖 Chapters ({len(chapters)})", "🏷️ Tags", "💡 All Concepts"]
    )

    with tab_chapters:
        unique_tags = sorted(set(all_tags))
        filter_tag  = st.selectbox("Filter by tag", ["(all)"] + unique_tags, key="tag_filter")

        shown = 0
        for ch in chapters:
            if filter_tag != "(all)" and filter_tag not in ch.get("tags", []):
                continue
            shown += 1

            with st.expander(
                f"**Ch {ch['chapter_num']}** — {ch['title']}  ({ch.get('word_count', 0):,} words)",
                expanded=False,
            ):
                if ch.get("core_principle"):
                    st.markdown(
                        f"<div style='background:#f0f7ff;padding:12px;border-radius:8px;"
                        f"border-left:4px solid #2563eb;margin-bottom:12px'>"
                        f"<strong>Core Principle:</strong> {ch['core_principle']}</div>",
                        unsafe_allow_html=True,
                    )

                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    if ch.get("tactics"):
                        st.markdown("**Key Tactics**")
                        for t in ch["tactics"]:
                            st.markdown(f"- {t}")
                with col_b:
                    if ch.get("when_to_apply"):
                        st.markdown("**When to Apply**")
                        for s in ch["when_to_apply"]:
                            st.markdown(f"- {s}")
                with col_c:
                    if ch.get("concepts"):
                        st.markdown("**Key Concepts**")
                        for c in ch["concepts"]:
                            st.markdown(f"**{c['term']}**: {c['definition']}")

                if ch.get("examples"):
                    st.markdown("**Practical Examples**")
                    for e in ch["examples"]:
                        st.markdown(
                            f"<div style='background:#f9f9f9;padding:8px 12px;"
                            f"border-left:3px solid #aaa;margin:4px 0'>{e}</div>",
                            unsafe_allow_html=True,
                        )

                if ch.get("quotes"):
                    st.markdown("**Quotes**")
                    for q in ch["quotes"]:
                        st.markdown(f'> *"{q}"*')

                if ch.get("tags"):
                    st.markdown(
                        " ".join(
                            f"<span style='background:#e0e7ff;padding:2px 8px;"
                            f"border-radius:12px;font-size:12px'>{t}</span>"
                            for t in ch["tags"]
                        ),
                        unsafe_allow_html=True,
                    )

        if shown == 0:
            st.info(f"No chapters tagged with '{filter_tag}'.")

    with tab_tags:
        st.markdown("### Tag Frequency")
        tag_counts = Counter(all_tags)
        if tag_counts:
            max_count = max(tag_counts.values())
            for tag, count in tag_counts.most_common():
                col_tag, col_bar, col_n = st.columns([2, 4, 1])
                col_tag.markdown(
                    f"<span style='background:#e0e7ff;padding:2px 8px;border-radius:12px'>{tag}</span>",
                    unsafe_allow_html=True,
                )
                col_bar.progress(count / max_count)
                col_n.markdown(f"**{count}**")
        else:
            st.info("No tags found.")

    with tab_concepts:
        st.markdown("### All Concepts Extracted")
        all_concepts = []
        for ch in chapters:
            for c in ch.get("concepts", []):
                all_concepts.append({
                    "Chapter":    f"Ch {ch['chapter_num']}: {ch['title'][:40]}",
                    "Term":       c["term"],
                    "Definition": c["definition"],
                })
        if all_concepts:
            st.dataframe(all_concepts, use_container_width=True, hide_index=True)
        else:
            st.info("No concepts extracted yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Query Log
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Query Log":
    st.title("Query Log")
    st.markdown(
        "Every question asked through the CLI agent is recorded here. "
        "Use this to spot which chapters get retrieved most, what situations "
        "people ask about, and whether the agent's answers are consistent over time."
    )

    rows = get_query_log(limit=100)

    if not rows:
        st.info("No queries logged yet. Use the CLI agent (`phase4_agent.py`) to ask questions.")
        st.stop()

    with st.expander("📊 Analytics", expanded=True):
        chapter_hits: dict[str, int] = {}
        for row in rows:
            titles_str = row.get("retrieved_chapter_titles", "") or ""
            for part in titles_str.split(","):
                part = part.strip()
                if part:
                    chapter_hits[part] = chapter_hits.get(part, 0) + 1

        if chapter_hits:
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.markdown("**Most-retrieved chapters**")
                sorted_hits = sorted(chapter_hits.items(), key=lambda x: x[1], reverse=True)
                max_hits = sorted_hits[0][1]
                for ch_title, count in sorted_hits[:8]:
                    ca, cb, cc = st.columns([4, 3, 1])
                    ca.markdown(f"<small>{ch_title[:45]}</small>", unsafe_allow_html=True)
                    cb.progress(count / max_hits)
                    cc.markdown(f"**{count}**")
            with col_stat2:
                st.metric("Total queries", len(rows))
                models_used = Counter(r.get("model_used", "?") for r in rows)
                st.markdown("**Models used**")
                for model, cnt in models_used.most_common():
                    st.markdown(f"- `{model}`: {cnt} queries")

    st.markdown("---")

    for row in rows:
        ts     = str(row.get("queried_at", ""))[:16]
        query  = row.get("query_text", "")
        chaps  = row.get("retrieved_chapter_titles", "")
        answer = row.get("response_text", "")
        model  = row.get("model_used", "")

        with st.expander(f"[{ts}]  {query[:80]}", expanded=False):
            st.markdown("**Situation asked:**")
            st.markdown(
                f"<div style='background:#f9f9f9;padding:10px 14px;border-radius:6px;"
                f"border-left:3px solid #6366f1'>{query}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Chapters retrieved:** {chaps}")
            st.markdown(f"**Model:** `{model}`")
            st.markdown("---")
            st.markdown(answer)
