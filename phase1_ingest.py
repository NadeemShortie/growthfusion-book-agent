"""
phase1_ingest.py
Extracts text from a PDF and splits it into chapters.
Saves output to chapters_raw.json.

Usage:
    python phase1_ingest.py --pdf path/to/book.pdf
    python phase1_ingest.py --pdf path/to/book.pdf --out chapters_raw.json
"""
import fitz  # pymupdf
import re
import json
import argparse
import sys


# ── Chapter boundary patterns — tries each in order, uses first that finds ≥3 matches ──
CHAPTER_PATTERNS = [
    r'\n(CHAPTER\s+\d+[:\.\-]?\s*.+)\n',
    r'\n(Chapter\s+\d+[:\.\-]?\s*.+)\n',
    r'\n(CHAPTER\s+[A-Z]+[:\.\-]?\s*.+)\n',   # "CHAPTER ONE"
    r'\n(\d+\s*\n[A-Z][A-Za-z ]{5,50})\n',     # number then title on next line
    r'\[PAGE \d+\]\n(CHAPTER\s+\w+)',
]


def extract_text(pdf_path: str) -> str:
    """Extract full text from PDF with page markers."""
    doc = fitz.open(pdf_path)
    parts = []
    for i, page in enumerate(doc):
        text = page.get_text()
        parts.append(f"\n[PAGE {i + 1}]\n{text}")
    full_text = "".join(parts)
    print(f"📄 Extracted {len(doc)} pages  ({len(full_text.split()):,} words)")
    return full_text


def detect_chapters(full_text: str) -> list[dict]:
    """Try each pattern until we find one that detects ≥ 3 chapters."""
    for pattern in CHAPTER_PATTERNS:
        matches = list(re.finditer(pattern, full_text, re.MULTILINE))
        if len(matches) >= 3:
            print(f"✅ Chapter pattern matched — {len(matches)} chapters found")
            chapters = []
            for i, match in enumerate(matches):
                start = match.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
                text = full_text[start:end].strip()
                chapters.append({
                    "chapter_num": i + 1,
                    "title": match.group(1).strip().replace("\n", " "),
                    "text": text,
                    "word_count": len(text.split()),
                })
            return chapters

    return []


def fallback_split(full_text: str, n_sections: int = 12) -> list[dict]:
    """No chapter markers found — split into equal page-count chunks."""
    print(f"⚠️  No chapter markers detected. Splitting into ~{n_sections} sections.")
    pages = re.split(r'\[PAGE \d+\]', full_text)
    pages = [p.strip() for p in pages if p.strip()]
    size = max(1, len(pages) // n_sections)

    chapters = []
    for i in range(0, len(pages), size):
        chunk = pages[i:i + size]
        text = "\n".join(chunk)
        section_num = (i // size) + 1
        chapters.append({
            "chapter_num": section_num,
            "title": f"Section {section_num}",
            "text": text,
            "word_count": len(text.split()),
        })
    return chapters


def ingest(pdf_path: str, out_path: str = "chapters_raw.json") -> list[dict]:
    print(f"\n📖 Ingesting: {pdf_path}")
    full_text = extract_text(pdf_path)
    chapters = detect_chapters(full_text) or fallback_split(full_text)

    print(f"\n{'Ch':>4}  {'Words':>6}  Title")
    print("-" * 60)
    for ch in chapters:
        print(f"{ch['chapter_num']:>4}  {ch['word_count']:>6,}  {ch['title'][:50]}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chapters, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(chapters)} chapters → {out_path}")
    return chapters


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--out", default="chapters_raw.json")
    args = parser.parse_args()
    ingest(args.pdf, args.out)
