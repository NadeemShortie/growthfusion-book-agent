"""
run_all.py  —  Full pipeline in one command.

Usage:
    python run_all.py --pdf "never_split_the_difference.pdf" \\
                      --title "Never Split the Difference" \\
                      --author "Chris Voss"

Steps:
    0. Create DB schema (knowledge_store.json)
    1. Ingest PDF → chapters_raw.json
    2. Extract knowledge with Claude → knowledge_store.json
    3. Build vector store → ./vector_store/
    4. Launch interactive agent
"""
import argparse
import subprocess
import sys
import os


def run_step(cmd: list[str], step: str):
    print(f"\n{'='*60}")
    print(f"▶  {step}")
    print("=" * 60)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n❌ Step failed: {step}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",    required=True,  help="Path to the PDF book file")
    parser.add_argument("--title",  required=True,  help="Book title")
    parser.add_argument("--author", default="Unknown")
    parser.add_argument("--store",  default="knowledge_store.json", help="Knowledge store file")
    parser.add_argument("--vector", default="./vector_store",       help="Vector store directory")
    parser.add_argument("--out",    default="chapters_raw.json",    help="Chapter JSON output")
    args = parser.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ Please set your API key first:")
        print("   export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    py = sys.executable

    run_step([py, "db_setup.py", args.store],
             "Phase 0 — Initialise knowledge store")

    run_step([py, "phase1_ingest.py", "--pdf", args.pdf, "--out", args.out],
             "Phase 1 — Ingest PDF and detect chapters")

    run_step([py, "phase2_extract.py",
              "--title",   args.title,
              "--author",  args.author,
              "--chapters", args.out,
              "--db",      args.store],
             "Phase 2 — Extract knowledge with Claude (this takes a few minutes)")

    run_step([py, "phase3_vectorize.py", "--db", args.store, "--store", args.vector],
             "Phase 3 — Build vector store")

    print(f"\n{'='*60}")
    print("▶  Phase 4 — Launching agent")
    print("=" * 60 + "\n")
    os.execlp(py, py, "phase4_agent.py", "--db", args.store, "--store", args.vector)


if __name__ == "__main__":
    main()
