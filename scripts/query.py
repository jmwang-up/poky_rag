#!/usr/bin/env python
"""
Query the poky knowledge base.

Usage:
    python scripts/query.py "How to add a new layer?"
    python scripts/query.py --interactive
    python scripts/query.py --filter doc_type=bb "kernel recipe"
    python scripts/query.py --show-context "What is IMAGE_FSTYPES?"
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poky_rag.config import load_config
from poky_rag.embedder import create_embedder
from poky_rag.store import create_store
from poky_rag.retriever import Retriever
from poky_rag.qa import QAPipeline

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("query")


def _parse_filters(raw: list[str] | None) -> dict:
    """Parse ``--filter key=value`` args."""
    out = {}
    for f in raw or []:
        if "=" not in f:
            print(f"  ⚠ Skipping malformed filter: {f!r}")
            continue
        k, v = f.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main():
    parser = argparse.ArgumentParser(description="Poky Knowledge Base QA")
    parser.add_argument("query", nargs="?", help="Question to ask")
    parser.add_argument("--config", default=None, help="Config file path")
    parser.add_argument("--filter", action="append", help="Filter (e.g. doc_type=bb)")
    parser.add_argument("--k", type=int, default=None, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--show-context", action="store_true",
                        help="Show retrieved context instead of answering")
    args = parser.parse_args()

    if not args.query and not args.interactive:
        parser.print_help()
        print("\nProvide a query or use --interactive / -i")
        sys.exit(1)

    # ---- Bootstrap ---------------------------------------------------------
    config = load_config(args.config)

    embedder = create_embedder(config)
    store = create_store(config)
    rc = config.get("retrieval", {})
    retriever = Retriever(
        embedder=embedder,
        store=store,
        top_k=args.k or rc.get("top_k", 12),
        min_score=rc.get("score_threshold", 0.0),
    )
    qa = QAPipeline(
        retriever=retriever,
        llm_config=config.get("llm", {}),
    )

    # ---- Guard -------------------------------------------------------------
    n_docs = store.count()
    if n_docs == 0:
        print("!! 向量库为空！请先运行索引:\n")
        print("   python scripts/index_poky.py --poky-path /path/to/poky\n")
        sys.exit(1)

    print(f"  Poky QA  |  {n_docs} documents  |  "
          f"embedder: {type(embedder).__name__}  |  store: {type(store).__name__}")
    print()

    # ---- Handlers ----------------------------------------------------------
    def handle(q: str):
        flt = _parse_filters(args.filter)
        if args.show_context:
            results = retriever.retrieve(q, filter_dict=flt)
            print(f"\n{'='*60}")
            print(f"--- Top {len(results)} results")
            print(f"{'='*60}")
            for i, (doc, score) in enumerate(results, 1):
                src = doc.metadata.get("source_file", "?")
                ttl = doc.metadata.get("title", "")
                print(f"\n[{i}] score={score:.3f} | {src}")
                if ttl:
                    print(f"    title: {ttl}")
                text = doc.text[:300].replace("\n", "\n    ")
                print(f"    {text}{'…' if len(doc.text) > 300 else ''}")
        else:
            ans = qa.ask(q, filter_dict=flt)
            print(f"Q: {q}\n")
            print(f"A: {ans}\n")

    # ---- Interactive or one-shot -------------------------------------------
    if args.interactive:
        print("输入问题（或 Ctrl+C / 'quit' 退出）:\n")
        while True:
            try:
                q = input(">>> ").strip()
                if not q or q.lower() in ("quit", "exit", "q"):
                    break
                handle(q)
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break
    else:
        logger.error(f"args.query {args.query}")
        handle(args.query)


if __name__ == "__main__":
    main()
