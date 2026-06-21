#!/usr/bin/env python
"""
Index a poky source tree into the vector database.

Usage:
    python scripts/index_poky.py --poky-path ../poky
    python scripts/index_poky.py --poky-path ../poky --recreate
    python scripts/index_poky.py --poky-path ../poky --no-embed   # dry-run
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

# Make the project importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poky_rag.config import load_config
from poky_rag.loader import load_poky_tree
from poky_rag.chunker import chunk_documents
from poky_rag.embedder import BaseEmbedder, create_embedder
from poky_rag.store import create_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("index")


def _print_stats(docs):
    """Print file-type statistics."""
    by_type = Counter(d.metadata.get("doc_type", "?") for d in docs)
    by_layer = Counter(d.metadata.get("layer", "?") for d in docs)

    print(f"\n  Type distribution:")
    for t, n in by_type.most_common():
        print(f"    {t:>12s}: {n:>5d}")
    print(f"  Layer distribution:")
    for l, n in by_layer.most_common():
        print(f"    {l:>15s}: {n:>5d}")


def main():
    parser = argparse.ArgumentParser(description="Index poky source tree")
    parser.add_argument("--poky-path", help="Path to poky repository root (overrides config)")
    parser.add_argument("--config", default=None, help="Config file path")
    parser.add_argument("--recreate", action="store_true", help="Drop and re-create collection")
    parser.add_argument("--no-embed", action="store_true", help="Dry-run: load & chunk only")
    args = parser.parse_args()

    # ---- Config ------------------------------------------------------------
    config = load_config(args.config)
    if args.poky_path:
        config["poky_path"] = args.poky_path

    poky_root = Path(config["poky_path"])
    if not poky_root.exists():
        logger.error("Poky path not found: %s", poky_root.resolve())
        logger.info("Clone it first:\n  git clone -b styhead git://git.yoctoproject.org/poky %s",
                    poky_root)
        sys.exit(1)

    # ---- Load --------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  Poky RAG Indexer")
    print(f"{'='*60}")
    print(f"  Source:   {poky_root.resolve()}")

    docs = load_poky_tree(str(poky_root.resolve()), output_json='docs.json')
    print(f"\n  Loaded {len(docs)} raw documents")
    _print_stats(docs)

    # ---- Chunk -------------------------------------------------------------
    docs = chunk_documents(docs, strategy="coarse")
    print(f"\n  After chunking: {len(docs)} chunks")

    if args.no_embed:
        print("\n  [DRY-RUN] Complete. Remove --no-embed to index.")
        return

    # ---- Embed -------------------------------------------------------------
    embedder: BaseEmbedder = create_embedder(config)
    print(f"\n  Embedding backend: {type(embedder).__name__}")
    print(f"  Dimension:        {embedder.dimension}")

    texts = [d.text for d in docs]
    print(f"  Encoding {len(texts)} chunks …", end=" ", flush=True)
    embeddings = embedder.embed(texts)
    print(f"done → {len(embeddings)} × {len(embeddings[0])}")

    # ---- Store -------------------------------------------------------------
    store = create_store(config)
    if args.recreate:
        store.delete_collection()
        store = create_store(config)

    print(f"  Storing in {type(store).__name__} …", end=" ", flush=True)
    store.add(docs, embeddings)
    print(f"done — {store.count()} vectors in '{store.collection_name}'")

    print(f"\n  [OK] Indexing complete!\n")


if __name__ == "__main__":
    main()
