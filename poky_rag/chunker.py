"""
Coarse-grained chunking strategies.

Most file types pass through unchanged (one file = one chunk).
RST documents are split by H1 heading sections.
Very large Python files (>2000 lines) are split by top-level class/function.
"""

import json
import re
import logging
from pathlib import Path
from .loader import Document

logger = logging.getLogger(__name__)


def chunk_documents(documents: list[Document],
                    strategy: str = "coarse") -> list[Document]:
    """
    Apply coarse-grained chunking to a list of documents.

    Args:
        documents: Raw documents from the loader.
        strategy: One of ``"coarse"``, ``"none"``.

    Returns:
        Chunked document list.
    """
    if strategy == "none":
        return documents

    chunked: list[Document] = []
    stats: dict[str, int] = {}

    for doc in documents:
        doc_type = doc.metadata.get('doc_type', '')
        if doc_type == 'rst':
            chunks = _split_rst_by_h1(doc)
        elif doc_type == 'py':
            chunks = _split_large_py(doc)
        else:
            chunks = [doc]

        key = f"{doc_type}: {'→'.join(str(len(c.text)) for c in chunks) if len(chunks) > 1 else '1'}"
        stats[key] = stats.get(key, 0) + 1
        chunked.extend(chunks)

    n_before = len(documents)
    n_after = len(chunked)
    if n_after > n_before:
        logger.info("Chunking: %d → %d documents (+%d RST/PY splits)",
                    n_before, n_after, n_after - n_before)

    # Write to chunk.json
    data = []
    for doc in chunked:
        data.append({"text": doc.text, "metadata": doc.metadata})
    Path("chunk.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote %d chunks to chunk.json", len(chunked))

    return chunked


# ---- RST split (by H1 ==== headings) ---------------------------------------

def _split_rst_by_h1(doc: Document) -> list[Document]:
    """Split a reStructuredText document on top-level '====' headings."""
    lines = doc.text.split('\n')

    # Locate H1 heading lines
    h1_ix: list[int] = []
    for i in range(1, len(lines)):
        if re.match(r'^=+\s*$', lines[i]) and len(lines[i]) >= 3 and lines[i - 1].strip():
            h1_ix.append(i - 1)

    if not h1_ix:
        return [doc]

    chunks: list[Document] = []
    for j, start in enumerate(h1_ix):
        end = h1_ix[j + 1] if j + 1 < len(h1_ix) else len(lines)
        text = '\n'.join(lines[start:end]).strip()
        if not text:
            continue
        meta = {**doc.metadata,
                'title': lines[start].strip(),
                'section_index': j}
        chunks.append(Document(text=text, metadata=meta))

    return chunks


# ---- Large Python file split (>2000 lines) ---------------------------------

_LARGE_PY_LIMIT = 2000


def _split_large_py(doc: Document) -> list[Document]:
    """Split a very large Python file by top-level ``class`` / ``def``."""
    lines = doc.text.split('\n')
    if len(lines) < _LARGE_PY_LIMIT:
        return [doc]

    split_ix: list[int] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if not line[0].isspace() and (stripped.startswith('class ')
                                      or stripped.startswith('def ')
                                      or stripped.startswith('async def ')):
            split_ix.append(i)

    if len(split_ix) <= 1:
        return [doc]

    chunks: list[Document] = []
    for j, start in enumerate(split_ix):
        end = split_ix[j + 1] if j + 1 < len(split_ix) else len(lines)
        text = '\n'.join(lines[start:end]).strip()
        if not text:
            continue
        first = text.split('\n')[0].strip()
        meta = {**doc.metadata, 'section_title': first}
        chunks.append(Document(text=text, metadata=meta))

    return chunks
