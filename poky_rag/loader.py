"""
File loader for the Yocto Project poky source tree.

Handles all common file types across the poky repository:
  .bb / .bbappend   — BitBake recipes
  .bbclass          — BitBake class definitions
  .inc              — include files
  .conf             — configuration files
  .py               — Python modules
  .rst              — reStructuredText documentation
  .md               — Markdown files
  .sh               — shell scripts
  .cfg              — kernel config fragments
"""

import json
import re
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---- Data model ------------------------------------------------------------

@dataclass
class Document:
    """A single document/chunk from the poky knowledge base."""
    text: str
    metadata: dict = field(default_factory=dict)


# ---- Supported file types & skip rules -------------------------------------

SUPPORTED_EXTENSIONS = {'.bb', '.bbappend', '.bbclass', '.inc', '.conf',
                        '.py', '.rst', '.md', '.sh', '.cfg'}
IGNORE_DIRS = {'.git', 'build', 'tmp', 'cache', '__pycache__',
               '.sass-cache', 'node_modules', 'patches'}


# ---- BitBake metadata extraction -------------------------------------------

BB_KEY_VARS = [
    'SUMMARY', 'DESCRIPTION', 'HOMEPAGE', 'SECTION',
    'LICENSE', 'LIC_FILES_CHKSUM',
    'DEPENDS', 'RDEPENDS', 'RRECOMMENDS',
    'PV', 'PR', 'SRCREV',
    'EXTRA_OECONF', 'EXTRA_OEMAKE', 'PACKAGECONFIG',
]


def _extract_bb_vars(content: str) -> dict:
    """Extract well-known BitBake variable assignments from recipe text."""
    meta = {}
    for var in BB_KEY_VARS:
        # Matches: VAR = "val", VAR ?= "val", VAR += "val", VAR .= "val", etc.
        m = re.search(
            rf'^{var}\s*[?+.:]{{0,2}}=\s*(["\'])(.*?)(?<!\\)\1\s*(?:#.*)?$',
            content, re.MULTILINE,
        )
        if m:
            meta[var.lower()] = m.group(2).strip()
    return meta


# ---- Layer / category detection --------------------------------------------

LAYER_MAP = {
    'bitbake': 'bitbake',
    'documentation': 'documentation',
    'meta': 'meta',
    'meta-poky': 'meta-poky',
    'meta-selftest': 'meta-selftest',
    'meta-skeleton': 'meta-skeleton',
    'meta-yocto-bsp': 'meta-yocto-bsp',
    'scripts': 'scripts',
}


def _detect_layer(rel_path: str) -> str:
    return LAYER_MAP.get(Path(rel_path).parts[0], 'other')


def _detect_category(rel_path: str) -> Optional[str]:
    """Extract category from paths like meta/recipes-core/images/... → 'core'."""
    parts = Path(rel_path).parts
    for p in parts:
        if p.startswith('recipes-'):
            return p[len('recipes-'):]
    return None


def _detect_conf_type(rel_path: str) -> str:
    if '/machine/' in rel_path:     return 'machine'
    if '/distro/' in rel_path:      return 'distro'
    if rel_path.endswith('layer.conf'): return 'layer'
    return 'general'


# ---- RST title extraction --------------------------------------------------

def _extract_rst_title(content: str) -> Optional[str]:
    """Return the first RST heading (underlined by ===)."""
    lines = content.split('\n')
    for i in range(len(lines) - 1):
        uline = lines[i + 1].strip()
        if re.match(r'^=+\s*$', uline) and len(uline) >= 3 and lines[i].strip():
            return lines[i].strip()
    return None


# ---- Single-file loader ----------------------------------------------------

def load_file(filepath: str, poky_root: str) -> Optional[Document]:
    """
    Read a single file and return a Document with metadata.

    Args:
        filepath: Absolute path to the file.
        poky_root: Absolute path to the root of the poky checkout.

    Returns:
        Document or None if the file should be skipped.
    """
    ext = Path(filepath).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return None

    rel_path = str(Path(filepath).relative_to(poky_root))
    if any(part in IGNORE_DIRS for part in Path(rel_path).parts):
        return None

    try:
        content = Path(filepath).read_text(encoding='utf-8', errors='replace')
    except Exception:
        logger.warning("Failed to read %s", filepath)
        return None

    if not content.strip():
        return None

    doc_type = ext.lstrip('.')
    filename = Path(filepath).name
    layer = _detect_layer(rel_path)

    meta: dict = {
        'source_file': rel_path,
        'doc_type': doc_type,
        'layer': layer,
        'file_name': filename,
    }

    # ---- Type-specific enrichment ----
    if doc_type in ('bb', 'bbappend'):
        bb = _extract_bb_vars(content)
        meta.update(bb)
        meta['title'] = bb.get('summary', filename)
        if cat := _detect_category(rel_path):
            meta['category'] = cat

    elif doc_type == 'bbclass':
        meta['title'] = filename.removesuffix('.bbclass')
        if cat := _detect_category(rel_path):
            meta['category'] = cat

    elif doc_type == 'rst':
        if title := (_extract_rst_title(content) or filename):
            meta['title'] = title

    elif doc_type == 'conf':
        meta['conf_type'] = _detect_conf_type(rel_path)
        meta['title'] = filename

    elif doc_type in ('py', 'sh', 'md'):
        meta['title'] = filename

    return Document(text=content, metadata=meta)


# ---- Tree walker -----------------------------------------------------------

def load_poky_tree(poky_root: str,
                   progress_cb=None,
                   output_json: Optional[str] = None) -> list[Document]:
    """
    Walk *poky_root* recursively and load every supported file.

    Args:
        poky_root: Path to the local poky checkout.
        progress_cb: Optional ``callable(doc_count, total_attempted)``.
        output_json: If set, save documents to this JSON file path.

    Returns:
        List of Documents (one per supported file).
    """
    poky_root = str(Path(poky_root).resolve())
    documents: list[Document] = []
    skipped = 0

    for dirpath, dirnames, filenames in Path(poky_root).walk():
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fn in filenames:
            doc = load_file(str(dirpath / fn), poky_root)
            if doc:
                documents.append(doc)
            else:
                skipped += 1
            if progress_cb:
                progress_cb(len(documents), len(documents) + skipped)

    logger.info("Loaded %d documents (%d files skipped)", len(documents), skipped)

    if output_json:
        _save_documents_json(documents, output_json)

    return documents


def _save_documents_json(documents: list[Document], path: str) -> None:
    """Serialize documents to a JSON file (one object per document)."""
    data = []
    for doc in documents:
        entry = {"text": doc.text, "metadata": doc.metadata}
        data.append(entry)

    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved %d documents to %s", len(documents), path)
