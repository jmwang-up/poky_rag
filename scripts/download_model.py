#!/usr/bin/env python
"""Download bge-m3 model from hf-mirror, then test embedding."""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from poky_rag.embedder import BGEM3Embedder

print("Downloading/loading BAAI/bge-m3 from hf-mirror.com ...")
e = BGEM3Embedder(device="cuda", batch_size=16)
print(f"Model loaded. Device: {e.device}, Dim: {e.dimension}")

r = e.embed(["What is Yocto Project?"])
print(f"Test embedding OK: dim={len(r[0])}")
print("DONE")
