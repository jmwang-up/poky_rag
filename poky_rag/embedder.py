"""
Embedding abstraction — pluggable backends.

Supports local models (via sentence-transformers) and cloud APIs.

Usage::

    # auto-detect from config
    embedder = create_embedder(config)
    vecs = embedder.embed(["text-1", "text-2"])
    qvec = embedder.embed_query("your question")
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
#  Base embedder
# ===========================================================================


class BaseEmbedder(ABC):
    """Abstract embedding backend."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding vector dimension."""
        ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into normalized vectors."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a normalized vector."""
        ...


# ===========================================================================
#  Local: BAAI/bge-m3 via sentence-transformers
# ===========================================================================


class BGEM3Embedder(BaseEmbedder):
    """Local embedding using BAAI/bge-m3 via sentence-transformers.

    Requires the model to be downloaded first (see ``scripts/download_model.py``).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        use_fp16: bool = True,
        show_progress: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace model ID.
            device: ``"cuda"``, ``"cpu"``, or ``"auto"`` (auto-detect).
            batch_size: Batch size for encoding (lower if GPU OOM).
            use_fp16: Use half-precision (saves ~50 % VRAM).
            show_progress: Show tqdm progress bar during encoding.
        """
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.show_progress = show_progress

        import torch
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        logger.info("Loading %s on %s …", model_name, device)
        self.model = SentenceTransformer(model_name, device=device)

        if use_fp16 and device == "cuda":
            self.model.half()
            logger.info("FP16 enabled")

        self._dim = self.model.get_sentence_embedding_dimension()
        logger.info("Embedding dimension: %d", self._dim)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings: np.ndarray = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec: np.ndarray = self.model.encode(
            [text],
            normalize_embeddings=True,
        )
        return vec[0].tolist()


# ===========================================================================
#  Cloud: OpenAI Embeddings API
# ===========================================================================


class OpenAIEmbedder(BaseEmbedder):
    """Embedding via the OpenAI API (or any OpenAI-compatible endpoint).

    No local model required — calls ``/v1/embeddings`` over HTTP.

    Model         | Dimensions | Cost / 1M tokens
    --------------|-----------|------------------
    text-embedding-3-large  | 3072  | $0.13
    text-embedding-3-small  | 1536  | $0.02
    text-embedding-ada-002  | 1536  | $0.10
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        api_base: str = "https://api.openai.com/v1",
        dimensions: Optional[int] = None,
        batch_size: int = 64,
        max_retries: int = 3,
    ):
        """
        Args:
            model: OpenAI embedding model name.
            api_key: API key (defaults to ``OPENAI_API_KEY`` env var).
            api_base: API base URL (change for proxies / Ollama / vLLM).
            dimensions: Output dimensions (``text-embedding-3-*`` supports
                shrinking; ``None`` uses the model's default).
            batch_size: Max texts per API request.
            max_retries: Number of retries on transient failures.
        """
        import httpx

        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.api_base = api_base.rstrip("/")
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries

        if not self.api_key:
            raise ValueError(
                "OpenAI API key is required. "
                "Set OPENAI_API_KEY env var or pass api_key=."
            )

        self._client = httpx.Client(timeout=60.0)
        self._dim = dimensions or self._infer_dimension(model)

        # Lazy-load tiktoken encoder for precise token truncation
        self._encoder = None

        logger.info(
            "OpenAI embedder: model=%s dim=%d batch=%d",
            model, self._dim, batch_size,
        )

    # -- token truncation ----------------------------------------------------

    MAX_TOKENS = 8192  # OpenAI embedding API limit

    def _truncate(self, text: str) -> str:
        """Truncate text to fit within ``MAX_TOKENS`` using tiktoken."""
        if self._encoder is None:
            try:
                import tiktoken
                self._encoder = tiktoken.get_encoding("cl100k_base")
            except ImportError:
                logger.warning("tiktoken not installed; falling back to char truncation")
                return text[:20000]

        tokens = self._encoder.encode(text, disallowed_special=())
        if len(tokens) <= self.MAX_TOKENS:
            return text
        truncated = self._encoder.decode(tokens[:self.MAX_TOKENS])
        logger.debug("Truncated %d → %d tokens", len(tokens), self.MAX_TOKENS)
        return truncated

    # -- dimension helpers ---------------------------------------------------

    @staticmethod
    def _infer_dimension(model: str) -> int:
        """Return the default dimension for known models."""
        dims = {
            "text-embedding-3-large": 3072,
            "text-embedding-3-small": 1536,
            "text-embedding-ada-002": 1536,
        }
        return dims.get(model, 1536)

    @property
    def dimension(self) -> int:
        return self._dim

    # -- public API -----------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts via the OpenAI API."""
        results: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors = self._call_api(batch)
            results.extend(vectors)

        return results

    def embed_query(self, text: str) -> list[float]:
        return self._call_api([text])[0]

    # -- internal -------------------------------------------------------------

    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """Call the OpenAI embeddings endpoint with retries."""
        import httpx

        # Truncate each text to fit within the 8192-token limit (tiktoken-accurate)
        trimmed = [self._truncate(t) for t in texts]

        payload: dict = {
            "input": [t for t in trimmed if t.strip()],
            "model": self.model,
        }
        if not payload["input"]:
            return [[0.0] * self.dimension for _ in texts]
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        # Log request diagnostics to help debug connection issues
        input_texts = payload["input"]
        total_chars = sum(len(t) for t in input_texts)
        batch_info = (
            f"batch_size={len(input_texts)}, "
            f"total_chars={total_chars}, "
            f"min_len={min(len(t) for t in input_texts)}, "
            f"max_len={max(len(t) for t in input_texts)}"
        )

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info("Embedding request: %s", batch_info)
                resp = self._client.post(
                    f"{self.api_base}/embeddings",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                # Re-order by index (API may return out-of-order)
                ordered = sorted(data["data"], key=lambda x: x["index"])
                return [item["embedding"] for item in ordered]

            except httpx.HTTPStatusError as exc:
                last_exc = exc
                logger.warning(
                    "HTTP %d error (attempt %d/%d): %s",
                    exc.response.status_code, attempt, self.max_retries, exc,
                )
                if exc.response is not None:
                    try:
                        body = exc.response.text
                        logger.warning("API response body: %s", body[:500])
                    except Exception:
                        pass
                if attempt < self.max_retries:
                    import time
                    time.sleep(1.5 ** attempt)

            except httpx.RequestError as exc:
                last_exc = exc
                # Connection-level error — no HTTP response, log request details
                logger.warning(
                    "Connection error (attempt %d/%d): %s\n"
                    "  Request info: %s",
                    attempt, self.max_retries, exc, batch_info,
                )
                if attempt < self.max_retries:
                    import time
                    time.sleep(1.5 ** attempt)

        raise RuntimeError(
            f"OpenAI embedding failed after {self.max_retries} retries"
        ) from last_exc

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()


# ===========================================================================
#  Factory
# ===========================================================================


def create_embedder(config: dict) -> BaseEmbedder:
    """Create an embedder from the project configuration.

    The ``embedding.type`` key selects the backend:

    * ``"bge-m3"`` — local model (BGEM3Embedder)
    * ``"openai"`` — OpenAI API (OpenAIEmbedder)

    Args:
        config: The project config dictionary (loaded via ``load_config()``).

    Returns:
        A configured ``BaseEmbedder`` instance.
    """
    ec = config.get("embedding", {})
    embed_type = ec.get("type", "bge-m3")  # default for backward compatibility

    if embed_type == "openai":
        oa = ec.get("openai", {})
        logger.info("Creating OpenAI embedder (model=%s)", oa.get("model"))
        return OpenAIEmbedder(
            model=oa.get("model", "text-embedding-3-small"),
            api_key=oa.get("api_key"),
            api_base=oa.get("api_base", "https://api.openai.com/v1"),
            dimensions=oa.get("dimensions"),
            batch_size=oa.get("batch_size", 64),
        )

    # Default: local BGEM3Embedder
    logger.info("Creating local BGEM3 embedder (model=%s)", ec.get("model"))
    return BGEM3Embedder(
        model_name=ec.get("model", "BAAI/bge-m3"),
        device=ec.get("device", "auto"),
        batch_size=ec.get("batch_size", 32),
        use_fp16=ec.get("use_fp16", True),
    )
