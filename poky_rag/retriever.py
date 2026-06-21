"""
Simple retriever: embed query → vector-store search → ranked results.
"""

import logging
from .embedder import BGEM3Embedder
from .store import VectorStore
from .loader import Document

logger = logging.getLogger(__name__)


class Retriever:
    """Dense retrieval over the poky vector store."""

    def __init__(
        self,
        embedder: BGEM3Embedder,
        store: VectorStore,
        top_k: int = 10,
        min_score: float = 0.0,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        filter_dict: dict | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k relevant documents for the query.

        Args:
            query: User question in natural language.
            k: Number of results (defaults to ``self.top_k``).
            filter_dict: Optional field filters, e.g. ``{"doc_type": "bb"}``.

        Returns:
            List of ``(Document, similarity_score)`` sorted by score descending.
        """
        qvec = self.embedder.embed_query(query)
        results = self.store.search(
            query_embedding=qvec,
            k=k or self.top_k,
            filter_dict=filter_dict,
        )
        return [(d, s) for d, s in results if s >= self.min_score]
