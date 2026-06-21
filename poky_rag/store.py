"""
Vector store abstraction — supports Chroma (embedded) and Qdrant (embedded/server).

Factory function ``create_store(config)`` selects the backend based on
``config["vector_store"]["type"]``.
"""

import logging
from abc import ABC, abstractmethod
from .loader import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class VectorStore(ABC):
    """Abstract vector store interface for RAG."""

    collection_name: str

    @abstractmethod
    def add(self, documents: list[Document],
            embeddings: list[list[float]]) -> int:
        """Insert documents with their embeddings. Returns count."""

    @abstractmethod
    def search(self, query_embedding: list[float], k: int = 10,
               filter_dict: dict | None = None
               ) -> list[tuple[Document, float]]:
        """Return (Document, similarity_score) pairs."""

    @abstractmethod
    def count(self) -> int:
        """Number of indexed documents."""

    def delete_collection(self) -> None:
        """Drop the entire collection."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sanitise_payload(d: dict) -> dict:
    """Ensure all values are simple types so the DB doesn't choke."""
    clean = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is None:
            clean[k] = ""
        else:
            clean[k] = str(v)
    return clean


# ---------------------------------------------------------------------------
# Chroma (embedded, zero-config)
# ---------------------------------------------------------------------------

class ChromaStore(VectorStore):
    """Persistent ChromaDB vector store — local file, no server needed."""

    def __init__(self, path: str, collection_name: str = "poky"):
        import chromadb
        self.client = chromadb.PersistentClient(path=path)
        self.collection_name = collection_name

        try:
            self.collection = self.client.get_collection(collection_name)
            logger.info("Reusing collection '%s' (%d docs)",
                        collection_name, self.count())
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Created collection '%s'", collection_name)

    # -- VectorStore interface -----------------------------------------------

    def add(self, documents, embeddings) -> int:
        ids = [f"poky_{self.count() + i}" for i in range(len(documents))]
        self.collection.add(
            embeddings=embeddings,
            documents=[d.text for d in documents],
            metadatas=[_sanitise_payload(d.metadata) for d in documents],
            ids=ids,
        )
        return len(documents)

    def search(self, query_embedding, k=10, filter_dict=None
               ) -> list[tuple[Document, float]]:
        kwargs = dict(
            query_embeddings=[query_embedding],
            n_results=k,
        )
        if filter_dict:
            kwargs["where"] = filter_dict

        results = self.collection.query(**kwargs)

        docs: list[tuple[Document, float]] = []
        for i in range(len(results["ids"][0])):
            doc = Document(
                text=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
            )
            # Chroma cosine-space distance → similarity
            dist = results["distances"][0][i]
            sim = 1.0 - (dist / 2.0) if dist <= 2.0 else 0.0
            docs.append((doc, sim))
        return docs

    def count(self) -> int:
        return self.collection.count()

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Qdrant (embedded or server)
# ---------------------------------------------------------------------------

class QdrantStore(VectorStore):
    """Qdrant vector store — local embedded mode (no Docker needed)."""

    def __init__(
        self,
        path: str,
        collection_name: str = "poky",
        vector_size: int = 1024,
    ):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.client = QdrantClient(path=path)
        self.collection_name = collection_name

        exists = any(
            c.name == collection_name
            for c in self.client.get_collections().collections
        )
        if not exists:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s' (dim=%d)",
                        collection_name, vector_size)
        else:
            logger.info("Reusing Qdrant collection '%s' (%d docs)",
                        collection_name, self.count())

    # -- VectorStore interface -----------------------------------------------

    def add(self, documents, embeddings) -> int:
        from qdrant_client.models import PointStruct

        points = []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            payload = _sanitise_payload({"text": doc.text, **doc.metadata})
            points.append(PointStruct(
                id=abs(hash(doc.metadata.get("source_file", str(i)))),
                vector=emb,
                payload=payload,
            ))

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(documents)

    def search(self, query_embedding, k=10, filter_dict=None
               ) -> list[tuple[Document, float]]:
        from qdrant_client.models import (FieldCondition, Filter,
                                          MatchValue)

        qfilter = None
        if filter_dict:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_dict.items()
            ]
            qfilter = Filter(must=conditions)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=k,
            query_filter=qfilter,
        )

        docs = []
        for point in results:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            docs.append((Document(text=text, metadata=payload), point.score))
        return docs

    def count(self) -> int:
        try:
            return self.client.count(self.collection_name).count
        except Exception:
            return 0

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_store(config: dict) -> VectorStore:
    """Create a VectorStore from the application config dict."""
    sc = config.get("vector_store", {})
    store_type = sc.get("type", "chroma")

    if store_type == "chroma":
        return ChromaStore(
            path=sc.get("chroma_path", "./data/chroma_db"),
            collection_name=sc.get("collection_name", "poky"),
        )

    if store_type == "qdrant":
        # Use embedding dim from config, default to 1024 (bge-m3)
        dim = config.get("embedding", {}).get("dimension", 1024)
        return QdrantStore(
            path=sc.get("qdrant_path", "./data/qdrant_db"),
            collection_name=sc.get("collection_name", "poky"),
            vector_size=dim,
        )

    raise ValueError(f"Unsupported store type: {store_type}")
