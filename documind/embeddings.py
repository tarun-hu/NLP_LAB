"""
Embedding Generation and FAISS Vector Store for DocuMind.
Uses:
- sentence-transformers/all-MiniLM-L6-v2 (384-dimensional dense embeddings)
- FAISS IndexFlatIP (Cosine Similarity via L2-normalized vectors)
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from documind.chunking import TextChunk
from shared.utils import get_logger

logger = get_logger("Embeddings")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


class VectorStore:
    """
    FAISS-backed vector store for semantic retrieval of document chunks.
    """
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        logger.info(f"Loading Sentence-BERT model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks: List[TextChunk] = []

    def clear(self):
        """Reset the vector store and clear all indexed documents."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks.clear()
        logger.info("Cleared vector store index.")

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """
        Embed and index a list of text chunks.
        Returns the number of indexed chunks.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,  # Normalizing enables cosine similarity with IndexFlatIP
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        logger.info(f"Successfully indexed {len(chunks)} chunks. Total in store: {self.index.ntotal}")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> List[Tuple[TextChunk, float]]:
        """
        Search for the most semantically relevant chunks for a user query.

        Args:
            query: User's question or search query.
            top_k: Number of chunks to retrieve.
            min_similarity: Minimum cosine similarity threshold (range [-1, 1]).

        Returns:
            List of (TextChunk, similarity_score) tuples, ordered by descending score.
        """
        if self.index.ntotal == 0 or not query.strip():
            return []

        k = min(top_k, self.index.ntotal)
        query_vec = self.model.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype=np.float32)

        distances, indices = self.index.search(query_vec, k)
        
        results: List[Tuple[TextChunk, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.chunks):
                score = float(dist)
                if score >= min_similarity:
                    results.append((self.chunks[idx], score))

        return results

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal

    @property
    def indexed_documents(self) -> List[str]:
        return sorted(list({c.doc_name for c in self.chunks}))
