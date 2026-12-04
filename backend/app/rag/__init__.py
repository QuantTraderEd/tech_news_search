"""Hybrid RAG modules: SQLite float16 embeddings, RRF hybrid retriever, and grounded Gemini synthesis."""

from .embedder import EmbedStats, GeminiEmbedder, build_embedding_text, pack_embedding, unpack_embedding
from .retriever import HybridRetriever, RetrievedDoc, extract_rag_keywords
from .service import RagAnswer, RagReferenceItem, RagService, extract_cited_indices

__all__ = [
    "EmbedStats",
    "GeminiEmbedder",
    "HybridRetriever",
    "RagAnswer",
    "RagReferenceItem",
    "RagService",
    "RetrievedDoc",
    "build_embedding_text",
    "extract_cited_indices",
    "extract_rag_keywords",
    "pack_embedding",
    "unpack_embedding",
]
