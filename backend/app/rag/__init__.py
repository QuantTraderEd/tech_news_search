"""Hybrid RAG modules: SQLite float16 embeddings, RRF hybrid retriever, and grounded Gemini synthesis."""

from .service import RagAnswer, RagService, RagReferenceItem, extract_cited_indices
from .embedder import EmbedStats, GeminiEmbedder, pack_embedding, unpack_embedding, build_embedding_text
from .retriever import RetrievedDoc, HybridRetriever, extract_rag_keywords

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
