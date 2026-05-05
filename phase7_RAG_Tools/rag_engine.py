try:
    from .vector_rag import (
        Chunk,
        RetrievedChunk,
        VectorRAGEngine,
        build_default_rag,
        get_default_rag_engine,
    )
except Exception:
    # Allow running this module as a script (`python phase7_RAG_Tools/main.py`) where
    # relative imports may fail because the package isn't recognized. Fall back to
    # absolute imports using the package path.
    from phase7_RAG_Tools.vector_rag import (
        Chunk,
        RetrievedChunk,
        VectorRAGEngine,
        build_default_rag,
        get_default_rag_engine,
    )

StationeryRAG = VectorRAGEngine

__all__ = [
    "Chunk",
    "RetrievedChunk",
    "StationeryRAG",
    "VectorRAGEngine",
    "build_default_rag",
    "get_default_rag_engine",
]

