# Phase 7 - RAG Tools (Crafts Stationary World)

This phase implements a complete local RAG pipeline for wholesale stationery support.

## What is implemented

- Document ingestion from `phase7_RAG_Tools/Docs`
- Paragraph-aware chunking with Q/A pair preservation
- Persistent Chroma vector database with local embedding index
- Grounded answer generation with source citation
- Business-aware response style for Crafts Stationary World
- Test suite to validate indexing, retrieval, and fallback behavior

## Files

- `rag_engine.py`: Core RAG engine
- `.chromadb/`: Persistent local vector database files
- `main.py`: CLI runner
- `test_rag.py`: Unit tests for RAG behavior
- `test_vector_db_rag.py`: Vector DB integration and prompt-injection tests

## Run assistant

From project root:

```powershell
python -m phase7_RAG_Tools.main
```

## Run tests

From project root:

```powershell
python -m pytest phase7_RAG_Tools/test_phase7_rag.py -q
python -m pytest phase7_RAG_Tools/test_vector_db_rag.py -q
```
