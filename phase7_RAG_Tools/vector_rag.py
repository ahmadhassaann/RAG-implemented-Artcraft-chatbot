from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import chromadb
except ImportError as exc:  # pragma: no cover - dependency issue is surfaced at runtime
    chromadb = None
    _CHROMA_IMPORT_ERROR = exc
else:
    _CHROMA_IMPORT_ERROR = None


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
DEFAULT_COLLECTION_NAME = "crafts_stationary_world_rag"
DEFAULT_EMBED_DIM = 384
DEFAULT_MIN_SCORE = 0.22
DEFAULT_TOP_K = 4

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
    "your",
}


def _normalize_token(token: str) -> str:
    token = token.lower()
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token

RAG_BUSINESS_HINTS = {
    "wholesale",
    "stationery",
    "retail",
    "order",
    "orderid",
    "invoice",
    "delivery",
    "supplier",
    "stock",
    "inventory",
    "warehouse",
    "credit",
    "account",
    "dispatch",
    "courier",
    "gst",
    "tax",
    "quotation",
    "quote",
    "bulk",
    "reorder",
    "moq",
    "sku",
    "bill",
    "payment",
    "receipt",
    "balance",
    "statement",
    "toner",
    "cartridge",
    "calculator",
    "binder",
    "stapler",
    "laminator",
    "shredder",
    "label",
    "register",
    "folder",
    "file",
    "paper ream",
    "courier",
    "tracking",
    "whatsapp",
    "dispatch",
}


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_file: str
    category: str
    title: str
    chunk_type: str
    text: str
    tokens: List[str]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


def _safe_read_text(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def _tokenize(text: str) -> List[str]:
    return [normalized for token in TOKEN_RE.findall(text) if (normalized := _normalize_token(token)) not in STOPWORDS]


def _split_paragraphs(text: str) -> List[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    if not paragraphs and text.strip():
        return [text.strip()]
    return paragraphs


def _extract_header_metadata(text: str, source_file: str) -> Tuple[str, str, str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    doc_id = Path(source_file).stem
    category = "General"
    title = source_file

    for line in lines[:8]:
        lowered = line.lower()
        if lowered.startswith("document") and "id" in lowered:
            doc_id = line.split(":", 1)[1].strip() if ":" in line else doc_id
        elif lowered.startswith("category"):
            category = line.split(":", 1)[1].strip() if ":" in line else category
        elif lowered.startswith("title"):
            title = line.split(":", 1)[1].strip() if ":" in line else title

    return doc_id, category, title


def _doc_sort_key(path: Path) -> Tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    if not match:
        return (10**9, path.name)
    return (int(match.group(1)), path.name)


def _hash_index(token: str, dim: int, salt: bytes = b"") -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8, person=salt).digest()
    return int.from_bytes(digest, "big") % dim


class HashEmbeddingFunction:
    def __init__(self, dim: int = DEFAULT_EMBED_DIM):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        tokens = _tokenize(text)
        vector = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vector

        for index, token in enumerate(tokens):
            vector[_hash_index(token, self.dim, salt=b"tok")] += 1.0
            if index + 1 < len(tokens):
                bigram = f"{token}__{tokens[index + 1]}"
                vector[_hash_index(bigram, self.dim, salt=b"bigram")] += 0.7

        for token in tokens[: min(8, len(tokens))]:
            vector[_hash_index(token[:6], self.dim, salt=b"pref")] += 0.2

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed(text).tolist() for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self.embed(text).tolist()


class VectorRAGEngine:
    def __init__(
        self,
        docs_dir: str | Path,
        persist_dir: str | Path | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embed_dim: int = DEFAULT_EMBED_DIM,
        min_score: float = DEFAULT_MIN_SCORE,
    ):
        if chromadb is None:
            raise ImportError(
                "chromadb is required for the vector RAG implementation. Install it with `pip install chromadb`."
            ) from _CHROMA_IMPORT_ERROR

        self.docs_dir = Path(docs_dir)
        self.persist_dir = Path(persist_dir) if persist_dir else Path(__file__).resolve().parent / ".chromadb"
        self.collection_name = collection_name
        self.embedder = HashEmbeddingFunction(dim=embed_dim)
        self.min_score = min_score
        self.chunks: List[Chunk] = []
        self._client = None
        self._collection = None
        self.avg_doc_length: float = 0.0

    def _is_relevant_result(self, query_tokens: Sequence[str], chunk: Chunk, score: float) -> bool:
        chunk_tokens = set(chunk.tokens)
        query_token_set = set(query_tokens)
        overlap = len(query_token_set.intersection(chunk_tokens))
        if overlap >= 2:
            return True
        return overlap >= 1 and score >= self.min_score

    @staticmethod
    def _chunk_type_for_text(text: str) -> str:
        lowered = text.strip().lower()
        if lowered.startswith("q:") or lowered.startswith("question:"):
            return "qa"
        if lowered.startswith("document id:"):
            return "header"
        return "body"

    def _split_to_chunks(self, text: str, source_file: str) -> List[Chunk]:
        doc_id, category, title = _extract_header_metadata(text, source_file)
        paragraphs = _split_paragraphs(text)
        prepared: List[Tuple[str, str]] = []

        index = 0
        while index < len(paragraphs):
            paragraph = paragraphs[index]
            lowered = paragraph.lower()
            if lowered.startswith("q:") and index + 1 < len(paragraphs) and paragraphs[index + 1].lower().startswith("a:"):
                prepared.append(("qa", paragraph + "\n" + paragraphs[index + 1]))
                index += 2
                continue
            prepared.append((self._chunk_type_for_text(paragraph), paragraph))
            index += 1

        chunks: List[Chunk] = []
        buffer_text = ""
        buffer_type = "body"
        chunk_index = 1

        def flush_buffer(buffer: str, buffer_kind: str, current_index: int) -> int:
            nonlocal chunks
            if not buffer.strip():
                return current_index
            tokens = _tokenize(buffer)
            if not tokens:
                return current_index
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#C{current_index}",
                    doc_id=doc_id,
                    source_file=source_file,
                    category=category,
                    title=title,
                    chunk_type=buffer_kind,
                    text=buffer.strip(),
                    tokens=tokens,
                )
            )
            return current_index + 1

        for chunk_type, paragraph in prepared:
            candidate = f"{buffer_text}\n\n{paragraph}".strip() if buffer_text else paragraph
            token_count = len(_tokenize(candidate))
            if token_count <= 320:
                buffer_text = candidate
                buffer_type = "qa" if buffer_type == "qa" or chunk_type == "qa" else chunk_type
                continue

            chunk_index = flush_buffer(buffer_text, buffer_type, chunk_index)
            buffer_text = paragraph
            buffer_type = chunk_type

        if buffer_text:
            chunk_index = flush_buffer(buffer_text, buffer_type, chunk_index)

        return chunks

    def _ensure_client(self):
        if self._client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _ensure_collection(self):
        if self._collection is not None:
            return self._collection
        client = self._ensure_client()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection

    def build_index(self, force_rebuild: bool = True) -> None:
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")

        files = sorted(self.docs_dir.glob("*.txt"), key=_doc_sort_key)
        if not files:
            raise ValueError(f"No .txt files found in docs directory: {self.docs_dir}")

        client = self._ensure_client()
        if force_rebuild:
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            if self._collection.count() > 0:
                return

        chunks: List[Chunk] = []
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, str]] = []
        embeddings: List[List[float]] = []

        for file_path in files:
            text = _safe_read_text(file_path)
            for chunk in self._split_to_chunks(text, file_path.name):
                chunks.append(chunk)
                ids.append(chunk.chunk_id)
                documents.append(chunk.text)
                metadatas.append(
                    {
                        "doc_id": chunk.doc_id,
                        "source_file": chunk.source_file,
                        "category": chunk.category,
                        "title": chunk.title,
                        "chunk_type": chunk.chunk_type,
                    }
                )
                embeddings.append(self.embedder.embed(chunk.text).tolist())

        if not chunks:
            raise ValueError("No text chunks could be built from docs")

        self.chunks = chunks
        self.avg_doc_length = sum(len(chunk.tokens) for chunk in chunks) / len(chunks)
        self._collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def _collection_query(self, query: str, top_k: int) -> List[RetrievedChunk]:
        collection = self._ensure_collection()
        if collection.count() == 0:
            self.build_index(force_rebuild=False)
            collection = self._ensure_collection()
        result = collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[RetrievedChunk] = []
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            chunk = Chunk(
                chunk_id=f"{metadata.get('doc_id', 'unknown')}#{metadata.get('chunk_type', 'chunk')}",
                doc_id=metadata.get("doc_id", "unknown"),
                source_file=metadata.get("source_file", "unknown.txt"),
                category=metadata.get("category", "General"),
                title=metadata.get("title", ""),
                chunk_type=metadata.get("chunk_type", "body"),
                text=document,
                tokens=_tokenize(document),
            )
            similarity = 1.0 - float(distance)
            retrieved.append(RetrievedChunk(chunk=chunk, score=similarity))

        return retrieved

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[RetrievedChunk]:
        if self._collection is None:
            self._ensure_collection()
            if self._collection.count() == 0:
                self.build_index(force_rebuild=False)

        query_tokens = _tokenize(query)
        retrieved = self._collection_query(query, top_k=top_k)
        return [item for item in retrieved if item.score >= self.min_score and self._is_relevant_result(query_tokens, item.chunk, item.score)]

    def should_attach_context(self, query: str) -> bool:
        lower = query.lower()
        if any(hint in lower for hint in RAG_BUSINESS_HINTS):
            return True
        if self._collection is None:
            self._ensure_collection()
            if self._collection.count() == 0:
                self.build_index(force_rebuild=False)
        query_tokens = _tokenize(query)
        retrieved = self._collection_query(query, top_k=1)
        return bool(
            retrieved
            and retrieved[0].score >= self.min_score
            and self._is_relevant_result(query_tokens, retrieved[0].chunk, retrieved[0].score)
        )

    def build_prompt_context(self, query: str, top_k: int = DEFAULT_TOP_K) -> str:
        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved:
            return ""

        lines = []

        for index, item in enumerate(retrieved, start=1):
            excerpt = item.chunk.text.replace("\n", " ").strip()
            if len(excerpt) > 900:
                excerpt = excerpt[:897].rstrip() + "..."
            # Only include category if it's specific (not generic)
            if item.chunk.category and item.chunk.category.lower() not in {"general", "unknown", ""}:
                lines.append(f"[{item.chunk.category}] {excerpt}")
            else:
                lines.append(excerpt)

        return "\n\n".join(lines)

    def answer(self, query: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, object]:
        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved:
            return {
                "answer": (
                    "I could not find a direct match in the knowledge base. Please share the product name, quantity, and budget, "
                    "and I will help prepare a wholesale recommendation for your small business from Crafts Stationary World."
                ),
                "sources": [],
                "context": "",
            }

        lines = ["Crafts Stationary World wholesale guidance:"]
        sources: List[str] = []
        for item in retrieved:
            excerpt = item.chunk.text.replace("\n", " ").strip()
            if len(excerpt) > 240:
                excerpt = excerpt[:237].rstrip() + "..."
            lines.append(f"- {excerpt}")
            if item.chunk.source_file not in sources:
                sources.append(item.chunk.source_file)

        lines.append("")
        lines.append("Source documents: " + ", ".join(sources))
        lines.append("If you want, I can also convert this into a ready-to-order mixed stock suggestion for your retail shop.")

        return {
            "answer": "\n".join(lines),
            "sources": sources,
            "context": self.build_prompt_context(query, top_k=top_k),
        }


def build_default_rag() -> VectorRAGEngine:
    base_dir = Path(__file__).resolve().parent
    docs_dir = base_dir / "Docs"
    persist_dir = base_dir / ".chromadb"
    rag = VectorRAGEngine(docs_dir=docs_dir, persist_dir=persist_dir)
    rag.build_index(force_rebuild=False)
    return rag


@lru_cache(maxsize=1)
def get_default_rag_engine() -> VectorRAGEngine:
    return build_default_rag()
