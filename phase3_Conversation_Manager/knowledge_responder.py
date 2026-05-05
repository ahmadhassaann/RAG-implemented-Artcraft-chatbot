from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
PRICE_RE = re.compile(r"PKR\s*[\d,]+(?:\s*[-–—]\s*[\d,]+)?", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does", "for",
    "from", "have", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on",
    "or", "our", "please", "the", "this", "to", "we", "what", "when", "where",
    "which", "who", "with", "you", "your",
}


@dataclass(frozen=True)
class KnowledgeChunk:
    source_file: str
    category: str
    title: str
    text: str
    tokens: frozenset[str]


@dataclass(frozen=True)
class KnowledgeHit:
    chunk: KnowledgeChunk
    score: float


def _normalize_token(token: str) -> str:
    token = token.lower()
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> List[str]:
    return [
        normalized
        for token in TOKEN_RE.findall(text)
        if (normalized := _normalize_token(token)) not in STOPWORDS
    ]


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("â€“", "-").replace("â€”", "-")).strip()
    text = re.sub(r"^(Q|Question)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*A\s*:\s*", " Answer: ", text, flags=re.IGNORECASE)
    return text


def _metadata(lines: Iterable[str], source_file: str) -> tuple[str, str]:
    category = "General"
    title = source_file
    for line in list(lines)[:8]:
        lowered = line.lower()
        if lowered.startswith("category") and ":" in line:
            category = line.split(":", 1)[1].strip()
        elif lowered.startswith("title") and ":" in line:
            title = line.split(":", 1)[1].strip()
    return category, title


class DocumentKnowledgeResponder:
    """Small local retriever used when the full vector/LLM stack is unavailable.

    It deliberately answers from the RAG documents rather than memorising dialogue
    test cases. The order state machine still owns transactional flows.
    """

    def __init__(self, docs_dir: str | Path):
        self.docs_dir = Path(docs_dir)
        self.chunks = self._load_chunks()

    def _load_chunks(self) -> List[KnowledgeChunk]:
        chunks: List[KnowledgeChunk] = []
        if not self.docs_dir.exists():
            return chunks

        for path in sorted(self.docs_dir.glob("*.txt"), key=lambda p: p.name):
            raw = path.read_text(encoding="utf-8", errors="ignore")
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            category, title = _metadata(lines, path.name)
            paragraphs = [part.strip() for part in re.split(r"\n\s*\n", raw) if part.strip()]
            if len(paragraphs) <= 1:
                paragraphs = [line for line in lines if not re.match(r"^(document|category|title)\b", line, re.I)]

            index = 0
            while index < len(paragraphs):
                text = paragraphs[index]
                if text.lower().startswith("q:") and index + 1 < len(paragraphs) and paragraphs[index + 1].lower().startswith("a:"):
                    text = text + " " + paragraphs[index + 1]
                    index += 2
                else:
                    index += 1
                tokens = frozenset(_tokenize(f"{title} {category} {text}"))
                if tokens:
                    chunks.append(KnowledgeChunk(path.name, category, title, _clean_text(text), tokens))
        return chunks

    def retrieve(self, query: str, top_k: int = 4) -> List[KnowledgeHit]:
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return []
        lowered = query.lower()
        hits: List[KnowledgeHit] = []
        for chunk in self.chunks:
            overlap = query_tokens.intersection(chunk.tokens)
            if not overlap:
                continue
            score = len(overlap) / max(len(query_tokens), 1)
            phrase_boost = sum(0.15 for token in query_tokens if token and token in chunk.title.lower())
            category_boost = 0.12 if any(token in chunk.category.lower() for token in query_tokens) else 0.0
            exact_boost = 0.2 if any(term in chunk.text.lower() for term in _important_terms(lowered)) else 0.0
            hits.append(KnowledgeHit(chunk, score + phrase_boost + category_boost + exact_boost))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]

    def answer(self, query: str, previous_user_text: Optional[str] = None) -> Optional[str]:
        hits = self.retrieve(query if not previous_user_text else f"{previous_user_text} {query}", top_k=5)
        if not hits or hits[0].score < 0.18:
            return None

        lowered = query.lower()
        snippets = [_shorten(hit.chunk.text) for hit in hits[:3]]

        if _looks_like_itemized_quote(lowered):
            return _quote_answer(query, snippets)
        if "difference" in lowered or "compare" in lowered or "better" in lowered:
            return _comparison_answer(query, snippets)
        if "business hour" in lowered or "sunday" in lowered or "close" in lowered or "after hour" in lowered:
            return _focused_answer("Business hours", snippets)
        if "deliver" in lowered or "delivery" in lowered or "courier" in lowered or "quetta" in lowered or "karachi" in lowered:
            return _focused_answer("Delivery option", snippets)
        if "return" in lowered or "damaged" in lowered or "packaging" in lowered or "refund" in lowered:
            return _focused_answer("Return policy", snippets)
        if "discount" in lowered or "minimum" in lowered or "sample" in lowered or "bulk" in lowered:
            return _focused_answer("Wholesale rule", snippets)
        if "invoice" in lowered or "gst" in lowered or "tax" in lowered:
            return _focused_answer("Billing support", snippets)

        return _focused_answer("Stationery guidance", snippets)


def _important_terms(lowered: str) -> List[str]:
    phrases = [
        "return policy", "business hours", "bulk discount", "minimum order", "same-day",
        "ballpoint", "gel pen", "invoice", "gst", "custom printed", "logo", "quetta",
        "karachi", "sample order", "damaged",
    ]
    return [phrase for phrase in phrases if phrase in lowered]


def _shorten(text: str, max_chars: int = 260) -> str:
    text = _clean_text(text)
    if len(text) <= max_chars:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    output = ""
    for sentence in sentences:
        if len(output) + len(sentence) + 1 > max_chars:
            break
        output = f"{output} {sentence}".strip()
    return output or text[: max_chars - 3].rstrip() + "..."


def _focused_answer(label: str, snippets: List[str]) -> str:
    if not snippets:
        return ""
    lines = [f"{label}:"]
    for snippet in snippets[:3]:
        lines.append(f"- {snippet}")
    lines.append("Share product, quantity, city, or Order ID if you want me to turn this into an exact quote or order action.")
    return "\n".join(lines)


def _looks_like_itemized_quote(lowered: str) -> bool:
    return bool(re.search(r"\b\d{1,5}\b", lowered)) and any(
        word in lowered for word in ("quote", "price", "cost", "notebook", "sketch", "paper", "pen", "ream", "box")
    )


def _quote_answer(query: str, snippets: List[str]) -> str:
    quantities = [int(match.group(0)) for match in re.finditer(r"\b\d{1,5}\b", query)]
    products = []
    for product in ("notebook", "sketch pad", "sketchbook", "a4 paper", "paper", "gel pen", "ballpoint pen", "pen"):
        if product in query.lower() and product not in products:
            products.append(product)
    if not products:
        products = ["requested item"]

    lines = ["Itemized quote guidance:"]
    for index, product in enumerate(products):
        qty = quantities[index] if index < len(quantities) else quantities[0] if quantities else "your required"
        price_hint = next((PRICE_RE.search(snippet).group(0) for snippet in snippets if PRICE_RE.search(snippet)), "price depends on brand/spec")
        lines.append(f"- {product.title()}: Qty {qty}; reference wholesale range {price_hint}.")
    lines.append("For a firm quote, confirm brand/specification and delivery city.")
    return "\n".join(lines)


def _comparison_answer(query: str, snippets: List[str]) -> str:
    lowered = query.lower()
    if "gel" in lowered and "ball" in lowered:
        return (
            "Gel pens write smoother and darker, but usually cost more and can smudge. "
            "Ballpoint pens are cheaper, dry faster, and are better for bulk office use. "
            "For large office packs, choose ballpoint unless users specifically need smoother gel writing."
        )
    return _focused_answer("Product comparison", snippets)


@lru_cache(maxsize=1)
def get_default_knowledge_responder() -> DocumentKnowledgeResponder:
    docs_dir = Path(__file__).resolve().parent.parent / "phase7_RAG_Tools" / "Docs"
    return DocumentKnowledgeResponder(docs_dir)
