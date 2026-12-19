"""Retrieval-backed offline fallback (CLAUDE.md §7):

1. BM25 over FAQ entries + past answered queries; above threshold -> stored answer + `[record_id]`.
2. For Q&A traffic (`req.messages` present), `KnowledgePipeline` supplies its own extractive
   passage fallback from the retrieved chunks.
3. Otherwise return `OFFLINE_MESSAGE` ("needs a model; try again shortly"). Never fabricate.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from app.core.cache.keys import normalize
from app.ingest.chunker import chunk_text
from app.qa.retrieval.text import content_words

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FallbackEntry:
    query: str
    answer: str
    record_id: str
    terms: frozenset[str]


@dataclass(frozen=True)
class FallbackHit:
    answer: str
    record_id: str
    bm25_score: float
    jaccard: float

    def formatted(self) -> str:
        return f"{self.answer} [{self.record_id}]"


def _faq_entries(adapter: Any) -> list[FallbackEntry]:
    """Extract question/answer entries from `faq` documents with chunk `record_id`s."""
    try:
        docs = adapter.load_documents()
    except ImportError as exc:  # e.g. adapter has PDF/DOCX docs in router image without parsers
        log.info("FAQ docs unavailable to offline fallback (%s); using past_queries only", exc)
        return []
    entries: list[FallbackEntry] = []
    for doc in docs:
        if doc.doc_type != "faq":
            continue
        for chunk in chunk_text(doc.doc_id, doc.text):
            lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            question = lines[0].split(">")[-1].strip()
            answer = " ".join(lines[1:]).strip()
            if question.endswith("?") and answer:
                terms = frozenset(content_words(question))
                if terms:
                    entries.append(FallbackEntry(question, answer, chunk.chunk_id, terms))
    return entries


def _past_query_entries(adapter: Any) -> list[FallbackEntry]:
    entries: list[FallbackEntry] = []
    for row in adapter.load_past_queries():
        q = (row.get("query") or "").strip()
        a = (row.get("answer") or "").strip()
        rid = (row.get("record_id") or "").strip()
        if q and a and rid:
            terms = frozenset(content_words(q))
            if terms:
                entries.append(FallbackEntry(q, a, rid, terms))
    return entries


class OfflineFallback:
    """BM25 + Jaccard-gated lookup over FAQ and past answered queries."""

    def __init__(
        self,
        entries: list[FallbackEntry],
        min_bm25: float = 2.0,
        min_jaccard: float = 0.55,
    ) -> None:
        self._entries = entries
        self._min_bm25 = min_bm25
        self._min_jaccard = min_jaccard
        corpus = [sorted(e.terms) or ["_"] for e in entries]
        self._bm25 = BM25Okapi(corpus) if entries else None

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def from_adapter(cls, adapter: Any | None = None, **kwargs) -> OfflineFallback:
        if adapter is None:
            from app.ingest.adapters import get_adapter

            adapter = get_adapter()
        seen: set[tuple[str, str]] = set()
        entries: list[FallbackEntry] = []
        for entry in _past_query_entries(adapter) + _faq_entries(adapter):
            key = (normalize(entry.query), entry.record_id)
            if key not in seen:
                seen.add(key)
                entries.append(entry)
        return cls(entries, **kwargs)

    def lookup(self, query: str) -> FallbackHit | None:
        if self._bm25 is None:
            return None
        q_terms = frozenset(content_words(query))
        if not q_terms:
            return None
        scores = self._bm25.get_scores(sorted(q_terms))
        best: FallbackHit | None = None
        best_rank = -1.0
        for entry, raw_score in zip(self._entries, scores, strict=True):
            score = float(raw_score)
            if score < self._min_bm25:
                continue
            jaccard = len(q_terms & entry.terms) / len(q_terms | entry.terms)
            if jaccard < self._min_jaccard:
                continue
            rank = jaccard * score
            if rank > best_rank:
                best_rank = rank
                best = FallbackHit(entry.answer, entry.record_id, round(score, 3), round(jaccard, 3))
        return best
