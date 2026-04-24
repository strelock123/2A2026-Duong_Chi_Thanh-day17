from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable

from .memory import (
    EpisodicMemoryStore,
    FactRecord,
    LongTermMemoryStore,
    MemoryHit,
    SemanticMemoryStore,
    normalize_fact_value,
)


@dataclass(slots=True)
class RoutedMemory:
    intent: str
    hits: list[MemoryHit] = field(default_factory=list)


class MemoryRouter:
    """Route a query to the most relevant memory backends."""

    def __init__(
        self,
        long_term: LongTermMemoryStore,
        episodic: EpisodicMemoryStore,
        semantic: SemanticMemoryStore,
    ) -> None:
        self.long_term = long_term
        self.episodic = episodic
        self.semantic = semantic

    def classify(self, query: str) -> str:
        lowered = query.lower()
        semantic_words = [
            "docs",
            "document",
            "knowledge",
            "how to",
            "reference",
            "concept",
            "redis",
            "ttl",
            "embedding",
            "cosine",
        ]
        preference_patterns = [
            r"\bprefer\b",
            r"\blike\b",
            r"\bdislike\b",
            r"\bfavorite\b",
            r"\bavoid\b",
            r"\ballerg",
            r"\bdiet\b",
            r"user preference",
            r"what language should i use",
            r"should i use",
            r"which language",
            r"remember my",
        ]
        factual_words = ["what is", "how does", "explain", "define", "syntax", "meaning"]
        experience_words = ["last time", "before", "previous", "episode", "debug", "tried", "worked"]

        if any(word in lowered for word in semantic_words):
            return "semantic"
        if any(re.search(pattern, lowered) for pattern in preference_patterns):
            return "long_term"
        if any(word in lowered for word in experience_words):
            return "episodic"
        if any(word in lowered for word in factual_words):
            return "semantic"
        return "mixed"

    def _facts_to_hits(self, records: list[FactRecord], limit: int, query: str) -> list[MemoryHit]:
        lowered = query.lower()
        allowed_namespaces = {"preference", "avoid", "constraint", "fact", "profile"}
        if "tool" in lowered or "stack" in lowered or "framework" in lowered:
            allowed_namespaces.add("tooling")
        hits: list[MemoryHit] = []
        for record in records:
            if record.namespace not in allowed_namespaces:
                continue
            hits.append(
                MemoryHit(
                    source="long_term",
                    content=f"{record.namespace}: {normalize_fact_value(record.value)}",
                    score=1.0,
                    metadata=record.to_dict(),
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def retrieve(self, user_id: str, query: str, limit: int = 5) -> RoutedMemory:
        intent = self.classify(query)
        hits: list[MemoryHit] = []
        if intent in {"long_term", "mixed"}:
            records = self.long_term.all_facts(user_id=user_id)
            records = sorted(records, key=lambda item: item.created_at, reverse=True)
            hits.extend(self._facts_to_hits(records, limit, query))
            if intent == "mixed":
                hits.extend(self.long_term.search(user_id=user_id, query=query, limit=limit))
        if intent in {"episodic", "mixed"}:
            hits.extend(self.episodic.query(user_id=user_id, query=query, limit=limit))
        if intent in {"semantic", "mixed"}:
            hits.extend(self.semantic.search(query=query, limit=limit))
        hits.sort(key=lambda item: item.score, reverse=True)
        unique: list[MemoryHit] = []
        seen: set[tuple[str, str]] = set()
        for hit in hits:
            key = (hit.source, hit.content)
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
        return RoutedMemory(intent=intent, hits=unique[:limit])
