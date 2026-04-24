from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

try:
    import chromadb
except ImportError:
    chromadb = None

try:
    import redis
except ImportError:
    redis = None

Role = Literal["system", "user", "assistant"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def normalize_fact_value(value: str) -> str:
    cleaned = value.strip().rstrip(".")
    for separator in (", not ", " not ", ", instead of "):
        if separator in cleaned.lower():
            cleaned = re.split(separator, cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            break
    for separator in (" because ", " but ", " so ", " and "):
        if separator in cleaned.lower():
            cleaned = re.split(separator, cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            break
    return cleaned


def slugify_token(text: str) -> str:
    tokens = tokenize(text)
    return "-".join(tokens[:6]) if tokens else "value"


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = set(left) & set(right)
    if not overlap:
        return 0.0
    dot = sum(left[t] * right[t] for t in overlap)
    left_norm = math.sqrt(sum(v * v for v in left.values()))
    right_norm = math.sqrt(sum(v * v for v in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def simple_text_embedding(text: str, dimensions: int = 64) -> list[float]:
    vector = [0.0] * dimensions
    tokens = tokenize(text)
    if not tokens:
        return vector
    for token in tokens:
        index = hash(token) % dimensions
        vector[index] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str
    created_at: str = field(default_factory=lambda: utc_now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatMessage":
        return cls(
            role=data["role"],
            content=data["content"],
            created_at=data.get("created_at", utc_now().isoformat()),
        )


@dataclass(slots=True)
class MemoryHit:
    source: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class PromptSection:
    name: str
    content: str
    priority: int

    def token_count(self) -> int:
        return estimate_tokens(self.content)


@dataclass(slots=True)
class ShortTermMemory:
    """Sliding-window memory with a compact summary of evicted turns."""

    max_turns: int = 6
    summary: str = ""
    messages: list[ChatMessage] = field(default_factory=list)

    def add(self, role: Role, content: str) -> None:
        self.messages.append(ChatMessage(role=role, content=content))
        self._trim()

    def _trim(self) -> None:
        max_messages = max(2, self.max_turns * 2)
        while len(self.messages) > max_messages:
            removed = self.messages[:2]
            self.messages = self.messages[2:]
            snippet = " | ".join(
                f"{message.role}: {message.content[:80]}" for message in removed
            )
            self.summary = (
                f"{self.summary}\n{snippet}".strip()
                if self.summary
                else snippet
            )

    def render(self) -> str:
        parts: list[str] = []
        if self.summary:
            parts.append(f"Earlier summary:\n{self.summary}")
        if self.messages:
            recent = "\n".join(f"{m.role}: {m.content}" for m in self.messages)
            parts.append(f"Recent turns:\n{recent}")
        return "\n\n".join(parts).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": self.max_turns,
            "summary": self.summary,
            "messages": [message.to_dict() for message in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShortTermMemory":
        return cls(
            max_turns=data.get("max_turns", 6),
            summary=data.get("summary", ""),
            messages=[ChatMessage.from_dict(item) for item in data.get("messages", [])],
        )


@dataclass(slots=True)
class FactRecord:
    key: str
    value: str
    namespace: str
    user_id: str
    source: str = "conversation"
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    expires_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "namespace": self.namespace,
            "user_id": self.user_id,
            "source": self.source,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactRecord":
        return cls(
            key=data["key"],
            value=data["value"],
            namespace=data.get("namespace", "facts"),
            user_id=data.get("user_id", "default"),
            source=data.get("source", "conversation"),
            created_at=data.get("created_at", utc_now().isoformat()),
            expires_at=data.get("expires_at"),
        )


class JsonStore:
    def __init__(self, path: Path):
        self.path = path
        ensure_dir(self.path.parent)

    def _read_json(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write_json(self, data: list[dict[str, Any]]) -> None:
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class LongTermMemoryStore(JsonStore):
    @staticmethod
    def _resolve_conflicts(records: list[dict[str, Any]], record: FactRecord) -> list[dict[str, Any]]:
        filtered: list[dict[str, Any]] = []
        for raw in records:
            existing = FactRecord.from_dict(raw)
            if existing.user_id != record.user_id:
                filtered.append(raw)
                continue
            if existing.namespace == record.namespace and existing.key == record.key:
                continue
            filtered.append(raw)
        return filtered

    def add_fact(
        self,
        user_id: str,
        key: str,
        value: str,
        namespace: str = "facts",
        ttl_days: int | None = None,
        source: str = "conversation",
    ) -> FactRecord:
        expires_at = None
        if ttl_days is not None:
            expires_at = (utc_now() + timedelta(days=ttl_days)).isoformat()
        record = FactRecord(
            key=key,
            value=value,
            namespace=namespace,
            user_id=user_id,
            source=source,
            expires_at=expires_at,
        )
        items = self._read_json()
        items = self._resolve_conflicts(items, record)
        items.append(record.to_dict())
        self._write_json(items)
        return record

    def search(self, user_id: str, query: str, limit: int = 5) -> list[MemoryHit]:
        query_tokens = Counter(tokenize(query))
        hits: list[MemoryHit] = []
        for raw in self._read_json():
            record = FactRecord.from_dict(raw)
            if record.user_id != user_id:
                continue
            if record.expires_at and datetime.fromisoformat(record.expires_at) < utc_now():
                continue
            score = cosine_similarity(query_tokens, Counter(tokenize(record.key + " " + record.value)))
            if score <= 0:
                continue
            hits.append(
                MemoryHit(
                    source="long_term",
                    content=f"{record.namespace}: {normalize_fact_value(record.value)}",
                    score=score,
                    metadata=record.to_dict(),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]

    def all_facts(self, user_id: str | None = None) -> list[FactRecord]:
        records = [FactRecord.from_dict(item) for item in self._read_json()]
        if user_id is None:
            return records
        return [record for record in records if record.user_id == user_id]


class RedisLongTermMemoryStore:
    """Redis-backed long-term memory with per-record TTL."""

    def __init__(self, redis_url: str):
        if redis is None:
            raise RuntimeError("redis package is not installed.")
        self.redis_url = redis_url
        self.client = redis.from_url(redis_url, decode_responses=True)
        self.client.ping()

    @staticmethod
    def _record_key(user_id: str, namespace: str, created_at: str) -> str:
        return f"memory:long_term:{user_id}:{namespace}:{created_at}"

    def _remove_conflicts(self, record: FactRecord) -> None:
        pattern = f"memory:long_term:{record.user_id}:*"
        for key in self.client.scan_iter(match=pattern, count=100):
            raw = self.client.get(key)
            if not raw:
                continue
            existing = FactRecord.from_dict(json.loads(raw))
            if existing.namespace == record.namespace and existing.key == record.key:
                self.client.delete(key)

    def add_fact(
        self,
        user_id: str,
        key: str,
        value: str,
        namespace: str = "facts",
        ttl_days: int | None = None,
        source: str = "conversation",
    ) -> FactRecord:
        expires_at = None
        record = FactRecord(
            key=key,
            value=value,
            namespace=namespace,
            user_id=user_id,
            source=source,
        )
        self._remove_conflicts(record)
        record_key = self._record_key(user_id, namespace, record.created_at)
        payload = json.dumps(record.to_dict(), ensure_ascii=False)
        if ttl_days is not None:
            expires_at = (utc_now() + timedelta(days=ttl_days)).isoformat()
            record.expires_at = expires_at
            payload = json.dumps(record.to_dict(), ensure_ascii=False)
            self.client.setex(record_key, timedelta(days=ttl_days), payload)
        else:
            self.client.set(record_key, payload)
        return record

    def _iter_records(self, user_id: str) -> list[FactRecord]:
        pattern = f"memory:long_term:{user_id}:*"
        records: list[FactRecord] = []
        for key in self.client.scan_iter(match=pattern, count=100):
            raw = self.client.get(key)
            if not raw:
                continue
            records.append(FactRecord.from_dict(json.loads(raw)))
        return records

    def search(self, user_id: str, query: str, limit: int = 5) -> list[MemoryHit]:
        query_tokens = Counter(tokenize(query))
        hits: list[MemoryHit] = []
        for record in self._iter_records(user_id):
            score = cosine_similarity(query_tokens, Counter(tokenize(record.key + " " + record.value)))
            if score <= 0:
                continue
            hits.append(
                MemoryHit(
                    source="long_term",
                    content=f"{record.namespace}: {normalize_fact_value(record.value)}",
                    score=score,
                    metadata=record.to_dict(),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]

    def all_facts(self, user_id: str | None = None) -> list[FactRecord]:
        if user_id is None:
            pattern = "memory:long_term:*"
            user_records: list[FactRecord] = []
            for key in self.client.scan_iter(match=pattern, count=100):
                raw = self.client.get(key)
                if not raw:
                    continue
                user_records.append(FactRecord.from_dict(json.loads(raw)))
            return user_records
        return self._iter_records(user_id)


@dataclass(slots=True)
class EpisodeRecord:
    task: str
    trajectory: list[str]
    outcome: str
    reflection: str
    user_id: str
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "trajectory": self.trajectory,
            "outcome": self.outcome,
            "reflection": self.reflection,
            "user_id": self.user_id,
            "created_at": self.created_at,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeRecord":
        return cls(
            task=data["task"],
            trajectory=list(data.get("trajectory", [])),
            outcome=data.get("outcome", ""),
            reflection=data.get("reflection", ""),
            user_id=data.get("user_id", "default"),
            created_at=data.get("created_at", utc_now().isoformat()),
            tags=list(data.get("tags", [])),
        )


class EpisodicMemoryStore:
    def __init__(self, path: Path):
        self.path = path
        ensure_dir(self.path.parent)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, record: EpisodeRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def query(self, user_id: str, query: str, limit: int = 5) -> list[MemoryHit]:
        query_tokens = Counter(tokenize(query))
        hits: list[MemoryHit] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = EpisodeRecord.from_dict(json.loads(line))
            if record.user_id != user_id:
                continue
            haystack = " ".join([record.task, record.outcome, record.reflection, " ".join(record.tags)])
            score = cosine_similarity(query_tokens, Counter(tokenize(haystack)))
            if score <= 0:
                continue
            hits.append(
                MemoryHit(
                    source="episodic",
                    content=f"{record.task} -> {record.outcome}",
                    score=score,
                    metadata=record.to_dict(),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]


@dataclass(slots=True)
class DocumentRecord:
    doc_id: str
    title: str
    content: str
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        return cls(
            doc_id=data["doc_id"],
            title=data["title"],
            content=data["content"],
            tags=list(data.get("tags", [])),
        )


class SemanticMemoryStore(JsonStore):
    def add_documents(self, documents: Iterable[DocumentRecord]) -> None:
        items = self._read_json()
        existing_ids = {item["doc_id"] for item in items if "doc_id" in item}
        for document in documents:
            if document.doc_id in existing_ids:
                continue
            items.append(document.to_dict())
        self._write_json(items)

    def search(self, query: str, limit: int = 5) -> list[MemoryHit]:
        query_vector = Counter(tokenize(query))
        hits: list[MemoryHit] = []
        for raw in self._read_json():
            document = DocumentRecord.from_dict(raw)
            text = f"{document.title} {document.content} {' '.join(document.tags)}"
            score = cosine_similarity(query_vector, Counter(tokenize(text)))
            if score <= 0:
                continue
            hits.append(
                MemoryHit(
                    source="semantic",
                    content=f"{document.title}: {document.content}",
                    score=score,
                    metadata=document.to_dict(),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]


class ChromaSemanticMemoryStore:
    """Chroma-backed semantic memory using local persistent storage."""

    def __init__(self, path: Path | str, collection_name: str = "day17-semantic") -> None:
        if chromadb is None:
            raise RuntimeError("chromadb package is not installed.")
        self.path = Path(path)
        ensure_dir(self.path)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents: Iterable[DocumentRecord]) -> None:
        docs = list(documents)
        if not docs:
            return
        self.collection.upsert(
            ids=[doc.doc_id for doc in docs],
            documents=[doc.content for doc in docs],
            embeddings=[simple_text_embedding(f"{doc.title} {doc.content} {' '.join(doc.tags)}") for doc in docs],
            metadatas=[
                {
                    "title": doc.title,
                    "doc_id": doc.doc_id,
                    "tags": ",".join(doc.tags),
                }
                for doc in docs
            ],
        )

    def search(self, query: str, limit: int = 5) -> list[MemoryHit]:
        result = self.collection.query(
            query_embeddings=[simple_text_embedding(query)],
            n_results=limit,
        )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids = result.get("ids", [[]])[0]

        hits: list[MemoryHit] = []
        for doc_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = metadata or {}
            title = metadata.get("title", doc_id)
            score = 1.0 / (1.0 + float(distance or 0.0))
            hits.append(
                MemoryHit(
                    source="semantic",
                    content=f"{title}: {document}",
                    score=score,
                    metadata={
                        "doc_id": metadata.get("doc_id", doc_id),
                        "title": title,
                        "tags": metadata.get("tags", ""),
                        "distance": distance,
                    },
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]


def extract_facts_from_message(message: str) -> list[tuple[str, str, str, int]]:
    text = message.strip()
    lowered = text.lower()
    facts: list[tuple[str, str, str, int]] = []

    allergy_match = re.search(
        r"\b(?:i am|i'm)?\s*allergic to ([^.!,;]+)",
        lowered,
    )
    if allergy_match:
        value = normalize_fact_value(allergy_match.group(1))
        facts.append(("profile", "allergy", value, 90))

    dietary_match = re.search(
        r"\b(?:i am|i'm)?\s*(vegetarian|vegan|gluten free|gluten-free)\b",
        lowered,
    )
    if dietary_match:
        value = normalize_fact_value(dietary_match.group(1))
        facts.append(("profile", "diet", value, 90))

    preference_rules = [
        (r"\bi like ([^.!,;]+)", "preference", 90),
        (r"\bi prefer ([^.!,;]+)", "preference", 90),
        (r"\bi love ([^.!,;]+)", "preference", 90),
        (r"\bi don't like ([^.!,;]+)", "avoid", 90),
        (r"\bi dislike ([^.!,;]+)", "avoid", 90),
        (r"(?:^|[.!?]\s*)i use ([^.!,;]+)", "tooling", 60),
        (r"(?:^|[.!?]\s*)i work with ([^.!,;]+)", "tooling", 60),
        (r"\bi need ([^.!,;]+)", "constraint", 30),
        (r"\bremember ([^.!,;]+)", "fact", 30),
        (r"\bmy favorite ([^.!,;]+)", "preference", 90),
    ]
    for pattern, namespace, ttl_days in preference_rules:
        match = re.search(pattern, lowered)
        if match:
            value = match.group(1).strip().rstrip(".")
            value = normalize_fact_value(value)
            key = f"{namespace}:{slugify_token(value)}"
            facts.append((namespace, key, value, ttl_days))

    if "prefer" in lowered and "because" in lowered:
        facts.append(("preference", "preference-rationale", text, 90))

    return facts


def load_domain_documents(path: Path) -> list[DocumentRecord]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DocumentRecord.from_dict(item) for item in data]


def seed_domain_documents(path: Path) -> list[DocumentRecord]:
    documents = [
        DocumentRecord(
            doc_id="async-101",
            title="Python async and await",
            content="Use async and await for cooperative concurrency. Do not block the event loop.",
            tags=["python", "async", "concurrency"],
        ),
        DocumentRecord(
            doc_id="redis-ttl",
            title="Redis TTL strategy",
            content="Store long-term preferences with TTLs so stale data expires automatically.",
            tags=["redis", "ttl", "memory"],
        ),
        DocumentRecord(
            doc_id="chroma-search",
            title="Semantic retrieval",
            content="Use embeddings and cosine similarity to fetch top-k relevant chunks from domain docs.",
            tags=["chroma", "embeddings", "retrieval"],
        ),
        DocumentRecord(
            doc_id="langgraph-flow",
            title="LangGraph memory routing",
            content="Route query intents to short-term, long-term, episodic, or semantic memory before answering.",
            tags=["langgraph", "router", "agent"],
        ),
        DocumentRecord(
            doc_id="debugging-loop",
            title="Debugging workflow",
            content="Record trajectory, outcome, and reflection after a failed attempt so the agent can learn.",
            tags=["episodic", "debugging", "reflection"],
        ),
    ]
    ensure_dir(path.parent)
    path.write_text(json.dumps([doc.to_dict() for doc in documents], ensure_ascii=False, indent=2), encoding="utf-8")
    return documents


def create_long_term_store(path: Path, redis_url: str = "", backend: str = "auto") -> tuple[Any, str]:
    backend = backend.lower()
    if backend in {"redis", "auto"} and redis_url:
        try:
            return RedisLongTermMemoryStore(redis_url), "redis"
        except Exception:
            if backend == "redis":
                raise
    return LongTermMemoryStore(path), "json"


def create_semantic_store(
    path: Path,
    chroma_path: Path | str,
    backend: str = "auto",
) -> tuple[Any, str]:
    backend = backend.lower()
    if backend in {"chroma", "auto"} and chromadb is not None:
        try:
            return ChromaSemanticMemoryStore(chroma_path), "chroma"
        except Exception:
            if backend == "chroma":
                raise
    return SemanticMemoryStore(path), "json"
