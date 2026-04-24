from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .memory import MemoryHit, PromptSection, estimate_tokens


@dataclass(slots=True)
class ContextBuildResult:
    prompt: str
    token_count: int
    sections: list[PromptSection] = field(default_factory=list)


class ContextWindowManager:
    """Build a prompt under a fixed token budget using priority-based eviction."""

    def __init__(self, max_tokens: int = 4000) -> None:
        self.max_tokens = max_tokens

    def _render(self, sections: Iterable[PromptSection]) -> ContextBuildResult:
        ordered = sorted(sections, key=lambda item: item.priority, reverse=True)
        kept = list(ordered)
        total = sum(section.token_count() for section in kept)
        while total > self.max_tokens and len(kept) > 1:
            lowest = min(range(len(kept)), key=lambda idx: (kept[idx].priority, kept[idx].token_count()))
            section = kept[lowest]
            if section.priority <= 1 and section.token_count() > 256:
                section = PromptSection(
                    name=section.name,
                    content=section.content[: max(256, len(section.content) // 2)] + "\n[trimmed]",
                    priority=section.priority,
                )
                kept[lowest] = section
            else:
                kept.pop(lowest)
            total = sum(section.token_count() for section in kept)

        prompt = "\n\n".join(
            f"## {section.name}\n{section.content}".strip() for section in kept if section.content.strip()
        )
        return ContextBuildResult(prompt=prompt, token_count=estimate_tokens(prompt), sections=kept)

    def build_prompt(
        self,
        system_policy: str,
        short_term: str,
        long_term: str,
        episodic: str,
        semantic: str,
    ) -> ContextBuildResult:
        sections = [
            PromptSection(name="Policy", content=system_policy, priority=100),
            PromptSection(name="Short-term memory", content=short_term, priority=90),
            PromptSection(name="Long-term facts", content=long_term, priority=70),
            PromptSection(name="Episodic memory", content=episodic, priority=50),
            PromptSection(name="Semantic knowledge", content=semantic, priority=30),
        ]
        return self._render(sections)

    @staticmethod
    def format_hits(hits: list[MemoryHit], title: str) -> str:
        if not hits:
            return ""
        lines = [f"{idx}. [{hit.source} | {hit.score:.2f}] {hit.content}" for idx, hit in enumerate(hits, start=1)]
        return f"{title}\n" + "\n".join(lines)
