from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypedDict

from .config import AppConfig
from .context import ContextBuildResult, ContextWindowManager
from .memory import (
    EpisodicMemoryStore,
    EpisodeRecord,
    ShortTermMemory,
    create_long_term_store,
    create_semantic_store,
    extract_facts_from_message,
    seed_domain_documents,
    estimate_tokens,
    load_domain_documents,
)
from langgraph.graph import END, START, StateGraph
from .openai_client import OpenAIClientError, OpenAIResponsesClient
from .router import MemoryRouter


@dataclass(slots=True)
class AgentTurnResult:
    reply: str
    prompt: str
    intent: str
    memory_hits: list[dict[str, object]] = field(default_factory=list)
    token_count: int = 0
    context: ContextBuildResult | None = None


class AgentState(TypedDict, total=False):
    user_id: str
    session_id: str
    message: str
    system_policy: str
    intent: str
    hits: list[dict[str, object]]
    retrieved_text: str
    context: ContextBuildResult
    prompt: str
    reply: str


class MultiMemoryAgent:
    def __init__(
        self,
        data_dir: Path | str = "data",
        llm: Callable[[str], str] | None = None,
        max_context_tokens: int = 4000,
        config: AppConfig | None = None,
    ) -> None:
        self.config = config or AppConfig(data_dir=str(data_dir))
        self.data_dir = Path(self.config.data_dir or data_dir)
        self.llm = llm
        self.short_term = ShortTermMemory(max_turns=6)
        self.long_term, self.long_term_backend = create_long_term_store(
            self.data_dir / "long_term.json",
            redis_url=self.config.redis_url,
            backend=self.config.long_term_backend,
        )
        self.episodic = EpisodicMemoryStore(self.data_dir / "episodic.jsonl")
        self.semantic, self.semantic_backend = create_semantic_store(
            self.data_dir / "semantic.json",
            chroma_path=self.config.chroma_path,
            backend=self.config.semantic_backend,
        )
        self.router = MemoryRouter(self.long_term, self.episodic, self.semantic)
        self.context_manager = ContextWindowManager(max_tokens=max_context_tokens)
        self.openai_client = OpenAIResponsesClient(self.config) if self.config.llm_provider == "openai" else None
        self._seed_semantic_store()
        self.graph = self._build_graph() if self.config.use_langgraph else None

    def uses_real_llm(self) -> bool:
        return self.config.llm_provider != "local"

    def backend_summary(self) -> dict[str, str]:
        return {
            "llm_provider": self.config.llm_provider,
            "long_term_backend": self.long_term_backend,
            "semantic_backend": self.semantic_backend,
            "orchestration": "langgraph" if self.graph is not None else "python",
        }

    def _seed_semantic_store(self) -> None:
        domain_docs = load_domain_documents(self.data_dir / "domain_docs.json")
        if not domain_docs:
            domain_docs = seed_domain_documents(self.data_dir / "domain_docs.json")
        self.semantic.add_documents(domain_docs)

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve_memory", self._graph_retrieve_memory)
        graph.add_node("build_prompt", self._graph_build_prompt)
        graph.add_node("generate_reply", self._graph_generate_reply)
        graph.add_node("write_back", self._graph_write_back)
        graph.add_edge(START, "retrieve_memory")
        graph.add_edge("retrieve_memory", "build_prompt")
        graph.add_edge("build_prompt", "generate_reply")
        graph.add_edge("generate_reply", "write_back")
        graph.add_edge("write_back", END)
        return graph.compile()

    def _render_memory_sections(self, user_id: str, query: str) -> tuple[str, list[dict[str, object]], str]:
        routed = self.router.retrieve(user_id=user_id, query=query, limit=5)
        long_term_hits = [hit for hit in routed.hits if hit.source == "long_term"]
        episodic_hits = [hit for hit in routed.hits if hit.source == "episodic"]
        semantic_hits = [hit for hit in routed.hits if hit.source == "semantic"]

        long_term_block = self.context_manager.format_hits(long_term_hits, "Long-term facts")
        episodic_block = self.context_manager.format_hits(episodic_hits, "Episodic memory")
        semantic_block = self.context_manager.format_hits(semantic_hits, "Semantic knowledge")
        return (
            routed.intent,
            [hit.to_dict() for hit in routed.hits],
            "\n\n".join(block for block in [long_term_block, episodic_block, semantic_block] if block),
        )

    def _graph_retrieve_memory(self, state: AgentState) -> dict[str, Any]:
        self.short_term.add("user", state["message"])
        intent, hits, retrieved_text = self._render_memory_sections(state["user_id"], state["message"])
        return {
            "intent": intent,
            "hits": hits,
            "retrieved_text": retrieved_text,
        }

    def _graph_build_prompt(self, state: AgentState) -> dict[str, Any]:
        hits = state.get("hits", [])
        context = self.context_manager.build_prompt(
            system_policy=state["system_policy"],
            short_term=self.short_term.render(),
            long_term="\n".join(item["content"] for item in hits if item["source"] == "long_term"),
            episodic="\n".join(item["content"] for item in hits if item["source"] == "episodic"),
            semantic="\n".join(item["content"] for item in hits if item["source"] == "semantic"),
        )
        prompt = "\n\n".join(
            block
            for block in [
                context.prompt,
                f"## Retrieved memory\n{state['retrieved_text']}" if state.get("retrieved_text") else "",
                f"## User\n{state['message']}",
            ]
            if block
        )
        return {"context": context, "prompt": prompt}

    def _graph_generate_reply(self, state: AgentState) -> dict[str, Any]:
        hits = state.get("hits", [])
        if self.llm is not None:
            reply = self.llm(state["prompt"])
        elif self.openai_client is not None:
            reply = self._openai_reply(system_policy=state["system_policy"], prompt=state["prompt"])
        else:
            reply = self._fallback_reply(intent=state["intent"], message=state["message"], hits=hits)
        self.short_term.add("assistant", reply)
        return {"reply": reply}

    def _graph_write_back(self, state: AgentState) -> dict[str, Any]:
        self._write_back(
            user_id=state["user_id"],
            message=state["message"],
            reply=state["reply"],
            hits=state.get("hits", []),
        )
        return {}

    def respond(self, user_id: str, session_id: str, message: str, system_policy: str | None = None) -> AgentTurnResult:
        system_policy = system_policy or (
            "You are a multi-memory assistant. Prioritize recency, preserve user preferences, "
            "and explain answers with relevant retrievals."
        )
        initial_state: AgentState = {
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
            "system_policy": system_policy,
        }
        if self.graph is not None:
            result = self.graph.invoke(initial_state)
        else:
            result = {}
            result.update(initial_state)
            result.update(self._graph_retrieve_memory(result))
            result.update(self._graph_build_prompt(result))
            result.update(self._graph_generate_reply(result))
            self._graph_write_back(result)
        return AgentTurnResult(
            reply=result["reply"],
            prompt=result["prompt"],
            intent=result["intent"],
            memory_hits=result.get("hits", []),
            token_count=estimate_tokens(result["prompt"]),
            context=result.get("context"),
        )

    def _fallback_reply(self, intent: str, message: str, hits: list[dict[str, object]]) -> str:
        if not hits:
            return (
                f"[{intent}] I do not have a relevant memory hit yet. "
                f"Captured your request: {message}"
            )
        summary = "; ".join(str(hit["content"]) for hit in hits[:3])
        return f"[{intent}] I found relevant memory: {summary}"

    def _openai_reply(self, system_policy: str, prompt: str) -> str:
        if self.openai_client is None:
            raise RuntimeError("OpenAI client is not configured.")
        try:
            response = self.openai_client.generate(
                instructions=system_policy,
                user_input=prompt,
            )
        except OpenAIClientError as exc:
            return f"[openai-error] {exc}"
        return response.text

    def _write_back(self, user_id: str, message: str, reply: str, hits: list[dict[str, object]]) -> None:
        for namespace, key, value, ttl_days in extract_facts_from_message(message):
            self.long_term.add_fact(
                user_id=user_id,
                key=key,
                value=value,
                namespace=namespace,
                ttl_days=ttl_days,
            )

        reflection = "memory hit" if hits else "no hit"
        self.episodic.append(
            EpisodeRecord(
                task=message,
                trajectory=[message, reply],
                outcome="responded",
                reflection=reflection,
                user_id=user_id,
                tags=[str(hit["source"]) for hit in hits[:3]],
            )
        )


def create_default_agent(
    data_dir: Path | str = "data",
    llm: Callable[[str], str] | None = None,
    config: AppConfig | None = None,
) -> MultiMemoryAgent:
    return MultiMemoryAgent(data_dir=data_dir, llm=llm, config=config)
