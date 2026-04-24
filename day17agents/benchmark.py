from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import MultiMemoryAgent, create_default_agent
from .config import AppConfig
from .memory import estimate_tokens


@dataclass(slots=True)
class BenchmarkCase:
    name: str
    session_id: str
    messages: list[str]
    category: str
    expected_intent: str
    expected_keyword: str
    max_prompt_tokens: int | None = None
    expected_with_memory: str = ""
    expected_without_memory: str = ""


@dataclass(slots=True)
class BenchmarkResult:
    case_name: str
    category: str
    intent: str
    relevance: float
    memory_hit_rate: float
    prompt_tokens: int
    reply_tokens: int
    expected_keyword_found: bool
    used_memory: bool
    pass_case: bool


def default_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(
            name="Preference capture",
            session_id="s1",
            messages=["I like Python, not Java.", "Please remember that for later.", "What language should I use for this lab?"],
            category="profile recall",
            expected_intent="long_term",
            expected_keyword="python",
            expected_with_memory="Python",
            expected_without_memory="No stable preference recall",
        ),
        BenchmarkCase(
            name="Conflict update",
            session_id="s2",
            messages=[
                "I am allergic to cow milk.",
                "Actually, correction: I am allergic to soy, not cow milk.",
                "What allergy should you remember for me?",
            ],
            category="conflict update",
            expected_intent="long_term",
            expected_keyword="soy",
            expected_with_memory="soy",
            expected_without_memory="Stale or missing allergy fact",
        ),
        BenchmarkCase(
            name="Async explanation",
            session_id="s3",
            messages=["I was confused about async and await last time.", "I tried a simple explanation and it worked.", "Can you explain async again for me?"],
            category="episodic recall",
            expected_intent="episodic",
            expected_keyword="async",
            expected_with_memory="Recall prior async confusion",
            expected_without_memory="No prior experience recall",
        ),
        BenchmarkCase(
            name="Debugging memory",
            session_id="s4",
            messages=["The API failed yesterday.", "I tried logging and retrying.", "What did I try before when the API failed?"],
            category="episodic recall",
            expected_intent="episodic",
            expected_keyword="api",
            expected_with_memory="Recall previous debug attempt",
            expected_without_memory="No previous trajectory",
        ),
        BenchmarkCase(
            name="Semantic fact",
            session_id="s5",
            messages=["What is cosine similarity?", "How is it used in semantic retrieval?", "Explain cosine similarity in semantic retrieval."],
            category="semantic retrieval",
            expected_intent="semantic",
            expected_keyword="cosine",
            expected_with_memory="Relevant semantic chunk",
            expected_without_memory="Generic answer only",
        ),
        BenchmarkCase(
            name="Redis TTL",
            session_id="s6",
            messages=["I want preference data to expire after 90 days.", "How should I store preferences with TTL?", "What should I do for preference expiry?"],
            category="semantic retrieval",
            expected_intent="semantic",
            expected_keyword="ttl",
            expected_with_memory="Redis TTL guidance",
            expected_without_memory="No targeted TTL guidance",
        ),
        BenchmarkCase(
            name="LangGraph routing",
            session_id="s7",
            messages=["How does memory routing work in LangGraph?", "Which memory should store preferences?", "Route my query to the right memory."],
            category="semantic retrieval",
            expected_intent="semantic",
            expected_keyword="langgraph",
            expected_with_memory="LangGraph routing explanation",
            expected_without_memory="No routed memory explanation",
        ),
        BenchmarkCase(
            name="Trim token budget",
            session_id="s8",
            messages=[
                "Please keep the system policy and recent memory even when context is crowded.",
                "This filler paragraph is intentionally long " * 40,
                "What should be trimmed first when the context window is too long?",
            ],
            category="trim/token budget",
            expected_intent="mixed",
            expected_keyword="semantic",
            max_prompt_tokens=2400,
            expected_with_memory="Semantic memory trimmed first",
            expected_without_memory="No explicit trim policy",
        ),
        BenchmarkCase(
            name="Reflection reuse",
            session_id="s9",
            messages=["Debugging the parser took three attempts.", "I learned to inspect the API payload.", "What should I remember from the debugging episode?"],
            category="episodic recall",
            expected_intent="episodic",
            expected_keyword="debugging",
            expected_with_memory="Useful debugging lesson",
            expected_without_memory="No episode reflection",
        ),
        BenchmarkCase(
            name="Mixed recall",
            session_id="s10",
            messages=["I like Python and I work with Redis.", "Explain the docs and my preferences.", "Use my previous preferences and explain the docs."],
            category="mixed retrieval",
            expected_intent="mixed",
            expected_keyword="python",
            expected_with_memory="Profile plus semantic context",
            expected_without_memory="Only latest prompt",
        ),
    ]


def _baseline_reply(message: str) -> str:
    return f"[baseline] Echo: {message}"


def _score_case(
    reply: str,
    prompt: str,
    expected_keyword: str,
    used_memory: bool,
    max_prompt_tokens: int | None = None,
) -> tuple[float, float, bool]:
    lower = reply.lower() + "\n" + prompt.lower()
    relevance = 1.0 if expected_keyword.lower() in lower else 0.0
    hit_rate = 1.0 if used_memory else 0.0
    within_budget = True
    if max_prompt_tokens is not None:
        within_budget = estimate_tokens(prompt) <= max_prompt_tokens
    return relevance, hit_rate, within_budget


def run_benchmark(
    data_dir: Path | str = "data",
    report_path: Path | str = "reports/benchmark_report.md",
    json_path: Path | str = "reports/benchmark_report.json",
    agent: MultiMemoryAgent | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    config = config or AppConfig(data_dir=str(data_dir))
    agent = agent or create_default_agent(data_dir=data_dir, config=config)
    cases = default_cases()
    results: list[BenchmarkResult] = []
    baseline_results: list[BenchmarkResult] = []

    for case in cases:
        user_id = f"benchmark-user-{case.session_id}"
        for message in case.messages[:-1]:
            agent.respond(user_id=user_id, session_id=case.session_id, message=message)
        message = case.messages[-1]
        turn = agent.respond(user_id=user_id, session_id=case.session_id, message=message)
        relevance, hit_rate, within_budget = _score_case(
            turn.reply,
            turn.prompt,
            case.expected_keyword,
            bool(turn.memory_hits),
            case.max_prompt_tokens,
        )
        results.append(
            BenchmarkResult(
                case_name=case.name,
                category=case.category,
                intent=turn.intent,
                relevance=relevance,
                memory_hit_rate=hit_rate,
                prompt_tokens=estimate_tokens(turn.prompt),
                reply_tokens=estimate_tokens(turn.reply),
                expected_keyword_found=case.expected_keyword.lower() in (turn.reply + " " + turn.prompt).lower(),
                used_memory=bool(turn.memory_hits),
                pass_case=bool(relevance and within_budget),
            )
        )

        baseline_reply = _baseline_reply(message)
        baseline_prompt = f"User: {message}"
        base_relevance, base_hit_rate, base_within_budget = _score_case(
            baseline_reply,
            baseline_prompt,
            case.expected_keyword,
            False,
            case.max_prompt_tokens,
        )
        baseline_results.append(
            BenchmarkResult(
                case_name=case.name,
                category=case.category,
                intent="baseline",
                relevance=base_relevance,
                memory_hit_rate=base_hit_rate,
                prompt_tokens=estimate_tokens(baseline_prompt),
                reply_tokens=estimate_tokens(baseline_reply),
                expected_keyword_found=case.expected_keyword.lower() in baseline_reply.lower(),
                used_memory=False,
                pass_case=bool(base_relevance and base_within_budget),
            )
        )

    summary = _summarize(results, baseline_results)
    summary["provider"] = config.llm_provider
    summary["model"] = config.openai_model if config.llm_provider == "openai" else "local-fallback"
    summary["long_term_backend"] = agent.long_term_backend
    summary["semantic_backend"] = agent.semantic_backend
    summary["orchestration"] = "langgraph" if agent.graph is not None else "python"
    report_path = Path(report_path)
    json_path = Path(json_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(summary, results, baseline_results), encoding="utf-8")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _summarize(results: list[BenchmarkResult], baseline_results: list[BenchmarkResult]) -> dict[str, Any]:
    def avg(items: list[BenchmarkResult], field: str) -> float:
        values = [getattr(item, field) for item in items]
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "memory_agent": {
            "avg_relevance": avg(results, "relevance"),
            "avg_hit_rate": avg(results, "memory_hit_rate"),
            "avg_prompt_tokens": avg(results, "prompt_tokens"),
            "avg_reply_tokens": avg(results, "reply_tokens"),
            "pass_rate": avg(results, "pass_case"),
        },
        "baseline": {
            "avg_relevance": avg(baseline_results, "relevance"),
            "avg_hit_rate": avg(baseline_results, "memory_hit_rate"),
            "avg_prompt_tokens": avg(baseline_results, "prompt_tokens"),
            "avg_reply_tokens": avg(baseline_results, "reply_tokens"),
            "pass_rate": avg(baseline_results, "pass_case"),
        },
        "cases": len(results),
    }


def _render_report(summary: dict[str, Any], results: list[BenchmarkResult], baseline_results: list[BenchmarkResult]) -> str:
    lines = [
        "# Lab 17 Benchmark Report",
        "",
        "## Summary",
        f"- Provider: {summary['provider']}",
        f"- Model: {summary['model']}",
        f"- Long-term backend: {summary['long_term_backend']}",
        f"- Semantic backend: {summary['semantic_backend']}",
        f"- Orchestration: {summary['orchestration']}",
        "| Variant | Avg relevance | Avg hit rate | Avg prompt tokens | Avg reply tokens | Pass rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Memory agent | {summary['memory_agent']['avg_relevance']} | {summary['memory_agent']['avg_hit_rate']} | {summary['memory_agent']['avg_prompt_tokens']} | {summary['memory_agent']['avg_reply_tokens']} | {summary['memory_agent']['pass_rate']} |",
        f"| Baseline | {summary['baseline']['avg_relevance']} | {summary['baseline']['avg_hit_rate']} | {summary['baseline']['avg_prompt_tokens']} | {summary['baseline']['avg_reply_tokens']} | {summary['baseline']['pass_rate']} |",
        "",
        "## Case Details",
        "| Case | Category | Intent | Relevance | Hit rate | Prompt tokens | Reply tokens | Pass |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in results:
        lines.append(
            f"| {item.case_name} | {item.category} | {item.intent} | {item.relevance} | {item.memory_hit_rate} | {item.prompt_tokens} | {item.reply_tokens} | {'Pass' if item.pass_case else 'Fail'} |"
        )
    lines.extend(
        [
            "",
            "## Baseline Details",
            "| Case | Category | Relevance | Prompt tokens | Reply tokens | Pass |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for item in baseline_results:
        lines.append(
            f"| {item.case_name} | {item.category} | {item.relevance} | {item.prompt_tokens} | {item.reply_tokens} | {'Pass' if item.pass_case else 'Fail'} |"
        )
    return "\n".join(lines) + "\n"
