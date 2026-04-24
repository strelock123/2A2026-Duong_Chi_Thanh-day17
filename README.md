# 2A2026-Duong_Chi_Thanh-day17

Lab 17 scaffold for a multi-memory agent:

- Short-term memory: sliding window + summary
- Long-term memory: Redis backend with JSON fallback
- Episodic memory: JSONL trajectory log
- Semantic memory: Chroma persistent store with JSON fallback
- LangGraph orchestration for retrieval, prompt building, generation, and write-back
- Optional `.env` configuration with clear checks for real services

## Run

```powershell
python -m day17agents demo --message "What language should I use for this lab?"
python -m day17agents benchmark
python -m day17agents check-config
python -m day17agents demo --llm-provider openai --show-provider --message "What language should I use for this lab?"
python -m day17agents demo --show-provider --long-term-backend redis --semantic-backend chroma --message "Explain cosine similarity and use my preferences."
```

## .env

The repo now supports optional environment config through `.env`. Copy values from `.env.example` if you want to use real services later.

You do not need a real API key for the current local scaffold. Keep this:

```env
LLM_PROVIDER=local
```

You only need to fill a real key when you switch to:

- `LLM_PROVIDER=openai` -> must set `OPENAI_API_KEY`
- `LONG_TERM_BACKEND=redis` -> must set `REDIS_URL`
- `SEMANTIC_BACKEND=chroma` -> uses `CHROMA_PATH` and runs locally on disk

Suggested lab config:

```env
LLM_PROVIDER=openai
LONG_TERM_BACKEND=redis
SEMANTIC_BACKEND=chroma
USE_LANGGRAPH=true
REDIS_URL=redis://localhost:6379/0
CHROMA_PATH=data/chroma
```

When `LLM_PROVIDER=openai`, the CLI uses the official `POST /v1/responses` API shape with `instructions`, `input`, and the configured `OPENAI_MODEL`. This follows the OpenAI Responses API docs:

- https://platform.openai.com/docs/api-reference/responses/create
- https://platform.openai.com/docs/guides/text

If you are unsure whether a real key is required, run:

```powershell
python -m day17agents check-config
python -m day17agents check-config --llm-provider openai
python -m day17agents check-config --long-term-backend redis --semantic-backend chroma
```

## Project Layout

- `day17agents/agent.py`: orchestration for the memory stack
- `day17agents/config.py`: `.env` loader and config validation
- `day17agents/openai_client.py`: minimal OpenAI Responses API client
- `day17agents/memory.py`: storage backends and fact extraction
- `day17agents/router.py`: intent-based memory routing
- `day17agents/context.py`: prompt assembly and trimming
- `day17agents/benchmark.py`: 10-case benchmark and report writer
- `day17agents/agent.py`: LangGraph-based orchestration
- `data/domain_docs.json`: seeded semantic knowledge
- `reports/benchmark_report.md`: generated benchmark report

## Notes

- Redis falls back to JSON automatically if `REDIS_URL` is missing or unavailable in `auto` mode.
- Chroma persists locally under `CHROMA_PATH` and does not need an external server in this repo.
- The benchmark is a scaffold that measures retrieval quality and token usage from the assembled prompt, which is enough to validate the lab flow end to end.
- The CLI will now tell you exactly when a real API key is required instead of failing silently.

## Reflection

### Privacy and sensitive memory

- The most sensitive memory layer is long-term profile memory because it can contain stable personal facts such as allergies, preferences, or work habits.
- Episodic memory is also risky because trajectories may accidentally capture private task details or internal prompts if stored without filtering.
- In this lab scaffold, the safest default is to avoid storing direct PII unless the user explicitly opts in.

### Consent, TTL, and deletion

- Redis-backed long-term memory uses TTL so stale profile facts expire instead of accumulating forever.
- If a user requests deletion, the system must delete the profile fact from the long-term store and remove related episodic records from the JSONL log.
- Consent should be explicit before storing medical, financial, or identity-related data in long-term memory.

### Retrieval and failure risks

- Wrong semantic retrieval can inject irrelevant context and cause the model to answer confidently but incorrectly.
- Wrong profile retrieval is more dangerous because it can personalize an answer using stale or false facts.
- The current system reduces this risk by preferring recent corrections and replacing conflicting facts for the same profile slot, such as `allergy`.

### Current technical limitations

- Fact extraction is still regex-based, so it can miss nuanced corrections or complex phrasing.
- Token counting is estimated from character length, not model-native tokenization, so budget control is approximate.
- Chroma retrieval currently uses a lightweight local embedding function for reproducibility; it is useful for the lab but weaker than production embeddings.
- Episodic memory does not yet support selective deletion by record id, only file-level filtering logic if extended later.
