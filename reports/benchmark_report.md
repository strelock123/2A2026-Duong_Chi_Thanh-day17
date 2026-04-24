# Lab 17 Benchmark Report

## Summary
- Provider: openai
- Model: gpt-5.4-mini
- Long-term backend: redis
- Semantic backend: chroma
- Orchestration: langgraph
| Variant | Avg relevance | Avg hit rate | Avg prompt tokens | Avg reply tokens | Pass rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Memory agent | 1.0 | 1.0 | 1403.3 | 218.9 | 1.0 |
| Baseline | 0.4 | 0.0 | 13.0 | 15.7 | 0.4 |

## Case Details
| Case | Category | Intent | Relevance | Hit rate | Prompt tokens | Reply tokens | Pass |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Preference capture | profile recall | long_term | 1.0 | 1.0 | 160 | 18 | Pass |
| Conflict update | conflict update | long_term | 1.0 | 1.0 | 235 | 14 | Pass |
| Async explanation | episodic recall | semantic | 1.0 | 1.0 | 622 | 406 | Pass |
| Debugging memory | episodic recall | episodic | 1.0 | 1.0 | 1003 | 60 | Pass |
| Semantic fact | semantic retrieval | semantic | 1.0 | 1.0 | 1490 | 324 | Pass |
| Redis TTL | semantic retrieval | semantic | 1.0 | 1.0 | 2009 | 240 | Pass |
| LangGraph routing | semantic retrieval | mixed | 1.0 | 1.0 | 2002 | 119 | Pass |
| Trim token budget | trim/token budget | mixed | 1.0 | 1.0 | 2318 | 210 | Pass |
| Reflection reuse | episodic recall | episodic | 1.0 | 1.0 | 1968 | 91 | Pass |
| Mixed recall | mixed retrieval | semantic | 1.0 | 1.0 | 2226 | 707 | Pass |

## Baseline Details
| Case | Category | Relevance | Prompt tokens | Reply tokens | Pass |
| --- | --- | ---: | ---: | ---: | --- |
| Preference capture | profile recall | 0.0 | 12 | 15 | Fail |
| Conflict update | conflict update | 0.0 | 12 | 15 | Fail |
| Async explanation | episodic recall | 1.0 | 11 | 13 | Pass |
| Debugging memory | episodic recall | 1.0 | 12 | 15 | Pass |
| Semantic fact | semantic retrieval | 1.0 | 14 | 17 | Pass |
| Redis TTL | semantic retrieval | 0.0 | 12 | 14 | Fail |
| LangGraph routing | semantic retrieval | 0.0 | 11 | 13 | Fail |
| Trim token budget | trim/token budget | 0.0 | 18 | 21 | Fail |
| Reflection reuse | episodic recall | 1.0 | 14 | 17 | Pass |
| Mixed recall | mixed retrieval | 0.0 | 14 | 17 | Fail |
