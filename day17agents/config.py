from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> Path | None:
    env_path = Path(path)
    if not env_path.exists():
        return None

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
    return env_path


@dataclass(slots=True)
class AppConfig:
    data_dir: str = "data"
    llm_provider: str = "local"
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    long_term_backend: str = "auto"
    semantic_backend: str = "auto"
    redis_url: str = ""
    chroma_path: str = "data/chroma"
    use_langgraph: bool = True

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            data_dir=os.getenv("DATA_DIR", "data"),
            llm_provider=os.getenv("LLM_PROVIDER", "local").strip().lower() or "local",
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini",
            long_term_backend=os.getenv("LONG_TERM_BACKEND", "auto").strip().lower() or "auto",
            semantic_backend=os.getenv("SEMANTIC_BACKEND", "auto").strip().lower() or "auto",
            redis_url=os.getenv("REDIS_URL", "").strip(),
            chroma_path=os.getenv("CHROMA_PATH", "data/chroma").strip() or "data/chroma",
            use_langgraph=os.getenv("USE_LANGGRAPH", "true").strip().lower() not in {"0", "false", "no"},
        )

    def validate(self) -> list[str]:
        missing: list[str] = []
        if self.llm_provider == "openai" and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        if self.long_term_backend == "redis" and not self.redis_url:
            missing.append("REDIS_URL")
        return missing


def format_missing_config(missing: list[str], provider: str) -> str:
    keys = ", ".join(missing)
    return (
        f"Missing required configuration for provider '{provider}': {keys}. "
        f"Fill them in .env or your shell environment and run again."
    )
