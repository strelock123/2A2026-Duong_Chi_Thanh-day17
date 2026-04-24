from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import create_default_agent
from .benchmark import run_benchmark
from .config import AppConfig, format_missing_config, load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="day17agents", description="Lab 17 multi-memory agent scaffold")
    parser.add_argument("--env-file", default=".env", help="Path to .env file")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run a short memory demo")
    demo.add_argument("--message", default="I like Python and I was confused about async before.")
    demo.add_argument("--llm-provider", choices=["local", "openai"], default=None)
    demo.add_argument("--long-term-backend", choices=["auto", "json", "redis"], default=None)
    demo.add_argument("--semantic-backend", choices=["auto", "json", "chroma"], default=None)
    demo.add_argument("--show-provider", action="store_true", help="Print the active LLM provider before the reply")

    bench = subparsers.add_parser("benchmark", help="Run the 10-case benchmark")
    bench.add_argument("--data-dir", default="data")
    bench.add_argument("--report", default="reports/benchmark_report.md")
    bench.add_argument("--json", default="reports/benchmark_report.json")
    bench.add_argument("--llm-provider", choices=["local", "openai"], default=None)
    bench.add_argument("--long-term-backend", choices=["auto", "json", "redis"], default=None)
    bench.add_argument("--semantic-backend", choices=["auto", "json", "chroma"], default=None)

    seed = subparsers.add_parser("seed-docs", help="Create the default semantic documents")
    seed.add_argument("--data-dir", default="data")

    check = subparsers.add_parser("check-config", help="Show which real-service settings are still missing")
    check.add_argument("--llm-provider", choices=["local", "openai"], default=None)
    check.add_argument("--long-term-backend", choices=["auto", "json", "redis"], default=None)
    check.add_argument("--semantic-backend", choices=["auto", "json", "chroma"], default=None)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    load_dotenv(args.env_file)
    config = AppConfig.from_env()
    if getattr(args, "llm_provider", None):
        config.llm_provider = args.llm_provider
    if getattr(args, "long_term_backend", None):
        config.long_term_backend = args.long_term_backend
    if getattr(args, "semantic_backend", None):
        config.semantic_backend = args.semantic_backend
    if getattr(args, "data_dir", None):
        config.data_dir = args.data_dir

    if args.command == "check-config":
        missing = config.validate()
        payload = {
            "env_file": args.env_file,
            "llm_provider": config.llm_provider,
            "long_term_backend": config.long_term_backend,
            "semantic_backend": config.semantic_backend,
            "use_langgraph": config.use_langgraph,
            "missing": missing,
            "needs_real_api_key": "OPENAI_API_KEY" in missing or config.llm_provider == "openai",
            "redis_configured": bool(config.redis_url),
            "chroma_path": config.chroma_path,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if missing:
            print(format_missing_config(missing, config.llm_provider))
            return 1
        return 0

    if args.command == "demo":
        missing = config.validate()
        if missing:
            parser.error(format_missing_config(missing, config.llm_provider))
        agent = create_default_agent(data_dir=config.data_dir, config=config)
        if args.show_provider:
            print(f"provider={config.llm_provider} model={config.openai_model}")
            print(json.dumps(agent.backend_summary(), ensure_ascii=False))
        result = agent.respond(user_id="demo-user", session_id="demo-session", message=args.message)
        print(result.reply)
        print("\n--- prompt ---\n")
        print(result.prompt)
        return 0

    if args.command == "benchmark":
        missing = config.validate()
        if missing:
            parser.error(format_missing_config(missing, config.llm_provider))
        summary = run_benchmark(data_dir=config.data_dir, report_path=args.report, json_path=args.json, config=config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "seed-docs":
        from .memory import seed_domain_documents

        data_dir = Path(args.data_dir)
        path = data_dir / "domain_docs.json"
        docs = seed_domain_documents(path)
        print(f"Seeded {len(docs)} domain documents at {path}")
        return 0

    parser.error("unknown command")
    return 1
