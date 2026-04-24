from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from .config import AppConfig


class OpenAIClientError(RuntimeError):
    pass


@dataclass(slots=True)
class OpenAIResponse:
    text: str
    response_id: str = ""
    usage: dict[str, Any] | None = None


class OpenAIResponsesClient:
    def __init__(self, config: AppConfig, timeout_seconds: int = 60) -> None:
        self.config = config
        self.timeout_seconds = timeout_seconds

    def generate(self, instructions: str, user_input: str) -> OpenAIResponse:
        payload = {
            "model": self.config.openai_model,
            "instructions": instructions,
            "input": [
                {
                    "role": "user",
                    "content": user_input,
                }
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url="https://api.openai.com/v1/responses",
            data=body,
            headers={
                "Authorization": f"Bearer {self.config.openai_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OpenAIClientError(f"OpenAI API HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise OpenAIClientError(f"OpenAI API request failed: {exc.reason}") from exc

        data = json.loads(raw)
        text = self._extract_text(data)
        return OpenAIResponse(
            text=text,
            response_id=str(data.get("id", "")),
            usage=data.get("usage"),
        )

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        output_text = data.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        collected: list[str] = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    text = content.get("text", "")
                    if text:
                        collected.append(text)
        if collected:
            return "\n".join(collected).strip()
        raise OpenAIClientError("OpenAI API response did not include text output.")
