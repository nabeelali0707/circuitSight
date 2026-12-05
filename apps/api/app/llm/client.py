"""Provider-agnostic structured-output LLM client (docs/07 §1).

- Every call names a prompt file and a Pydantic output schema; the response is validated.
- Responses are cached on disk keyed by (provider, model, prompt version, rendered input) so
  dev runs and evals are reproducible and cheap.
- Adapters: Anthropic is implemented. Google/OpenAI adapters are left for when keys are
  available (docs/20 Q1); selecting them raises LLMUnavailable rather than guessing an API.
- Note: current Claude models reject sampling parameters (temperature), so "temperature 0 for
  eval" is replaced by the response cache for determinism. Recorded in versions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from app.config import REPO_ROOT
from app.llm.prompts import load_prompt

T = TypeVar("T", bound=BaseModel)

CACHE_DIR = Path(os.environ.get("CIRCUITSIGHT_LLM_CACHE", REPO_ROOT / ".cache" / "llm"))


class LLMUnavailable(RuntimeError):
    """No provider/key configured, or the provider failed after retries."""


class LLMBackend(Protocol):
    name: str
    model: str

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> str: ...


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> strict JSON schema (all properties required, no extras)."""
    schema = model.model_json_schema()

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for k in ("title", "default"):
                node.pop(k, None)
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str) -> None:
        try:
            import anthropic
        except ImportError as exc:  # optional dependency group "llm"
            raise LLMUnavailable("anthropic SDK not installed (uv sync --extra llm)") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.model = model

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> str:
        a = self._anthropic
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=16000,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except a.RateLimitError as exc:
            raise LLMUnavailable("rate limited") from exc
        except a.APIStatusError as exc:
            raise LLMUnavailable(f"API error {exc.status_code}") from exc
        except a.APIConnectionError as exc:
            raise LLMUnavailable("connection error") from exc
        if resp.stop_reason == "refusal":
            raise LLMUnavailable("model declined")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            raise LLMUnavailable("no text block in response")
        return str(text)


class LLMClient:
    def __init__(self, backend: LLMBackend, use_cache: bool = True) -> None:
        self.backend = backend
        self.use_cache = use_cache
        self.calls = 0

    def complete(self, prompt_id: str, variables: dict[str, Any], out: type[T]) -> T:
        prompt = load_prompt(prompt_id)
        rendered = prompt.render(**variables)
        schema = strict_schema(out)
        key = hashlib.sha256(
            json.dumps(
                [self.backend.name, self.backend.model, prompt.id, prompt.version, rendered],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            return out.model_validate_json(path.read_text(encoding="utf-8"))
        self.calls += 1
        text = self.backend.complete_json(rendered, schema)
        result = out.model_validate_json(text)
        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result.model_dump_json(), encoding="utf-8")
        return result

    @property
    def version(self) -> str:
        return f"{self.backend.name}:{self.backend.model}"


def get_client(tier: str = "strong") -> LLMClient | None:
    """Return a configured client, or None when no provider is configured (templates then)."""
    provider = os.environ.get(f"LLM_PROVIDER_{tier.upper()}", "")
    model = os.environ.get(f"LLM_MODEL_{tier.upper()}", "")
    if not provider:
        return None
    if provider == "anthropic":
        try:
            return LLMClient(AnthropicBackend(model or "claude-opus-5-5"))
        except LLMUnavailable:
            return None
    return None  # google/openai adapters: not implemented yet
