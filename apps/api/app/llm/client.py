"""Provider-agnostic structured-output LLM client (docs/07 §1).

- Every call names a prompt file and a Pydantic output schema; the response is validated.
- Responses are cached on disk keyed by (provider, model, prompt version, rendered input) so
  dev runs and evals are reproducible and cheap.
- Adapters: Anthropic and Google (Gemini). One key is enough: a tier whose provider has no key
  uses the other provider. Any provider failure raises LLMUnavailable; callers then fall back to
  templates or to asking the student.
- Note: current Claude models reject sampling parameters (temperature), so "temperature 0 for
  eval" is replaced by the response cache for determinism. Recorded in versions.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, TypeVar

import langsmith
import structlog
from pydantic import BaseModel

from app.config import REPO_ROOT
from app.llm.prompts import load_prompt

log = structlog.get_logger()
T = TypeVar("T", bound=BaseModel)

TIMEOUT_S = 30.0  # then the template text is used; a student is waiting
DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "google": "gemini-3.5-flash-lite"}
# Gemini limits each model separately, so a second one answers when the first is out of quota
# (429) or overloaded (503).
GOOGLE_FALLBACK_MODEL = "gemini-3.1-flash-lite"
KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}

CACHE_DIR = Path(os.environ.get("CIRCUITSIGHT_LLM_CACHE", REPO_ROOT / ".cache" / "llm"))


class LLMUnavailable(RuntimeError):
    """No provider/key configured, or the provider failed after retries."""


class LLMBackend(Protocol):
    name: str
    model: str

    def complete_json(
        self, prompt: str, schema: dict[str, Any], images: list[bytes] | None = None
    ) -> str: ...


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
            for k, v in node.items():
                if k in ("properties", "$defs"):  # names chosen by us, e.g. a field called "title"
                    for sub in v.values():
                        fix(sub)
                else:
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
        self._client = anthropic.Anthropic(timeout=TIMEOUT_S)
        self.model = model

    def complete_json(
        self, prompt: str, schema: dict[str, Any], images: list[bytes] | None = None
    ) -> str:
        a = self._anthropic
        content: Any = prompt
        if images:  # PNG crops of single symbols/labels only (never full photos: docs/16)
            content = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.standard_b64encode(img).decode("ascii"),
                    },
                }
                for img in images
            ] + [{"type": "text", "text": prompt}]
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=16000,
                messages=[{"role": "user", "content": content}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except a.RateLimitError as exc:
            raise LLMUnavailable("rate limited") from exc
        except a.APIStatusError as exc:
            raise LLMUnavailable(f"API error {exc.status_code}") from exc
        except a.APIConnectionError as exc:
            raise LLMUnavailable("connection error") from exc
        except TypeError as exc:  # the SDK raises this when it finds no credentials
            raise LLMUnavailable("no Anthropic credentials") from exc
        if resp.stop_reason == "refusal":
            raise LLMUnavailable("model declined")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            raise LLMUnavailable("no text block in response")
        return str(text)


class GoogleBackend:
    name = "google"
    fallback: str | None = None
    used_fallback = False  # such a reply is not cached under the main model's name

    def __init__(self, model: str, fallback: str | None = None) -> None:
        self.fallback = fallback
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as exc:  # optional dependency group "llm"
            raise LLMUnavailable("google-genai not installed (uv sync --extra llm)") from exc
        self._errors, self._types = errors, types
        self._client = genai.Client(
            api_key=_key("google"), http_options=types.HttpOptions(timeout=int(TIMEOUT_S * 1000))
        )
        self.model = model

    def complete_json(
        self, prompt: str, schema: dict[str, Any], images: list[bytes] | None = None
    ) -> str:
        import httpx

        t = self._types
        contents: list[Any] = [
            t.Part.from_bytes(data=img, mime_type="image/png") for img in images or []
        ]
        contents.append(prompt)
        config = t.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_json_schema=schema
        )

        def ask(model: str) -> Any:
            return self._client.models.generate_content(
                model=model, contents=contents, config=config
            )

        self.used_fallback = False
        try:
            try:
                resp = ask(self.model)
            except self._errors.APIError as exc:
                if exc.code not in (429, 503) or not self.fallback:
                    raise
                log.info("llm_fallback_model", model=self.fallback)
                resp, self.used_fallback = ask(self.fallback), True
        except self._errors.APIError as exc:
            raise LLMUnavailable(f"API error {exc.code}") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailable("connection error") from exc
        if not resp.text:  # blocked or empty
            raise LLMUnavailable("no text in response")
        return str(resp.text)


class LLMClient:
    def __init__(self, backend: LLMBackend, use_cache: bool = True) -> None:
        self.backend = backend
        # "off" in production: cached replies would outlive the 30-day retention
        self.use_cache = use_cache and str(CACHE_DIR) != "off"
        self.calls = 0

    def complete(
        self,
        prompt_id: str,
        variables: dict[str, Any],
        out: type[T],
        images: list[bytes] | None = None,
    ) -> T:
        prompt = load_prompt(prompt_id)
        rendered = prompt.render(**variables)
        schema = strict_schema(out)
        image_hashes = [hashlib.sha256(img).hexdigest() for img in images or []]
        key_parts: list[Any] = [
            self.backend.name,
            self.backend.model,
            prompt.id,
            prompt.version,
            rendered,
        ]
        if image_hashes:
            key_parts.append(image_hashes)
        key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            return out.model_validate_json(path.read_text(encoding="utf-8"))
        self.calls += 1
        # sent only when LANGSMITH_TRACING is set; images appear as hashes, never as bytes
        with langsmith.trace(
            name=prompt.id,
            run_type="llm",
            inputs={"prompt": rendered, "image_sha256": image_hashes},
            metadata={"prompt_version": prompt.version, "model": self.backend.model},
        ) as run:
            text = (
                self.backend.complete_json(rendered, schema, images=images)
                if images
                else self.backend.complete_json(rendered, schema)
            )
            run.end(outputs={"text": text})
        result = out.model_validate_json(text)
        if self.use_cache and not getattr(self.backend, "used_fallback", False):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result.model_dump_json(), encoding="utf-8")
        return result

    @property
    def version(self) -> str:
        return f"{self.backend.name}:{self.backend.model}"


def _key(provider: str) -> str | None:
    return next((os.environ[v] for v in KEY_VARS[provider] if os.environ.get(v)), None)


def _choose(tier: str) -> tuple[str, str] | None:
    """(provider, model) for a tier: the configured one, else whichever provider has a key."""
    provider = os.environ.get(f"LLM_PROVIDER_{tier}", "").strip().lower()
    model = os.environ.get(f"LLM_MODEL_{tier}", "").strip()
    if provider in KEY_VARS and _key(provider):
        return provider, model or DEFAULT_MODEL[provider]
    other = next((p for p in KEY_VARS if _key(p)), None)
    # LLM_MODEL_* names a model of the configured provider, so it does not apply to another one
    return (other, DEFAULT_MODEL[other]) if other else None


def get_client(tier: str = "strong") -> LLMClient | None:
    """Return a configured client, or None when no provider has a key (templates then)."""
    choice = _choose(tier.upper())
    if choice is None:
        return None
    provider, model = choice
    try:
        if provider == "anthropic":
            return LLMClient(AnthropicBackend(model))
        # a model chosen in LLM_MODEL_* is used as asked, with no stand-in
        default = model == DEFAULT_MODEL["google"]
        return LLMClient(GoogleBackend(model, GOOGLE_FALLBACK_MODEL if default else None))
    except LLMUnavailable as exc:
        log.warning("llm_unavailable", provider=provider, reason=str(exc))
        return None
