"""Provider choice and the Gemini adapter, without network or real keys."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.llm import client as mod

ALL = [v for vs in mod.KEY_VARS.values() for v in vs] + [
    f"LLM_{k}_{t}" for k in ("PROVIDER", "MODEL") for t in ("FAST", "STRONG")
]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for v in ALL:
        monkeypatch.delenv(v, raising=False)


def test_no_key_means_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mod.get_client("fast") is None
    monkeypatch.setenv("LLM_PROVIDER_FAST", "google")  # template copied, key left empty
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    assert mod.get_client("fast") is None


def test_one_key_serves_both_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("LLM_PROVIDER_STRONG", "anthropic")
    monkeypatch.setenv("LLM_MODEL_STRONG", "claude-x")
    monkeypatch.setenv("LLM_MODEL_FAST", "gemini-x")
    monkeypatch.setenv("LLM_PROVIDER_FAST", "google")
    assert mod._choose("STRONG") == ("google", mod.DEFAULT_MODEL["google"])
    assert mod._choose("FAST") == ("google", "gemini-x")


def test_google_backend_request_and_errors() -> None:
    pytest.importorskip("google.genai")
    from google.genai import errors, types

    seen = {}

    def generate_content(**kw):
        seen.update(kw)
        return SimpleNamespace(text='{"a": 1}')

    b = object.__new__(mod.GoogleBackend)
    b.model, b._types, b._errors = "m", types, errors
    b._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert b.complete_json("hi", {"type": "object"}, images=[b"png"]) == '{"a": 1}'
    assert seen["contents"][0].inline_data.mime_type == "image/png" and seen["contents"][1] == "hi"
    assert seen["config"].response_mime_type == "application/json"

    def fail(**kw):
        raise errors.APIError(429, {"error": {"message": "quota"}})

    b._client.models.generate_content = fail
    with pytest.raises(mod.LLMUnavailable, match="429"):
        b.complete_json("hi", {})


def test_google_uses_the_second_model_only_when_out_of_quota() -> None:
    pytest.importorskip("google.genai")
    from google.genai import errors, types

    asked: list[str] = []
    code = 429

    def generate_content(model: str, **kw):
        asked.append(model)
        if model == "m":
            raise errors.APIError(code, {"error": {"message": "no"}})
        return SimpleNamespace(text="{}")

    b = object.__new__(mod.GoogleBackend)
    b.model, b.fallback, b._types, b._errors = "m", "m2", types, errors
    b._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert b.complete_json("hi", {}) == "{}" and asked == ["m", "m2"] and b.used_fallback

    code, asked[:] = 400, []
    with pytest.raises(mod.LLMUnavailable, match="400"):
        b.complete_json("hi", {})
    assert asked == ["m"] and not b.used_fallback
