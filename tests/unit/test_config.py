"""Unit tests for alkaid.config."""

import pytest
from pydantic import ValidationError

from alkaid.config import Settings, chat_model_kwargs


def test_settings_reads_env_prefix(monkeypatch):
    monkeypatch.setenv("ALKAI_MODEL", "probe-1")
    monkeypatch.setenv("ALKAI_BASE_URL", "http://localhost:9/v1")
    s = Settings()
    assert s.model == "probe-1"
    assert s.base_url == "http://localhost:9/v1"


def test_chat_model_kwargs_forces_completions_api(monkeypatch):
    """The OpenAI Responses API must never be silently selected (see config.chat_model_kwargs)."""
    monkeypatch.setenv("ALKAI_MODEL", "probe-2")
    monkeypatch.setenv("ALKAI_API_KEY", "sk-test")
    monkeypatch.setenv("ALKAI_BASE_URL", "http://localhost:9/v1")
    monkeypatch.setenv("ALKAI_EXTRA_BODY_JSON", '{"thinking": {"type": "disabled"}}')
    kw = chat_model_kwargs(Settings())
    assert kw["use_responses_api"] is False
    assert kw["model"] == "probe-2"
    assert kw["api_key"] == "sk-test"
    assert kw["base_url"] == "http://localhost:9/v1"
    assert kw["extra_body"] == {"thinking": {"type": "disabled"}}


def test_chat_model_kwargs_without_extra_body(monkeypatch):
    """Real env vars beat .env (pydantic-settings precedence); empty string disables."""
    monkeypatch.setenv("ALKAI_EXTRA_BODY_JSON", "")
    kw = chat_model_kwargs(Settings())
    assert "extra_body" not in kw


def test_malformed_extra_body_json_fails_at_load(monkeypatch):
    """Malformed ALKAI_EXTRA_BODY_JSON must fail in Settings with the field named."""
    monkeypatch.setenv("ALKAI_EXTRA_BODY_JSON", '{"thinking": }')
    with pytest.raises(ValidationError) as exc_info:
        Settings()
    text = str(exc_info.value)
    assert "extra_body_json" in text
    assert "not valid JSON" in text
