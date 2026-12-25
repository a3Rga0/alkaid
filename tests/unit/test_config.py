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


def test_chat_model_kwargs_injects_max_tokens(monkeypatch):
    """A configured output cap rides the constructor kwargs as max_tokens;
    unset leaves the key absent and the completions-API forcing intact."""
    monkeypatch.setenv("ALKAI_MODEL", "probe-3")
    kw = chat_model_kwargs(Settings(max_output_tokens=4_096))
    assert kw["max_tokens"] == 4_096
    assert kw["use_responses_api"] is False

    plain = chat_model_kwargs(Settings())
    assert "max_tokens" not in plain
    assert plain["use_responses_api"] is False


def test_chat_model_kwargs_skips_injection_when_extra_body_sets_max_tokens(monkeypatch):
    """An explicit provider param wins over the derived knob: the injection
    is skipped rather than producing a double-write (the profile API
    rejects the combination; this covers env-only configurations)."""
    monkeypatch.setenv("ALKAI_MODEL", "probe-4")
    kw = chat_model_kwargs(Settings(
        max_output_tokens=4_096,
        extra_body_json='{"max_tokens": 999}',
    ))
    assert "max_tokens" not in kw
    assert kw["extra_body"] == {"max_tokens": 999}


def test_settings_reads_context_limits_from_env(monkeypatch):
    """The context fields follow the ALKAI_ prefix like every setting, so
    the CLI path inherits them without extra plumbing."""
    monkeypatch.setenv("ALKAI_CONTEXT_WINDOW", "1048576")
    monkeypatch.setenv("ALKAI_MAX_OUTPUT_TOKENS", "8192")
    monkeypatch.setenv("ALKAI_COMPACTION_RATIO", "0.8")
    monkeypatch.setenv("ALKAI_MAX_TOOL_ROUNDS", "40")
    s = Settings()
    assert s.context_window == 1_048_576
    assert s.max_output_tokens == 8_192
    assert s.compaction_ratio == 0.8
    assert s.max_tool_rounds == 40


def test_bocha_api_key_reads_both_env_spellings(monkeypatch):
    """The search key answers to BOCHA_API_KEY and the prefixed
    ALKAI_BOCHA_API_KEY (and direct construction), defaulting to empty."""
    monkeypatch.delenv("BOCHA_API_KEY", raising=False)
    monkeypatch.delenv("ALKAI_BOCHA_API_KEY", raising=False)
    assert Settings(bocha_api_key="direct-init").bocha_api_key.get_secret_value() == "direct-init"

    monkeypatch.setenv("BOCHA_API_KEY", "dummy-bocha-key")
    assert Settings().bocha_api_key.get_secret_value() == "dummy-bocha-key"

    monkeypatch.delenv("BOCHA_API_KEY")
    monkeypatch.setenv("ALKAI_BOCHA_API_KEY", "dummy-prefixed-key")
    assert Settings().bocha_api_key.get_secret_value() == "dummy-prefixed-key"

    monkeypatch.delenv("ALKAI_BOCHA_API_KEY")
    assert Settings().bocha_api_key.get_secret_value() == ""
