from __future__ import annotations

import pytest
from pydantic import ValidationError

from uncaps.config import ConfigError, Settings, is_real_secret


def test_is_real_secret_detects_placeholders() -> None:
    assert not is_real_secret("")
    assert not is_real_secret("   ")
    assert not is_real_secret("your_discord_bot_token_here")
    assert not is_real_secret("REPLACE_ME")
    assert not is_real_secret("<paste-key>")
    assert is_real_secret("sk-real-key-12345")
    assert is_real_secret("csk-abcdef123456")


def test_settings_parses_comma_separated_ids_and_order() -> None:
    settings = Settings(
        _env_file=None,
        allowed_guild_ids="111, 222,333",
        allowed_channel_ids="",
        discord_guild_id="",
        ai_provider_order="groq, gemini, groq, cerebras",
    )
    assert settings.allowed_guild_ids == frozenset({111, 222, 333})
    assert settings.allowed_channel_ids == frozenset()
    assert settings.discord_guild_id is None
    assert settings.ai_provider_order == ("groq", "gemini", "cerebras")


def test_settings_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_provider_order="cerebras,nonexistent")


def test_configured_providers_respects_order_and_skips_placeholders() -> None:
    settings = Settings(
        _env_file=None,
        cerebras_api_key="your_cerebras_api_key_here",
        gemini_api_key="AIza-real-gemini-key",
        groq_api_key="gsk_real_groq_key",
        openrouter_api_key="sk-or-real-key",
        openrouter_site_url="https://example.com",
        ai_provider_order="openrouter,groq,gemini,cerebras",
    )
    providers = settings.configured_providers()
    assert [p.name for p in providers] == ["openrouter", "groq", "gemini"]
    assert providers[0].extra_headers == {
        "HTTP-Referer": "https://example.com",
        "X-Title": "UnCaps",
    }


def test_custom_provider_works_without_real_key_for_ollama() -> None:
    settings = Settings(
        _env_file=None,
        discord_token="real-discord-token-123",
        custom_base_url="http://localhost:11434/v1/",
        custom_model="llama3.2",
        ai_provider_order="custom",
    )
    providers = settings.validate_runtime()
    assert len(providers) == 1
    assert providers[0].base_url == "http://localhost:11434/v1"
    assert providers[0].model == "llama3.2"
    assert providers[0].api_key.get_secret_value() == "not-required"


def test_validate_runtime_reports_missing_credentials() -> None:
    settings = Settings(
        _env_file=None,
        discord_token="your_discord_bot_token_here",
        cerebras_api_key="your_cerebras_api_key_here",
    )
    with pytest.raises(ConfigError) as exc_info:
        settings.validate_runtime()
    msg = str(exc_info.value)
    assert "DISCORD_TOKEN" in msg
    assert "No AI provider" in msg


def test_secret_values_excludes_placeholders() -> None:
    settings = Settings(
        _env_file=None,
        discord_token="discord-secret-xyz",
        gemini_api_key="your_gemini_api_key_here",
        groq_api_key="groq-secret-abc",
    )
    assert set(settings.secret_values()) == {"discord-secret-xyz", "groq-secret-abc"}


def test_resolved_stt_config_reuses_groq_and_supports_override() -> None:
    reused = Settings(_env_file=None, groq_api_key="gsk_real_key_12345")
    cfg = reused.resolved_stt_config()
    assert cfg is not None
    assert cfg[0] == "https://api.groq.com/openai/v1"
    assert cfg[2] == "whisper-large-v3-turbo"

    overridden = Settings(
        _env_file=None,
        groq_api_key="gsk_real_key_12345",
        stt_base_url="https://stt.example.com/v1/",
        stt_api_key="stt-key-999",
        stt_model="custom-whisper",
    )
    cfg2 = overridden.resolved_stt_config()
    assert cfg2 is not None
    assert cfg2[0] == "https://stt.example.com/v1"
    assert cfg2[2] == "custom-whisper"
