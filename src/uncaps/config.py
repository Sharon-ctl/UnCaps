"""Validated application configuration loaded from environment / .env."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

VALID_PROVIDERS: tuple[str, ...] = ("cerebras", "gemini", "groq", "openrouter", "custom")

DEFAULT_BASE_URLS: dict[str, str] = {
    "cerebras": "https://api.cerebras.ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

_PLACEHOLDER_MARKERS = (
    "your_",
    "replace_me",
    "changeme",
    "example",
    "insert_",
    "paste_",
)


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


def is_real_secret(value: SecretStr | str | None) -> bool:
    """Return True if value looks like a real credential rather than empty/placeholder."""
    if value is None:
        return False
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    cleaned = raw.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if lower.startswith("<") and lower.endswith(">"):
        return False
    return not any(lower.startswith(marker) for marker in _PLACEHOLDER_MARKERS)


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Resolved connection configuration for a single OpenAI-compatible AI provider."""

    name: str
    base_url: str
    api_key: SecretStr
    model: str
    extra_headers: dict[str, str]


class Settings(BaseSettings):
    """Runtime settings for UnCaps, loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Discord
    discord_token: SecretStr = Field(default=SecretStr(""))
    discord_guild_id: int | None = Field(default=None)
    allowed_guild_ids: Annotated[frozenset[int], NoDecode] = Field(default_factory=frozenset)
    allowed_channel_ids: Annotated[frozenset[int], NoDecode] = Field(default_factory=frozenset)
    allow_dms: bool = True

    # AI providers
    cerebras_api_key: SecretStr = Field(default=SecretStr(""))
    cerebras_model: str = "gpt-oss-120b"

    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_model: str = "gemini-3.5-flash-lite"

    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_model: str = "openai/gpt-oss-120b"

    openrouter_api_key: SecretStr = Field(default=SecretStr(""))
    openrouter_model: str = "openrouter/free"
    openrouter_site_url: str = ""
    openrouter_app_name: str = "UnCaps"

    custom_api_key: SecretStr = Field(default=SecretStr(""))
    custom_base_url: str = ""
    custom_model: str = ""

    ai_provider_order: Annotated[tuple[str, ...], NoDecode] = Field(
        default=("cerebras", "gemini", "groq", "openrouter", "custom")
    )

    # Generation
    system_prompt: str = (
        "You are UnCaps, a helpful, witty, and concise Discord chatbot. "
        "Keep answers clear, direct, and easy to read in chat unless the user asks for deep detail."
    )
    ai_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    ai_max_tokens: int = Field(default=1024, ge=64, le=8192)
    ai_timeout_seconds: float = Field(default=30.0, ge=5.0, le=180.0)
    ai_max_retries: int = Field(default=2, ge=0, le=5)
    provider_cooldown_seconds: float = Field(default=60.0, ge=5.0, le=3600.0)

    # Memory & safety limits
    memory_max_messages: int = Field(default=16, ge=0, le=100)
    memory_max_chars: int = Field(default=12000, ge=500, le=100000)
    memory_ttl_seconds: float = Field(default=1800.0, ge=60.0, le=86400.0)
    memory_max_conversations: int = Field(default=500, ge=10, le=10000)

    max_input_chars: int = Field(default=4000, ge=100, le=16000)
    user_rate_limit_max_requests: int = Field(default=6, ge=1, le=120)
    user_rate_limit_window_seconds: float = Field(default=60.0, ge=5.0, le=3600.0)
    max_concurrent_requests: int = Field(default=8, ge=1, le=64)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    @field_validator("discord_guild_id", mode="before")
    @classmethod
    def _empty_int_to_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("allowed_guild_ids", "allowed_channel_ids", mode="before")
    @classmethod
    def _parse_id_set(cls, value: object) -> frozenset[int]:
        if value is None:
            return frozenset()
        if isinstance(value, (set, frozenset, list, tuple)):
            return frozenset(int(item) for item in value)
        if isinstance(value, int):
            return frozenset({value})
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",") if part.strip()]
            return frozenset(int(part) for part in parts)
        raise ValueError(f"Expected comma-separated integer IDs, got {type(value).__name__}")

    @field_validator("ai_provider_order", mode="before")
    @classmethod
    def _parse_provider_order(cls, value: object) -> tuple[str, ...]:
        raw_items: list[str]
        if isinstance(value, (list, tuple)):
            raw_items = [str(v).strip().lower() for v in value if str(v).strip()]
        elif isinstance(value, str):
            raw_items = [part.strip().lower() for part in value.split(",") if part.strip()]
        else:
            raise ValueError("AI_PROVIDER_ORDER must be a comma-separated string")

        seen: set[str] = set()
        result: list[str] = []
        for name in raw_items:
            if name not in VALID_PROVIDERS:
                raise ValueError(
                    f"Unknown AI provider '{name}' in AI_PROVIDER_ORDER. "
                    f"Valid options: {', '.join(VALID_PROVIDERS)}"
                )
            if name not in seen:
                seen.add(name)
                result.append(name)
        if not result:
            raise ValueError("AI_PROVIDER_ORDER cannot be empty")
        return tuple(result)

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("log_format", mode="before")
    @classmethod
    def _lower_log_format(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    def configured_providers(self) -> list[ProviderConfig]:
        """Build the ordered list of usable AI providers from environment settings."""
        providers: list[ProviderConfig] = []
        for name in self.ai_provider_order:
            if name == "cerebras" and is_real_secret(self.cerebras_api_key):
                providers.append(
                    ProviderConfig(
                        name="cerebras",
                        base_url=DEFAULT_BASE_URLS["cerebras"],
                        api_key=self.cerebras_api_key,
                        model=self.cerebras_model.strip(),
                        extra_headers={},
                    )
                )
            elif name == "gemini" and is_real_secret(self.gemini_api_key):
                providers.append(
                    ProviderConfig(
                        name="gemini",
                        base_url=DEFAULT_BASE_URLS["gemini"],
                        api_key=self.gemini_api_key,
                        model=self.gemini_model.strip(),
                        extra_headers={},
                    )
                )
            elif name == "groq" and is_real_secret(self.groq_api_key):
                providers.append(
                    ProviderConfig(
                        name="groq",
                        base_url=DEFAULT_BASE_URLS["groq"],
                        api_key=self.groq_api_key,
                        model=self.groq_model.strip(),
                        extra_headers={},
                    )
                )
            elif name == "openrouter" and is_real_secret(self.openrouter_api_key):
                headers: dict[str, str] = {}
                if self.openrouter_site_url.strip():
                    headers["HTTP-Referer"] = self.openrouter_site_url.strip()
                if self.openrouter_app_name.strip():
                    headers["X-Title"] = self.openrouter_app_name.strip()
                providers.append(
                    ProviderConfig(
                        name="openrouter",
                        base_url=DEFAULT_BASE_URLS["openrouter"],
                        api_key=self.openrouter_api_key,
                        model=self.openrouter_model.strip(),
                        extra_headers=headers,
                    )
                )
            elif name == "custom" and self.custom_base_url.strip() and self.custom_model.strip():
                key = (
                    self.custom_api_key
                    if is_real_secret(self.custom_api_key)
                    else SecretStr("not-required")
                )
                providers.append(
                    ProviderConfig(
                        name="custom",
                        base_url=self.custom_base_url.strip().rstrip("/"),
                        api_key=key,
                        model=self.custom_model.strip(),
                        extra_headers={},
                    )
                )
        return providers

    def secret_values(self) -> tuple[str, ...]:
        """Return all configured real secrets for log redaction."""
        candidates = (
            self.discord_token,
            self.cerebras_api_key,
            self.gemini_api_key,
            self.groq_api_key,
            self.openrouter_api_key,
            self.custom_api_key,
        )
        return tuple(c.get_secret_value().strip() for c in candidates if is_real_secret(c))

    def validate_runtime(self) -> list[ProviderConfig]:
        """Validate that minimum required credentials are present and return active providers."""
        errors: list[str] = []
        if not is_real_secret(self.discord_token):
            errors.append(
                "DISCORD_TOKEN is missing or still set to a placeholder in .env."
            )
        providers = self.configured_providers()
        if not providers:
            errors.append(
                "No AI provider is configured. Set at least one real key in .env "
                "(CEREBRAS_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, "
                "or CUSTOM_BASE_URL + CUSTOM_MODEL)."
            )
        if errors:
            raise ConfigError("Configuration error:\n- " + "\n- ".join(errors))
        return providers
