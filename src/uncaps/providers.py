"""OpenAI-compatible multi-provider async AI client with retries, circuit breaker, and fallback."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ProviderConfig
from .formatting import strip_thinking_blocks

logger = logging.getLogger("uncaps.providers")

_RETRYABLE_STATUS_CODES = frozenset({408, 425, 500, 502, 503, 504})
_AUTH_ERROR_STATUS_CODES = frozenset({401})
_FAILOVER_COOLDOWN_FAILURES = 2
_MODEL_ERROR_COOLDOWN_SECONDS = 300.0
_MAX_RETRY_AFTER_WAIT = 5.0


class AIProviderError(RuntimeError):
    """Raised on a single provider failure."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retry_after: float | None = None,
        permanent: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after
        self.permanent = permanent


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured AI provider failed or is unavailable."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True, slots=True)
class AIResponse:
    """Normalized AI completion result."""

    content: str
    provider: str
    model: str
    latency_ms: int


@dataclass(slots=True)
class ProviderHealth:
    """Mutable circuit-breaker health state for a single provider."""

    name: str
    model: str
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    disabled_reason: str | None = None
    total_successes: int = 0
    total_failures: int = 0

    def status_label(self, now: float) -> str:
        if self.disabled_reason:
            return f"disabled ({self.disabled_reason})"
        remaining = self.cooldown_until - now
        if remaining > 0:
            return f"cooling down ({int(remaining) + 1}s)"
        return "healthy"


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, seconds) if seconds >= 0 else None


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:200].strip() or f"HTTP {response.status_code}"
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:200]
        if isinstance(err, str) and err.strip():
            return err.strip()[:200]
        msg = payload.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()[:200]
    return f"HTTP {response.status_code}"


def _extract_content(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Unexpected JSON root type from AI provider")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("AI provider returned no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("Malformed choice entry from AI provider")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("Malformed message entry from AI provider")

    raw_content = message.get("content")
    if isinstance(raw_content, str):
        return strip_thinking_blocks(raw_content)
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return strip_thinking_blocks("\n".join(parts))
    raise ValueError("AI provider returned empty or non-text content")


class AIClient:
    """Async multi-provider chat completion client with failover and retries."""

    def __init__(
        self,
        providers: list[ProviderConfig],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        cooldown_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not providers:
            raise ValueError("AIClient requires at least one configured provider")
        self._providers = list(providers)
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._sleep = sleep
        self._health: dict[str, ProviderHealth] = {
            p.name: ProviderHealth(name=p.name, model=p.model) for p in self._providers
        }
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=min(10.0, timeout_seconds),
                read=timeout_seconds,
                write=min(10.0, timeout_seconds),
                pool=min(10.0, timeout_seconds),
            ),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            transport=transport,
        )

    @property
    def providers(self) -> list[ProviderConfig]:
        return list(self._providers)

    def health_snapshot(self) -> list[tuple[str, str, str]]:
        """Return (name, model, status_label) for each configured provider."""
        now = self._clock()
        return [
            (p.name, p.model, self._health[p.name].status_label(now))
            for p in self._providers
        ]

    async def close(self) -> None:
        await self._client.aclose()

    def _ordered_candidates(self) -> tuple[list[ProviderConfig], float | None]:
        """Return healthy providers in priority order, or soonest-recovering fallback."""
        now = self._clock()
        healthy: list[ProviderConfig] = []
        cooling: list[tuple[float, ProviderConfig]] = []

        for provider in self._providers:
            state = self._health[provider.name]
            if state.disabled_reason:
                continue
            if state.cooldown_until <= now:
                healthy.append(provider)
            else:
                cooling.append((state.cooldown_until, provider))

        if healthy:
            return healthy, None
        if cooling:
            cooling.sort(key=lambda item: item[0])
            soonest_wait = max(0.0, cooling[0][0] - now)
            return [], soonest_wait
        return [], None

    async def generate(self, messages: list[dict[str, str]]) -> AIResponse:
        """Generate a completion using the first healthy provider, failing over as needed."""
        candidates, soonest_wait = self._ordered_candidates()
        if not candidates:
            if soonest_wait is not None:
                raise AllProvidersFailedError(
                    "All configured AI providers are temporarily rate-limited or cooling down.",
                    retry_after=soonest_wait,
                )
            raise AllProvidersFailedError(
                "All configured AI providers are disabled due to authentication errors. "
                "Please check your API keys in .env."
            )

        last_error: Exception | None = None
        min_retry_after: float | None = None
        allow_single_rate_wait = len(candidates) == 1

        for provider in candidates:
            try:
                return await self._call_with_retries(
                    provider,
                    messages,
                    allow_short_rate_wait=allow_single_rate_wait,
                )
            except AIProviderError as exc:
                last_error = exc
                if exc.retry_after is not None and (
                    min_retry_after is None or exc.retry_after < min_retry_after
                ):
                    min_retry_after = exc.retry_after
                logger.warning(
                    "Provider '%s' failed (%s); trying next provider.",
                    provider.name,
                    exc,
                    extra={"provider": provider.name, "model": provider.model, "status_code": exc.status_code},
                )

        raise AllProvidersFailedError(
            f"All AI providers failed. Last error: {last_error}",
            retry_after=min_retry_after,
        )

    async def _call_with_retries(
        self,
        provider: ProviderConfig,
        messages: list[dict[str, str]],
        *,
        allow_short_rate_wait: bool,
    ) -> AIResponse:
        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider.api_key.get_secret_value()}",
            "Content-Type": "application/json",
            **provider.extra_headers,
        }
        body: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        health = self._health[provider.name]
        attempt = 0

        while True:
            start = self._clock()
            try:
                response = await self._client.post(url, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                if attempt < self._max_retries:
                    delay = self._backoff_delay(attempt)
                    attempt += 1
                    logger.debug(
                        "Retrying '%s' after network/timeout error (%s) in %.2fs",
                        provider.name,
                        type(exc).__name__,
                        delay,
                    )
                    await self._sleep(delay)
                    continue
                self._record_failure(health)
                raise AIProviderError(
                    f"network/timeout error ({type(exc).__name__})",
                    provider=provider.name,
                ) from exc

            latency_ms = max(0, int((self._clock() - start) * 1000))
            status = response.status_code

            if status == 200:
                try:
                    content = _extract_content(response.json())
                except (ValueError, KeyError, TypeError) as exc:
                    self._record_failure(health)
                    raise AIProviderError(
                        f"malformed response ({exc})",
                        provider=provider.name,
                        status_code=status,
                    ) from exc

                if not content:
                    self._record_failure(health)
                    raise AIProviderError(
                        "empty completion content",
                        provider=provider.name,
                        status_code=status,
                    )

                health.consecutive_failures = 0
                health.cooldown_until = 0.0
                health.total_successes += 1
                logger.info(
                    "AI reply generated",
                    extra={
                        "provider": provider.name,
                        "model": provider.model,
                        "status_code": status,
                        "latency_ms": latency_ms,
                    },
                )
                return AIResponse(
                    content=content,
                    provider=provider.name,
                    model=provider.model,
                    latency_ms=latency_ms,
                )

            err_msg = _extract_error_message(response)

            if status in _AUTH_ERROR_STATUS_CODES:
                health.total_failures += 1
                health.disabled_reason = f"HTTP {status}"
                raise AIProviderError(
                    f"auth error HTTP {status}: {err_msg}",
                    provider=provider.name,
                    status_code=status,
                    permanent=True,
                )

            if status == 429:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                if (
                    allow_short_rate_wait
                    and attempt < self._max_retries
                    and retry_after is not None
                    and 0 < retry_after <= _MAX_RETRY_AFTER_WAIT
                ):
                    attempt += 1
                    await self._sleep(retry_after)
                    continue
                cooldown = max(retry_after or 0.0, self._cooldown_seconds)
                health.total_failures += 1
                health.consecutive_failures += 1
                health.cooldown_until = self._clock() + cooldown
                raise AIProviderError(
                    f"rate limited (HTTP 429): {err_msg}",
                    provider=provider.name,
                    status_code=status,
                    retry_after=cooldown,
                )

            if status in _RETRYABLE_STATUS_CODES:
                if attempt < self._max_retries:
                    delay = self._backoff_delay(attempt)
                    attempt += 1
                    await self._sleep(delay)
                    continue
                self._record_failure(health)
                raise AIProviderError(
                    f"server error HTTP {status}: {err_msg}",
                    provider=provider.name,
                    status_code=status,
                )

            # Non-retryable 4xx (e.g., 400 bad request / 404 unknown model)
            if status == 403:
                # Can mean just this message was blocked, so never switch the provider off.
                self._record_failure(health)
            else:
                health.total_failures += 1
                health.consecutive_failures += 1
                if status == 404:
                    health.cooldown_until = self._clock() + _MODEL_ERROR_COOLDOWN_SECONDS
            raise AIProviderError(
                f"request error HTTP {status}: {err_msg}",
                provider=provider.name,
                status_code=status,
            )

    def _record_failure(self, health: ProviderHealth) -> None:
        health.total_failures += 1
        health.consecutive_failures += 1
        if health.consecutive_failures >= _FAILOVER_COOLDOWN_FAILURES:
            health.cooldown_until = self._clock() + self._cooldown_seconds

    @staticmethod
    def _backoff_delay(attempt: int) -> float:
        base = min(4.0, 0.5 * (2**attempt))
        return random.uniform(base * 0.5, base)
