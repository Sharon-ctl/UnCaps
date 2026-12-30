from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from uncaps.config import ProviderConfig
from uncaps.providers import AIClient, AllProvidersFailedError


def _provider(name: str, model: str = "test-model", headers: dict[str, str] | None = None) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        base_url=f"https://{name}.example.test/v1",
        api_key=SecretStr(f"{name}-secret-key"),
        model=model,
        extra_headers=headers or {},
    )


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _noop_sleep(_: float) -> None:
    return None


def _ok_response(content: str | list[dict[str, str]]) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


async def test_generate_success_and_headers() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _ok_response("<think>hmm</think>\nHello!")

    client = AIClient(
        [_provider("openrouter", headers={"HTTP-Referer": "https://app.test", "X-Title": "UnCaps"})],
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    try:
        res = await client.generate([{"role": "user", "content": "hi"}])
    finally:
        await client.close()

    assert res.content == "Hello!"
    assert res.provider == "openrouter"
    assert captured[0].headers["authorization"] == "Bearer openrouter-secret-key"
    assert captured[0].headers["x-title"] == "UnCaps"
    payload = json.loads(captured[0].content)
    assert payload["model"] == "test-model"


async def test_generate_retries_503_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return _ok_response("recovered")

    client = AIClient(
        [_provider("cerebras")],
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    try:
        res = await client.generate([{"role": "user", "content": "hi"}])
    finally:
        await client.close()

    assert calls == 2
    assert res.content == "recovered"


async def test_generate_failover_on_429_and_circuit_breaker_skips_cooled_provider() -> None:
    called_hosts: list[str] = []
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        called_hosts.append(host)
        if host.startswith("cerebras"):
            return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": "rate limit"})
        return _ok_response("from gemini")

    client = AIClient(
        [_provider("cerebras"), _provider("gemini")],
        cooldown_seconds=60.0,
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=_noop_sleep,
    )
    try:
        res1 = await client.generate([{"role": "user", "content": "1"}])
        res2 = await client.generate([{"role": "user", "content": "2"}])
    finally:
        await client.close()

    assert res1.provider == "gemini"
    assert res2.provider == "gemini"
    # Second request should skip cerebras completely while it's cooling down.
    assert called_hosts == [
        "cerebras.example.test",
        "gemini.example.test",
        "gemini.example.test",
    ]

    # Once cooldown passes, cerebras is tried again.
    clock.advance(61.0)
    snapshot = dict((name, status) for name, _, status in client.health_snapshot())
    assert snapshot["cerebras"] == "healthy"


async def test_generate_disables_provider_permanently_on_401() -> None:
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host)
        if request.url.host.startswith("groq"):
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        return _ok_response("ok from backup")

    client = AIClient(
        [_provider("groq"), _provider("openrouter")],
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    try:
        await client.generate([{"role": "user", "content": "1"}])
        await client.generate([{"role": "user", "content": "2"}])
    finally:
        await client.close()

    assert called == ["groq.example.test", "openrouter.example.test", "openrouter.example.test"]
    snapshot = dict((name, status) for name, _, status in client.health_snapshot())
    assert snapshot["groq"] == "disabled (HTTP 401)"


async def test_generate_all_providers_cooling_down_reports_retry_after() -> None:
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "45"})

    client = AIClient(
        [_provider("cerebras")],
        cooldown_seconds=45.0,
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=_noop_sleep,
    )
    try:
        with pytest.raises(AllProvidersFailedError) as exc1:
            await client.generate([{"role": "user", "content": "1"}])
        assert exc1.value.retry_after is not None

        with pytest.raises(AllProvidersFailedError) as exc2:
            await client.generate([{"role": "user", "content": "2"}])
        assert exc2.value.retry_after == pytest.approx(45.0)
    finally:
        await client.close()


async def test_generate_handles_list_content_and_malformed_json() -> None:
    responses = [
        _ok_response([{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]),
        httpx.Response(200, json={"unexpected": True}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = AIClient(
        [_provider("gemini")],
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    try:
        res = await client.generate([{"role": "user", "content": "hi"}])
        assert res.content == "part one\npart two"
        with pytest.raises(AllProvidersFailedError):
            await client.generate([{"role": "user", "content": "hi"}])
    finally:
        await client.close()


async def test_generate_does_not_disable_provider_on_403() -> None:
    """A 403 can mean one message was blocked, so it must not switch the provider off."""
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.host.split(".")[0])
        if len(called) == 1:
            return httpx.Response(403, json={"error": {"message": "flagged by moderation"}})
        return _ok_response("ok")

    client = AIClient(
        [_provider("openrouter"), _provider("groq")],
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    try:
        await client.generate([{"role": "user", "content": "1"}])
        await client.generate([{"role": "user", "content": "2"}])
    finally:
        await client.close()

    assert called == ["openrouter", "groq", "openrouter"]
