from __future__ import annotations

import httpx
from pydantic import SecretStr

from uncaps.bot import UnCapsBot, _format_uptime
from uncaps.config import ProviderConfig, Settings
from uncaps.providers import AIClient


def _make_bot(handler, **setting_overrides) -> UnCapsBot:
    settings = Settings(
        _env_file=None,
        discord_token="fake-discord-token-123",
        user_rate_limit_max_requests=2,
        user_rate_limit_window_seconds=60.0,
        max_input_chars=200,
        **setting_overrides,
    )
    provider = ProviderConfig(
        name="cerebras",
        base_url="https://cerebras.example.test/v1",
        api_key=SecretStr("secret-key"),
        model="gpt-oss-120b",
        extra_headers={},
    )
    ai_client = AIClient(
        [provider],
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    return UnCapsBot(settings, [provider], ai_client=ai_client)


def test_format_uptime() -> None:
    assert _format_uptime(5) == "5s"
    assert _format_uptime(65) == "1m 5s"
    assert _format_uptime(3661) == "1h 1m 1s"
    assert _format_uptime(90061) == "1d 1h 1m 1s"


async def test_location_filtering() -> None:
    bot = _make_bot(
        lambda req: httpx.Response(200),
        allow_dms=False,
        allowed_guild_ids="10",
        allowed_channel_ids="100",
    )
    try:
        assert bot._is_location_allowed(None, 555) is False
        assert bot._is_location_allowed(10, 100) is True
        assert bot._is_location_allowed(10, 200) is False
        assert bot._is_location_allowed(20, 100) is False
    finally:
        await bot.ai_client.close()  # type: ignore[union-attr]


async def test_generate_reply_updates_memory_only_on_success_and_enforces_limits() -> None:
    should_fail = False
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen_payloads.append(json.loads(request.content))
        if should_fail:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Hello back!"}}]},
        )

    bot = _make_bot(handler)
    try:
        # Empty prompt returns friendly error without calling AI.
        reply, err = await bot._generate_reply(
            conversation_id=1, user_id=10, author_name="Alice", prompt="   ", is_guild=True
        )
        assert reply is None and err is not None
        assert len(seen_payloads) == 0

        # Too-long prompt rejected before calling AI.
        reply, err = await bot._generate_reply(
            conversation_id=1, user_id=10, author_name="Alice", prompt="a" * 201, is_guild=True
        )
        assert reply is None and "too long" in (err or "").lower()
        assert len(seen_payloads) == 0

        # Success updates memory.
        reply, err = await bot._generate_reply(
            conversation_id=1, user_id=10, author_name="Alice", prompt="Hey!", is_guild=True
        )
        assert reply == "Hello back!" and err is None
        assert len(bot.memory.get_history(1)) == 2

        # Failure does NOT pollute memory.
        should_fail = True
        reply, err = await bot._generate_reply(
            conversation_id=1, user_id=10, author_name="Alice", prompt="Again?", is_guild=True
        )
        assert reply is None and err is not None
        assert len(bot.memory.get_history(1)) == 2

        # Third request in window hits per-user rate limit.
        reply, err = await bot._generate_reply(
            conversation_id=1, user_id=10, author_name="Alice", prompt="Spam", is_guild=True
        )
        assert reply is None and "too fast" in (err or "").lower()
    finally:
        await bot.ai_client.close()  # type: ignore[union-attr]
