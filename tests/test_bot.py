from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import discord
import httpx
from pydantic import SecretStr

from uncaps.bot import UnCapsBot, _format_uptime
from uncaps.config import ProviderConfig, Settings
from uncaps.providers import AIClient
from uncaps.storage import MemoryStore


def _make_bot(handler, **setting_overrides) -> UnCapsBot:
    defaults = {
        "discord_token": "fake-discord-token-123",
        "user_rate_limit_max_requests": 5,
        "user_rate_limit_window_seconds": 60.0,
        "max_input_chars": 200,
    }
    defaults.update(setting_overrides)
    settings = Settings(_env_file=None, **defaults)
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
    store = MemoryStore(":memory:")
    return UnCapsBot(settings, [provider], ai_client=ai_client, memory_store=store)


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
        bot.memory_store.close()


async def test_generate_reply_extracts_memories_strips_tags_and_builds_avatar_embed() -> None:
    should_fail = False
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        if should_fail:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Haha nice try! "
                                "[[MEM kind=joke importance=4: Alice loves dad jokes about Python]]"
                            ),
                        }
                    }
                ]
            },
        )

    bot = _make_bot(handler, user_rate_limit_max_requests=3)
    author = SimpleNamespace(
        id=10,
        name="alice",
        display_name="Alice",
        global_name="Alice",
        bot=False,
        status=discord.Status.online,
        activities=(),
        created_at=datetime(2023, 1, 1, tzinfo=UTC),
        joined_at=datetime(2024, 1, 1, tzinfo=UTC),
        premium_since=None,
        roles=[],
        color=discord.Color.blurple(),
        display_avatar=SimpleNamespace(
            url="https://cdn.example/10.png",
            with_size=lambda s: SimpleNamespace(url=f"https://cdn.example/10.png?size={s}"),
        ),
    )
    try:
        # Empty prompt returns friendly error without calling AI.
        reply, err, embed = await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="   ",
            is_guild=True,
        )
        assert reply is None and err is not None and embed is None
        assert len(seen_payloads) == 0

        # Too-long prompt rejected before calling AI.
        reply, err, _ = await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="a" * 201,
            is_guild=True,
        )
        assert reply is None and "too long" in (err or "").lower()
        assert len(seen_payloads) == 0

        # Joke + avatar request: extracts memory, strips tag, attaches avatar embed, updates stats.
        reply, err, embed = await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="tell me a joke and show my avatar 😂",
            is_guild=True,
            discord_context="Current Discord server: Test Guild",
            author_obj=author,
        )
        assert err is None
        assert reply == "Haha nice try!"
        assert "[[MEM" not in (reply or "")
        assert embed is not None and embed.image.url == "https://cdn.example/10.png?size=1024"
        assert len(bot.memory.get_history(1)) == 2
        assert "Test Guild" in seen_payloads[-1]["messages"][1]["content"]
        assert "detected=joke" in seen_payloads[-1]["messages"][1]["content"]
        assert all("Test Guild" not in m["content"] for m in bot.memory.get_history(1))

        saved = bot.memory_store.list_memories(99)
        assert len(saved) == 1
        assert saved[0].kind == "joke"
        assert "dad jokes" in saved[0].content

        # Next call recalls the saved memory!
        await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="remember my Python jokes?",
            is_guild=True,
        )
        assert "Alice loves dad jokes about Python" in seen_payloads[-1]["messages"][1]["content"]

        # Failure does NOT pollute short-term memory.
        should_fail = True
        reply, err, _ = await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="Again?",
            is_guild=True,
        )
        assert reply is None and err is not None
        assert len(bot.memory.get_history(1)) == 4

        # Fourth request hits per-user rate limit (max=3).
        reply, err, _ = await bot._generate_reply(
            conversation_id=1,
            scope_guild_id=99,
            user_id=10,
            author_name="Alice",
            prompt="Spam",
            is_guild=True,
        )
        assert reply is None and "too fast" in (err or "").lower()
    finally:
        await bot.ai_client.close()  # type: ignore[union-attr]
        bot.memory_store.close()
