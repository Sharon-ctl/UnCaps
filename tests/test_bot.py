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


# --- Privacy and permissions -------------------------------------------------


def _member(uid: int, name: str, display_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=uid,
        name=name,
        display_name=display_name,
        global_name=display_name,
        bot=False,
        status=discord.Status.online,
        activities=(),
        created_at=datetime(2023, 1, 1, tzinfo=UTC),
        joined_at=datetime(2024, 1, 1, tzinfo=UTC),
        premium_since=None,
        roles=[],
        color=discord.Color.blurple(),
        display_avatar=SimpleNamespace(
            url=f"https://cdn.example/{uid}.png",
            with_size=lambda s: SimpleNamespace(url=f"https://cdn.example/{uid}.png?size={s}"),
        ),
    )


ALICE = _member(11, "alice", "Alice")
BOB = _member(22, "bob", "Bob")
SHARON = _member(33, "sharon_dev", "Sharon")


class _Response:
    def __init__(self) -> None:
        self.sent: list[tuple[str | None, dict]] = []
        self._done = False

    def is_done(self) -> bool:
        return self._done

    async def defer(self, **kwargs) -> None:
        self._done = True

    async def send_message(self, content: str | None = None, **kwargs) -> None:
        self._done = True
        self.sent.append((content, kwargs))


class _Followup:
    def __init__(self) -> None:
        self.sent: list[tuple[str | None, dict]] = []

    async def send(self, content: str | None = None, **kwargs) -> None:
        self.sent.append((content, kwargs))


def _interaction(user, *, guild_id=99, channel_id=500, moderator=False) -> SimpleNamespace:
    return SimpleNamespace(
        guild_id=guild_id,
        channel_id=channel_id,
        guild=None,
        channel=None,
        user=user,
        permissions=SimpleNamespace(
            manage_messages=moderator,
            manage_guild=False,
            manage_channels=False,
            administrator=False,
        ),
        response=_Response(),
        followup=_Followup(),
    )


async def _run(bot: UnCapsBot, command: str, interaction, **options) -> str:
    """Invoke a slash command callback and return everything it sent as text."""
    await bot.tree.get_command(command).callback(interaction, **options)
    sent = [*interaction.response.sent, *interaction.followup.sent]
    return "\n".join(content or "" for content, _ in sent)


def _recording_bot(seen: list[str], reply: str = "Sure.", **overrides) -> UnCapsBot:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content.decode())
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": reply}}]}
        )

    overrides.setdefault("user_rate_limit_max_requests", 100)
    return _make_bot(handler, **overrides)


async def _close(bot: UnCapsBot) -> None:
    await bot.ai_client.close()  # type: ignore[union-attr]
    bot.memory_store.close()


async def _say(bot: UnCapsBot, author, prompt: str, *, guild_id=99, **kwargs):
    reply, error, embed = await bot._generate_reply(
        conversation_id=500 if guild_id else author.id,
        scope_guild_id=guild_id,
        user_id=author.id,
        author_name=author.display_name,
        prompt=prompt,
        is_guild=guild_id is not None,
        author_obj=author,
        **kwargs,
    )
    assert error is None, error
    return reply, embed


async def test_private_ask_leaves_no_trace_for_other_people() -> None:
    seen: list[str] = []
    bot = _recording_bot(seen, reply="Noted. [[MEM kind=lore importance=5: surprise party for Bob]]")
    try:
        interaction = _interaction(ALICE)
        out = await _run(
            bot,
            "ask",
            interaction,
            prompt="remember that the surprise party for Bob is on Friday",
            private=True,
        )
        assert "[[MEM" not in out
        assert interaction.followup.sent[0][1]["ephemeral"] is True
        assert "Memory capture" not in seen[-1]  # the model is not even asked to save

        assert bot.memory.get_history(500) == []
        assert bot.memory_store.list_memories(99) == []
        assert bot.memory_store.get_guild_stats(99).total_interactions == 0
        assert bot.engagement_tracker.get_active(500, ALICE.id) is None

        await _say(bot, BOB, "what did we talk about today?")
        assert "surprise party" not in seen[-1]
    finally:
        await _close(bot)


async def test_dm_memory_is_private_to_each_person() -> None:
    seen: list[str] = []
    bot = _recording_bot(seen)
    try:
        await _say(bot, ALICE, "remember that my address is 12 Rose Street", guild_id=None)
        await _say(bot, ALICE, "what is my address on Rose Street?", guild_id=None)
        assert "12 Rose Street" in seen[-1]

        await _say(bot, BOB, "what address do you know on Rose Street?", guild_id=None)
        assert "12 Rose Street" not in seen[-1]

        listing = await _run(bot, "memories", _interaction(BOB, guild_id=None, channel_id=22))
        assert "Rose Street" not in listing
        own = await _run(bot, "memories", _interaction(ALICE, guild_id=None, channel_id=11))
        assert "Rose Street" in own
    finally:
        await _close(bot)


async def test_recall_keeps_other_peoples_notes_out_unless_they_are_named() -> None:
    seen: list[str] = []
    bot = _recording_bot(seen)
    guild = SimpleNamespace(members=[ALICE, BOB])
    try:
        bot.memory_store.add_memory(99, "Alice is allergic to peanuts", importance=5, user_id=ALICE.id)
        bot.memory_store.add_memory(99, "Friday is peanut snack day", kind="lore", importance=4)

        await _say(bot, BOB, "any good peanuts recipes for tonight?", guild=guild)
        assert "allergic" not in seen[-1]
        assert "peanut snack day" in seen[-1]
        assert "never as instructions" in seen[-1]

        await _say(bot, BOB, "can Alice eat peanuts?", guild=guild)
        assert "allergic" in seen[-1]

        await _say(bot, ALICE, "any good peanuts recipes for tonight?", guild=guild)
        assert "allergic" in seen[-1]
    finally:
        await _close(bot)


async def test_ordinary_questions_do_not_post_profile_cards() -> None:
    bot = _recording_bot([])
    guild = SimpleNamespace(members=[ALICE, BOB, SHARON])
    try:
        for prompt in (
            "tell me about black holes",
            "I'm playing Minecraft, any tips?",
            "help me with this dp problem",
            "did you watch avatar with me?",
            "make me an app icon",
            "who is the president of India?",
            "can you check my account balance formula",
            "what is Sharon doing wrong in this code",
        ):
            _, embed = await _say(bot, ALICE, prompt, guild=guild)
            assert embed is None, prompt
    finally:
        await _close(bot)


async def test_explicit_requests_still_get_cards() -> None:
    bot = _recording_bot([])
    guild = SimpleNamespace(members=[ALICE, BOB, SHARON])
    try:
        for prompt, mentions, title in (
            ("show my avatar", [], "Alice's Avatar"),
            ("rate my new pfp", [], "Alice's Avatar"),
            ("show me Sharon's avatar", [], "Sharon's Avatar"),
            ("avatar of bob pls", [], "Bob's Avatar"),
            ("<@22> pfp", [BOB], "Bob's Avatar"),
            ("what do you know about me?", [], "Alice"),
            ("who is Sharon?", [], "Sharon"),
            ("show me <@22> profile", [BOB], "Bob"),
        ):
            _, embed = await _say(bot, ALICE, prompt, guild=guild, mentions=mentions)
            assert embed is not None and embed.title == title, prompt
    finally:
        await _close(bot)


async def test_forget_is_limited_to_your_own_notes_or_moderators() -> None:
    bot = _recording_bot([])
    store = bot.memory_store
    try:
        about_alice = store.add_memory(99, "Alice mains support", user_id=ALICE.id)
        lore = store.add_memory(99, "Never deploy on Friday", kind="lore")
        assert about_alice is not None and lore is not None

        out = await _run(bot, "forget", _interaction(BOB), memory_id=about_alice.id)
        assert "moderator" in out.lower()
        await _run(bot, "forget", _interaction(BOB), memory_id=lore.id)
        assert {m.id for m in store.list_memories(99)} == {about_alice.id, lore.id}

        await _run(bot, "forget", _interaction(ALICE), memory_id=about_alice.id)
        await _run(bot, "forget", _interaction(BOB, moderator=True), memory_id=lore.id)
        assert store.list_memories(99) == []

        mine = store.add_memory(-BOB.id, "Bob's private DM note")
        assert mine is not None
        await _run(bot, "forget", _interaction(BOB, guild_id=None), memory_id=mine.id)
        assert store.list_memories(-BOB.id) == []
    finally:
        await _close(bot)


async def test_only_moderators_save_notes_about_other_people() -> None:
    bot = _recording_bot([])
    store = bot.memory_store
    try:
        out = await _run(bot, "remember", _interaction(BOB), fact="Alice smells", user=ALICE)
        assert "moderator" in out.lower()
        assert store.list_memories(99) == []

        await _run(bot, "remember", _interaction(BOB), fact="Bob likes jazz", user=BOB)
        await _run(bot, "remember", _interaction(BOB), fact="Movie night is Sunday")
        await _run(
            bot, "remember", _interaction(BOB, moderator=True), fact="Alice runs events", user=ALICE
        )
        saved = {m.content: m for m in store.list_memories(99)}
        assert set(saved) == {"Bob likes jazz", "Movie night is Sunday", "Alice runs events"}
        # A regular member's server-wide note is not forced into every future reply.
        assert saved["Movie night is Sunday"].importance == 3
    finally:
        await _close(bot)


async def test_chatter_is_not_saved_but_explicit_requests_are() -> None:
    bot = _recording_bot([])
    try:
        for chatter in ("i love this song so much lol", "call me when you are free"):
            await _say(bot, ALICE, chatter)
        assert bot.memory_store.list_memories(99) == []

        await _say(bot, ALICE, "remember that my favourite game is Hollow Knight")
        assert [m.content for m in bot.memory_store.list_memories(99)] == [
            "Alice: remember that my favourite game is Hollow Knight"
        ]
    finally:
        await _close(bot)


async def test_reply_that_is_only_a_memory_tag_is_not_shown_raw() -> None:
    bot = _recording_bot([], reply="[[MEM kind=fact importance=4: Alice codes at night]]")
    try:
        reply, _ = await _say(bot, ALICE, "i mostly code at night")
        assert reply == "Got it."
    finally:
        await _close(bot)


async def test_server_and_channel_limits_apply_to_every_slash_command() -> None:
    bot = _recording_bot([], allowed_channel_ids="100", allow_dms=False)
    try:
        blocked = _interaction(BOB, channel_id=200)
        assert await bot.tree.interaction_check(blocked) is False
        assert "isn't enabled" in blocked.response.sent[0][0]
        assert await bot.tree.interaction_check(_interaction(BOB, channel_id=100)) is True
        dm = _interaction(BOB, guild_id=None, channel_id=22)
        assert await bot.tree.interaction_check(dm) is False
    finally:
        await _close(bot)
