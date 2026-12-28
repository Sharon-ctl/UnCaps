from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import discord

from uncaps.context import (
    build_avatar_embed,
    build_guild_context,
    build_profile_embed,
    format_member_profile,
    is_server_info_query,
    resolve_target_members,
)
from uncaps.storage import MemoryRecord, UserStats


def _perms(view_channel: bool) -> SimpleNamespace:
    return SimpleNamespace(view_channel=view_channel)


def _channel(
    name: str,
    ch_type: discord.ChannelType,
    *,
    position: int = 0,
    category: SimpleNamespace | None = None,
    topic: str | None = None,
    allowed_ids: set[int] | None = None,
) -> SimpleNamespace:
    def permissions_for(viewer: object) -> SimpleNamespace:
        uid = getattr(viewer, "id", None)
        if allowed_ids is None:
            return _perms(True)
        return _perms(uid in allowed_ids)

    return SimpleNamespace(
        name=name,
        type=ch_type,
        position=position,
        category=category,
        topic=topic,
        permissions_for=permissions_for,
    )


def _role(name: str, position: int, *, default: bool = False, managed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        position=position,
        managed=managed,
        is_default=lambda: default,
    )


def _member(
    uid: int,
    name: str,
    display_name: str,
    *,
    status: discord.Status = discord.Status.online,
    bot: bool = False,
    activities: tuple[object, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uid,
        name=name,
        display_name=display_name,
        global_name=display_name,
        bot=bot,
        status=status,
        activities=activities,
        created_at=datetime(2022, 5, 10, tzinfo=UTC),
        joined_at=datetime(2025, 2, 1, tzinfo=UTC),
        premium_since=None,
        roles=[_role("@everyone", 0, default=True), _role("Coder", 3)],
        color=discord.Color.teal(),
        display_avatar=SimpleNamespace(
            url=f"https://cdn.example/{uid}.png",
            with_size=lambda size: SimpleNamespace(url=f"https://cdn.example/{uid}.png?size={size}"),
        ),
    )


def _sample_guild() -> SimpleNamespace:
    cat_general = SimpleNamespace(name="General")
    cat_staff = SimpleNamespace(name="Staff")
    ch_rules = _channel("rules", discord.ChannelType.text, position=0, topic="Be kind")
    ch_chat = _channel("chat", discord.ChannelType.text, position=1, category=cat_general)
    ch_vc = _channel("lounge", discord.ChannelType.voice, position=2, category=cat_general)
    ch_mod = _channel(
        "mod-log",
        discord.ChannelType.text,
        position=0,
        category=cat_staff,
        allowed_ids={999},  # only admin id 999 can view
    )
    game = SimpleNamespace(type=discord.ActivityType.playing, name="Terraria")
    sharon = _member(101, "sharon_dev", "Sharon", status=discord.Status.online, activities=(game,))
    alex = _member(202, "alex99", "Alex", status=discord.Status.offline)
    uncaps = _member(303, "uncaps", "UnCaps", status=discord.Status.online, bot=True)
    return SimpleNamespace(
        name="UnCaps HQ",
        description="Chill coding server",
        member_count=42,
        premium_tier=1,
        premium_subscription_count=3,
        created_at=datetime(2025, 1, 15, tzinfo=UTC),
        owner=sharon,
        default_role=SimpleNamespace(id=0),
        categories=[cat_general, cat_staff],
        channels=[ch_rules, ch_chat, ch_vc, ch_mod],
        members=[sharon, alex, uncaps],
        roles=[
            _role("@everyone", 0, default=True),
            _role("Member", 1),
            _role("Admin", 5),
            _role("UnCaps Bot", 4, managed=True),
        ],
    )


def test_is_server_info_query() -> None:
    assert is_server_info_query("what channels does this guild have?")
    assert is_server_info_query("Which role should I pick?")
    assert is_server_info_query("how many members are here?")
    assert is_server_info_query("who is online right now?")
    assert not is_server_info_query("explain Python decorators")
    assert not is_server_info_query("tell me a joke")


def test_build_guild_context_minimal_for_normal_chat() -> None:
    guild = _sample_guild()
    ctx = build_guild_context(guild, guild.channels[0], None, prompt="tell me a joke")
    assert "UnCaps HQ" in ctx
    assert "#rules" in ctx
    assert "Be kind" in ctx
    assert "Visible channels" not in ctx
    assert "mod-log" not in ctx


def test_build_guild_context_includes_live_presence_and_hides_private_channels() -> None:
    guild = _sample_guild()
    ctx = build_guild_context(
        guild,
        guild.channels[1],
        None,  # falls back to @everyone (id=0)
        prompt="what channels does this guild have and who is online?",
    )
    assert "UnCaps HQ" in ctx
    assert "Members: 42" in ctx
    assert "Live presence: 2 online, 0 idle, 0 dnd, 1 offline (1 bots)" in ctx
    assert "Sharon (online, Playing Terraria)" in ctx
    assert "Boost level: 1 (3 boosts)" in ctx
    assert "Created: 2025-01-15" in ctx
    assert "Owner: Sharon" in ctx
    assert "#rules" in ctx
    assert "#chat" in ctx
    assert "lounge (voice)" in ctx
    assert "mod-log" not in ctx
    assert "Admin, Member" in ctx
    assert "UnCaps Bot" not in ctx
    assert "@everyone" not in ctx


def test_build_guild_context_respects_authorized_member(monkeypatch) -> None:
    guild = _sample_guild()
    admin = SimpleNamespace(id=999)
    monkeypatch.setattr(
        "uncaps.context.isinstance",
        lambda obj, cls: obj is admin if cls is discord.Member else isinstance(obj, cls),
        raising=False,
    )
    ctx = build_guild_context(
        guild,
        guild.channels[1],
        admin,
        prompt="what channels does this guild have?",
    )
    assert "mod-log" in ctx
    assert "Staff: #mod-log" in ctx


def test_resolve_target_members_by_name_and_self() -> None:
    guild = _sample_guild()
    author = guild.members[1]
    by_name = resolve_target_members(guild, [], "tell me about Sharon", author, bot_id=303)
    assert [m.id for m in by_name] == [101]

    by_self = resolve_target_members(guild, [], "show my avatar", author, bot_id=303)
    assert [m.id for m in by_self] == [202]


def test_profile_and_avatar_embeds_and_text_summary() -> None:
    guild = _sample_guild()
    sharon = guild.members[0]
    stats = UserStats(1, 101, "Sharon", interaction_count=5, joke_count=3, serious_count=0, question_count=1, last_seen_at=0.0)
    mem = MemoryRecord(1, 1, 101, "preference", "Loves dark mode", 4, ("loves", "dark", "mode"), 2, 0.0, 0.0)

    text = format_member_profile(sharon, user_stats=stats, memories=[mem])
    assert "Sharon (@sharon_dev" in text
    assert "Playing Terraria" in text
    assert "Loves dark mode" in text
    assert "joker / banter-heavy" in text

    p_embed = build_profile_embed(sharon, user_stats=stats, memories=[mem])
    assert p_embed.title == "Sharon"
    assert any(f.name == "Remembered Notes" for f in p_embed.fields)

    a_embed = build_avatar_embed(sharon)
    assert a_embed.image.url == "https://cdn.example/101.png?size=1024"


def test_build_guild_context_reports_exact_voice_state() -> None:
    guild = _sample_guild()
    vc = guild.channels[2]  # lounge (voice)
    sharon = guild.members[0]
    alex = guild.members[1]

    # Empty VC + caller not connected
    sharon.voice = None
    vc.members = []
    ctx_empty = build_guild_context(guild, guild.channels[1], sharon, prompt="am i in a vc?")
    assert "Live voice status for Sharon: NOT in any voice channel." in ctx_empty
    assert "Live voice occupancy: EMPTY" in ctx_empty
    assert "GROUND TRUTH" in ctx_empty

    # Caller connected (muted + streaming)
    sharon.voice = SimpleNamespace(
        channel=vc,
        self_mute=True,
        mute=False,
        self_deaf=False,
        deaf=False,
        self_stream=True,
        self_video=False,
    )
    vc.members = [sharon]
    ctx_in = build_guild_context(guild, guild.channels[1], sharon, prompt="am i in a vc?")
    assert 'Live voice status for Sharon: IN voice channel "lounge" (muted, streaming).' in ctx_in
    assert '"lounge": Sharon' in ctx_in

    # Follow-up without "vc" keyword still carries caller's live voice status
    alex.voice = None
    ctx_followup = build_guild_context(guild, guild.channels[1], alex, prompt="but im not")
    assert "Live voice status for Alex: NOT in any voice channel." in ctx_followup


def test_build_guild_context_truncates_cleanly() -> None:
    guild = _sample_guild()
    ctx = build_guild_context(
        guild,
        guild.channels[1],
        None,
        prompt="list all channels and roles",
        max_chars=180,
    )
    assert len(ctx) <= 180
    assert ctx.endswith("...(context truncated)")
