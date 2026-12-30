"""Permission-safe Discord guild, member profile, presence, and embed builders."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import discord

from .storage import GuildStats, MemoryRecord, UserStats

_MAX_CHANNELS = 60
_MAX_ROLES = 30
_MAX_ONLINE_NAMES = 20
_MAX_TOPIC_CHARS = 100
_MAX_DESC_CHARS = 200

_MY_SELF_RE = re.compile(r"\b(my|me|myself|mine|i|i'm|im|am\s+i)\b", flags=re.IGNORECASE)
_AVATAR_WORD = r"(?:avatar|pfp|dp|profile\s+(?:pic|picture|photo))"
_PROFILE_WORD = r"(?:profile(?!\s+(?:pic|photo))|info|stats|dossier)"
_CARD_FILLER = r"(?:(?:new|current|old|own|discord|server|full)\s+){0,2}"
_ASK_ABOUT = (
    r"(?:who\s+is|who['\u2019]?s|tell\s+me\s+about|what\s+do\s+you\s+know\s+about|"
    r"check\s+out|stalk|inspect|look\s*up)"
)
_WHO_AM_I_RE = re.compile(r"\bwho\s+am\s+i\s*(?:[?.!]|$)", flags=re.IGNORECASE)
_SERVER_QUERY_RE = re.compile(
    r"\b("
    r"channel|channels|guild|server|category|categories|"
    r"role|roles|member|members|people|users|boost|boosts|owner|"
    r"topic|topics|voice|vc|vcs|call|calls|stage|forum|forums|announcement|announcements|"
    r"created|server\s+info|guild\s+info|how\s+many|what\s+is\s+this|"
    r"where\s+can\s+i|where\s+should\s+i|where\s+do\s+i|which\s+channel|"
    r"online|offline|idle|dnd|active|staff|mods|moderators|admins|who\s+is\s+on|"
    r"playing|listening|spotify|muted|deafened|streaming|screenshare|screen\s+share|"
    r"join|joined|joing|connected"
    r")\b",
    flags=re.IGNORECASE,
)


def is_server_info_query(prompt: str) -> bool:
    """Return True if the user's message likely asks about the Discord server."""
    return bool(_SERVER_QUERY_RE.search(prompt))


def _channel_label(channel: Any) -> str:
    name = getattr(channel, "name", "unknown")
    ch_type = getattr(channel, "type", None)
    if ch_type == discord.ChannelType.voice:
        return f"🔊 {name} (voice)"
    if ch_type == discord.ChannelType.stage_voice:
        return f"🎙️ {name} (stage)"
    if ch_type == discord.ChannelType.forum:
        return f"💬 #{name} (forum)"
    if ch_type == discord.ChannelType.news:
        return f"📢 #{name} (announcement)"
    return f"#{name}"


def _can_view(channel: Any, viewer: Any) -> bool:
    if viewer is None:
        return False
    perms_for = getattr(channel, "permissions_for", None)
    if not callable(perms_for):
        return True
    try:
        perms = perms_for(viewer)
    except Exception:
        return False
    return bool(getattr(perms, "view_channel", False))


def _truncate_line(text: str, limit: int) -> str:
    single_line = " ".join(text.split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 1].rstrip() + "…"


def _format_activity(member: Any) -> str:
    activities = getattr(member, "activities", None) or ()
    parts: list[str] = []
    for act in activities:
        act_type = getattr(act, "type", None)
        name = getattr(act, "name", None)
        if isinstance(act, discord.Spotify):
            parts.append(f"Listening to Spotify: {act.title} by {act.artist}")
        elif isinstance(act, discord.CustomActivity):
            state = getattr(act, "state", None)
            if state:
                parts.append(f"Custom status: {_truncate_line(state, 80)}")
        elif act_type == discord.ActivityType.playing and name:
            parts.append(f"Playing {name}")
        elif act_type == discord.ActivityType.streaming and name:
            parts.append(f"Streaming {name}")
        elif act_type == discord.ActivityType.watching and name:
            parts.append(f"Watching {name}")
        elif act_type == discord.ActivityType.listening and name:
            parts.append(f"Listening to {name}")
        elif name:
            parts.append(str(name))
    return "; ".join(parts[:3])


def _avatar_url(user: Any) -> str | None:
    display_avatar = getattr(user, "display_avatar", None)
    if display_avatar is not None:
        with_size = getattr(display_avatar, "with_size", None)
        if callable(with_size):
            try:
                return str(with_size(1024).url)
            except Exception:
                pass
        url = getattr(display_avatar, "url", None)
        if url:
            return str(url)
    return None


def _format_voice_state(member: Any) -> str:
    """Return an unambiguous ground-truth voice state string for a member."""
    voice = getattr(member, "voice", None)
    vc = getattr(voice, "channel", None) if voice is not None else None
    if vc is None:
        return "NOT in any voice channel"
    vc_name = getattr(vc, "name", "unknown")
    flags: list[str] = []
    if getattr(voice, "self_mute", False) or getattr(voice, "mute", False):
        flags.append("muted")
    if getattr(voice, "self_deaf", False) or getattr(voice, "deaf", False):
        flags.append("deafened")
    if getattr(voice, "self_stream", False):
        flags.append("streaming")
    if getattr(voice, "self_video", False):
        flags.append("camera on")
    if flags:
        return f'IN voice channel "{vc_name}" ({", ".join(flags)})'
    return f'IN voice channel "{vc_name}"'


def _voice_lines(guild: Any, viewer: Any) -> list[str]:
    """List exact live voice/stage occupancy (permission-safe)."""
    voice_channels = [
        ch
        for ch in getattr(guild, "channels", ())
        if getattr(ch, "type", None) in (discord.ChannelType.voice, discord.ChannelType.stage_voice)
        and _can_view(ch, viewer)
    ]
    if not voice_channels:
        return ["Live voice occupancy: No visible voice channels."]

    occupied: list[str] = []
    for vc in sorted(voice_channels, key=lambda c: getattr(c, "position", 0)):
        vc_members = list(getattr(vc, "members", ()))
        if vc_members:
            names = [getattr(m, "display_name", getattr(m, "name", "?")) for m in vc_members[:15]]
            extra = f" (+{len(vc_members) - 15} more)" if len(vc_members) > 15 else ""
            occupied.append(f'"{getattr(vc, "name", "unknown")}": ' + ", ".join(names) + extra)

    if not occupied:
        return ["Live voice occupancy: EMPTY — nobody is currently connected to any visible voice channel."]
    return ["Live voice occupancy: " + " | ".join(occupied)]


def _presence_lines(guild: Any) -> list[str]:
    members = list(getattr(guild, "members", ()))
    if not members:
        return []

    online: list[Any] = []
    idle: list[Any] = []
    dnd: list[Any] = []
    offline_count = 0
    bot_count = 0

    for m in members:
        if getattr(m, "bot", False):
            bot_count += 1
        status = getattr(m, "status", discord.Status.offline)
        if status == discord.Status.online:
            online.append(m)
        elif status == discord.Status.idle:
            idle.append(m)
        elif status == discord.Status.dnd:
            dnd.append(m)
        else:
            offline_count += 1

    lines = [
        f"Live presence: {len(online)} online, {len(idle)} idle, "
        f"{len(dnd)} dnd, {offline_count} offline ({bot_count} bots)"
    ]
    active_humans = [m for m in (*online, *idle, *dnd) if not getattr(m, "bot", False)]
    if active_humans:
        names: list[str] = []
        for m in active_humans[:_MAX_ONLINE_NAMES]:
            act = _format_activity(m)
            status_str = str(getattr(m, "status", "online"))
            label = getattr(m, "display_name", getattr(m, "name", "?"))
            if act:
                names.append(f"{label} ({status_str}, {act})")
            else:
                names.append(f"{label} ({status_str})")
        suffix = f" (+{len(active_humans) - _MAX_ONLINE_NAMES} more)" if len(active_humans) > _MAX_ONLINE_NAMES else ""
        lines.append("Active members: " + ", ".join(names) + suffix)
    return lines


def _visible_channels_lines(guild: Any, viewer: Any) -> list[str]:
    channels = [
        ch
        for ch in getattr(guild, "channels", ())
        if not isinstance(ch, discord.CategoryChannel)
        and getattr(ch, "type", None) != discord.ChannelType.category
        and _can_view(ch, viewer)
    ]
    if not channels:
        return ["Visible channels: (none visible)"]

    grouped: dict[str, list[Any]] = {}
    category_order: list[str] = []
    uncategorized: list[Any] = []

    for ch in channels:
        cat = getattr(ch, "category", None)
        if cat is None:
            uncategorized.append(ch)
        else:
            cat_name = getattr(cat, "name", "Other")
            if cat_name not in grouped:
                grouped[cat_name] = []
                category_order.append(cat_name)
            grouped[cat_name].append(ch)

    guild_cats = list(getattr(guild, "categories", ()))
    if guild_cats:
        ordered_names = [
            getattr(c, "name", "") for c in guild_cats if getattr(c, "name", "") in grouped
        ]
        for name in category_order:
            if name not in ordered_names:
                ordered_names.append(name)
        category_order = ordered_names

    lines: list[str] = [f"Visible channels ({len(channels)} total):"]
    shown = 0

    def _emit_group(title: str, items: list[Any]) -> None:
        nonlocal shown
        if shown >= _MAX_CHANNELS:
            return
        sorted_items = sorted(items, key=lambda c: getattr(c, "position", 0))
        labels: list[str] = []
        for ch in sorted_items:
            if shown >= _MAX_CHANNELS:
                break
            labels.append(_channel_label(ch))
            shown += 1
        if labels:
            lines.append(f"- {title}: " + ", ".join(labels))

    if uncategorized:
        _emit_group("Uncategorized", uncategorized)
    for cat_name in category_order:
        _emit_group(cat_name, grouped[cat_name])

    remaining = len(channels) - shown
    if remaining > 0:
        lines.append(f"- ...and {remaining} more visible channel(s).")

    return lines


def resolve_target_members(
    guild: Any | None,
    mentions: Sequence[Any],
    prompt: str,
    author: Any,
    bot_id: int | None,
    *,
    limit: int = 2,
) -> list[Any]:
    """Identify which Discord member(s) a profile/avatar/roast question is targeting."""
    targets: list[Any] = []
    seen_ids: set[int] = set()

    def _add(member: Any) -> None:
        uid = getattr(member, "id", None)
        if uid is None or uid in seen_ids or len(targets) >= limit:
            return
        seen_ids.add(uid)
        targets.append(member)

    for mentioned in mentions:
        if bot_id is not None and getattr(mentioned, "id", None) == bot_id:
            continue
        _add(mentioned)

    if guild is not None and len(targets) < limit:
        lowered = prompt.lower()
        members = list(getattr(guild, "members", ()))
        exact_matches: list[Any] = []
        partial_matches: list[Any] = []
        for m in members:
            uid = getattr(m, "id", None)
            if uid is None or uid in seen_ids or (bot_id is not None and uid == bot_id):
                continue
            names = {
                str(getattr(m, "name", "")).lower(),
                str(getattr(m, "display_name", "")).lower(),
                str(getattr(m, "global_name", "") or "").lower(),
            }
            names.discard("")
            for name in names:
                if len(name) < 3:
                    continue
                if re.search(rf"\b{re.escape(name)}\b", lowered):
                    exact_matches.append(m)
                    break
                if len(name) >= 4 and name in lowered:
                    partial_matches.append(m)
                    break
        for m in (*exact_matches, *partial_matches):
            _add(m)

    if not targets and author is not None and _MY_SELF_RE.search(prompt):
        _add(author)

    return targets


def members_named_in(guild: Any | None, prompt: str, *, bot_id: int | None = None) -> set[int]:
    """IDs of members whose name appears as a whole word in the message."""
    lowered = prompt.lower()
    found: set[int] = set()
    for member in getattr(guild, "members", ()):
        uid = getattr(member, "id", None)
        if not isinstance(uid, int) or uid == bot_id:
            continue
        for attr in ("name", "display_name", "global_name"):
            name = str(getattr(member, attr, None) or "").lower()
            # The substring test is cheap and keeps the regex off almost every member.
            if len(name) >= 3 and name in lowered and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lowered):
                found.add(uid)
                break
    return found


def find_card_request(
    prompt: str,
    members: Sequence[Any],
    author: Any | None,
) -> tuple[Literal["avatar", "profile"], Any] | None:
    """Return which card the message explicitly asks for, and whose, or None.

    Cards are posted publicly, so a word like "about", "playing" or "icon" is not
    enough: the request has to name both the thing and the person.
    """
    author_id = getattr(author, "id", None)
    candidates = [m for m in members if getattr(m, "id", None) != author_id]
    if author is not None:
        candidates.append(author)

    for member in candidates:
        is_author = author is not None and member is author
        mention = rf"<@!?{getattr(member, 'id', 0)}>"
        refs = [mention]
        for attr in ("name", "display_name", "global_name"):
            name = getattr(member, attr, None)
            if name:
                refs.append(re.escape(str(name)))
        # "my avatar" / "Bob's avatar", and "avatar of me" / "who is Bob".
        owners = "|".join([*refs, "my"] if is_author else refs)
        objects = "|".join([*refs, "me", "myself"] if is_author else refs)

        def asks(pattern: str) -> bool:
            return bool(re.search(rf"(?<!\w)(?:{pattern})(?!\w)", prompt, re.IGNORECASE))

        for kind, word in (("avatar", _AVATAR_WORD), ("profile", _PROFILE_WORD)):
            if (
                asks(rf"(?:{owners})(?:['\u2019]s)?\s+{_CARD_FILLER}{word}")
                or asks(rf"{word}\s+(?:of|for|on|about)\s+(?:{objects})(?!['\u2019]s)")
                or asks(rf"{word}\s+{mention}")
            ):
                return kind, member
        if asks(rf"{_ASK_ABOUT}\s+(?:{objects})(?!['\u2019]s)") or (is_author and _WHO_AM_I_RE.search(prompt)):
            return "profile", member
    return None


def format_member_profile(
    target: Any,
    *,
    user_stats: UserStats | None = None,
    memories: Iterable[MemoryRecord] = (),
) -> str:
    """Format a compact, rich text summary of a Discord user/member for the AI."""
    display = getattr(target, "display_name", getattr(target, "name", "unknown"))
    username = getattr(target, "name", "unknown")
    uid = getattr(target, "id", "unknown")
    is_bot = getattr(target, "bot", False)

    parts = [f"Profile for {display} (@{username}, id={uid}" + (", BOT" if is_bot else "") + "):"]

    status = getattr(target, "status", None)
    if status is not None:
        activity = _format_activity(target)
        status_line = f"- Status: {status}"
        if activity:
            status_line += f" | Activity: {activity}"
        parts.append(status_line)

    if getattr(target, "guild", None) is not None or hasattr(target, "voice"):
        parts.append(f"- Voice: {_format_voice_state(target)}")

    created_at = getattr(target, "created_at", None)
    joined_at = getattr(target, "joined_at", None)
    date_bits: list[str] = []
    if created_at is not None and hasattr(created_at, "strftime"):
        date_bits.append(f"Account created: {created_at.strftime('%Y-%m-%d')}")
    if joined_at is not None and hasattr(joined_at, "strftime"):
        date_bits.append(f"Joined server: {joined_at.strftime('%Y-%m-%d')}")
    if date_bits:
        parts.append("- " + " | ".join(date_bits))

    roles = [
        getattr(r, "name", "")
        for r in reversed(list(getattr(target, "roles", ())))
        if not getattr(r, "is_default", lambda: False)() and getattr(r, "name", "") != "@everyone"
    ]
    if roles:
        shown = roles[:12]
        extra = f" (+{len(roles) - 12} more)" if len(roles) > 12 else ""
        parts.append(f"- Roles: {', '.join(shown)}{extra}")

    premium_since = getattr(target, "premium_since", None)
    if premium_since is not None and hasattr(premium_since, "strftime"):
        parts.append(f"- Server booster since: {premium_since.strftime('%Y-%m-%d')}")

    avatar = _avatar_url(target)
    if avatar:
        parts.append(f"- Avatar URL: {avatar}")

    if user_stats is not None:
        parts.append(
            f"- UnCaps memory stats: {user_stats.interaction_count} chats, "
            f"{user_stats.joke_count} jokes/banter, vibe={user_stats.vibe_label}"
        )

    mem_list = list(memories)
    if mem_list:
        parts.append("- Remembered about them:")
        for mem in mem_list[:6]:
            parts.append(f"  * [{mem.kind}] {mem.content}")

    return "\n".join(parts)


def build_avatar_embed(target: Any) -> discord.Embed:
    """Create a clean high-res avatar Discord embed."""
    display = getattr(target, "display_name", getattr(target, "name", "User"))
    username = getattr(target, "name", "user")
    color = getattr(target, "color", discord.Color.blurple())
    if not isinstance(color, discord.Color) or color.value == 0:
        color = discord.Color.blurple()

    embed = discord.Embed(title=f"{display}'s Avatar", color=color)
    avatar = _avatar_url(target)
    if avatar:
        embed.set_image(url=avatar)
        embed.description = f"[Open full resolution]({avatar})"
    else:
        embed.description = "No avatar image available."
    embed.set_footer(text=f"@{username} • ID {getattr(target, 'id', '?')}")
    return embed


def build_profile_embed(
    target: Any,
    *,
    user_stats: UserStats | None = None,
    memories: Sequence[MemoryRecord] = (),
) -> discord.Embed:
    """Create a rich Discord profile embed with status, activity, roles, and learned notes."""
    display = getattr(target, "display_name", getattr(target, "name", "User"))
    username = getattr(target, "name", "user")
    color = getattr(target, "color", discord.Color.blurple())
    if not isinstance(color, discord.Color) or color.value == 0:
        color = discord.Color.blurple()

    status_emoji = {
        discord.Status.online: "🟢 Online",
        discord.Status.idle: "🌙 Idle",
        discord.Status.dnd: "⛔ Do Not Disturb",
        discord.Status.offline: "⚫ Offline",
    }
    status = getattr(target, "status", None)
    status_label = status_emoji.get(status, "⚫ Unknown") if status is not None else "N/A"

    embed = discord.Embed(
        title=f"{display}" + (" [BOT]" if getattr(target, "bot", False) else ""),
        description=f"@{username} • {status_label}",
        color=color,
    )
    avatar = _avatar_url(target)
    if avatar:
        embed.set_thumbnail(url=avatar)

    activity = _format_activity(target)
    if activity:
        embed.add_field(name="Activity", value=activity[:1024], inline=False)

    if getattr(target, "voice", None) is not None or hasattr(target, "voice"):
        embed.add_field(name="Voice Channel", value=_format_voice_state(target), inline=True)

    created_at = getattr(target, "created_at", None)
    if created_at is not None and hasattr(created_at, "strftime"):
        embed.add_field(name="Account Created", value=created_at.strftime("%Y-%m-%d"), inline=True)

    joined_at = getattr(target, "joined_at", None)
    if joined_at is not None and hasattr(joined_at, "strftime"):
        embed.add_field(name="Joined Server", value=joined_at.strftime("%Y-%m-%d"), inline=True)

    roles = [
        getattr(r, "name", "")
        for r in reversed(list(getattr(target, "roles", ())))
        if not getattr(r, "is_default", lambda: False)() and getattr(r, "name", "") != "@everyone"
    ]
    if roles:
        role_text = ", ".join(roles[:12])
        if len(roles) > 12:
            role_text += f" (+{len(roles) - 12} more)"
        embed.add_field(name=f"Roles ({len(roles)})", value=role_text[:1024], inline=False)

    if user_stats is not None:
        embed.add_field(
            name="UnCaps Vibe",
            value=(
                f"{user_stats.vibe_label} • {user_stats.interaction_count} chats "
                f"({user_stats.joke_count} jokes/banter)"
            ),
            inline=False,
        )

    if memories:
        mem_text = "\n".join(f"• [{m.kind}] {m.content}" for m in memories[:5])
        embed.add_field(name="Remembered Notes", value=mem_text[:1024], inline=False)

    embed.set_footer(text=f"ID: {getattr(target, 'id', '?')}")
    return embed


def build_guild_context(
    guild: Any,
    channel: Any | None,
    member: Any | None,
    *,
    prompt: str = "",
    include_details: bool | None = None,
    guild_stats: GuildStats | None = None,
    max_chars: int = 2200,
) -> str:
    """Build a concise, permission-safe Discord server context block.

    Always includes server name and current channel. When `include_details` is True
    (or `prompt` looks server-related), attaches live presence counts, visible
    channels (filtered by the asking user's `view_channel` permission), roles, and
    server metadata.
    """
    guild_name = getattr(guild, "name", "Unknown Server")
    lines: list[str] = [f"Current Discord server: {guild_name}"]

    if channel is not None and getattr(channel, "name", None):
        ch_line = f"Current channel: #{channel.name}"
        topic = getattr(channel, "topic", None)
        if isinstance(topic, str) and topic.strip():
            ch_line += f" (topic: {_truncate_line(topic, _MAX_TOPIC_CHARS)})"
        lines.append(ch_line)

    # Always include the asking member's real-time voice status so the bot never hallucinates VC state.
    if member is not None:
        caller_name = getattr(member, "display_name", getattr(member, "name", "user"))
        lines.append(f"Live voice status for {caller_name}: {_format_voice_state(member)}.")

    want_details = is_server_info_query(prompt) if include_details is None else include_details
    if not want_details:
        if guild_stats is not None and guild_stats.top_keywords:
            top = ", ".join(kw for kw, _ in guild_stats.top_keywords[:5])
            lines.append(f"Server vibe keywords: {top}")
        return "\n".join(lines)

    lines.insert(
        0,
        "Live Discord server snapshot (GROUND TRUTH — trust this over any earlier chat message; "
        "only channels visible to the asking user are listed; NEVER assume someone is in a voice "
        "channel unless explicitly listed in Live voice occupancy / Live voice status below):",
    )

    description = getattr(guild, "description", None)
    if isinstance(description, str) and description.strip():
        lines.append(f"Description: {_truncate_line(description, _MAX_DESC_CHARS)}")

    meta_parts: list[str] = []
    member_count = getattr(guild, "member_count", None)
    if isinstance(member_count, int):
        meta_parts.append(f"Members: {member_count}")
    boost_tier = getattr(guild, "premium_tier", None)
    boost_count = getattr(guild, "premium_subscription_count", None)
    if isinstance(boost_tier, int):
        boost_text = f"Boost level: {boost_tier}"
        if isinstance(boost_count, int):
            boost_text += f" ({boost_count} boosts)"
        meta_parts.append(boost_text)
    created_at = getattr(guild, "created_at", None)
    if created_at is not None and hasattr(created_at, "strftime"):
        meta_parts.append(f"Created: {created_at.strftime('%Y-%m-%d')}")
    owner = getattr(guild, "owner", None)
    owner_name = getattr(owner, "display_name", None) if owner is not None else None
    if owner_name:
        meta_parts.append(f"Owner: {owner_name}")
    if meta_parts:
        lines.append(" | ".join(meta_parts))

    lines.extend(_presence_lines(guild))

    # Fall back to @everyone role if caller isn't a resolved Member so private channels stay hidden.
    viewer = member if isinstance(member, discord.Member) else getattr(guild, "default_role", None)
    lines.extend(_voice_lines(guild, viewer))
    lines.extend(_visible_channels_lines(guild, viewer))

    roles = [
        r
        for r in getattr(guild, "roles", ())
        if not getattr(r, "is_default", lambda: False)()
        and getattr(r, "name", "") != "@everyone"
        and not getattr(r, "managed", False)
    ]
    if roles:
        role_names = [
            getattr(r, "name", "")
            for r in sorted(roles, key=lambda r: getattr(r, "position", 0), reverse=True)
        ]
        shown_roles = role_names[:_MAX_ROLES]
        suffix = f", ... (+{len(role_names) - _MAX_ROLES} more)" if len(role_names) > _MAX_ROLES else ""
        lines.append(f"Roles ({len(roles)}): " + ", ".join(shown_roles) + suffix)

    if guild_stats is not None and guild_stats.total_interactions > 0:
        joke_pct = round((guild_stats.total_jokes / guild_stats.total_interactions) * 100)
        line = (
            f"Server evolution: {guild_stats.total_interactions} chats remembered, "
            f"{guild_stats.memory_count} saved memories, {joke_pct}% jokes/banter"
        )
        if guild_stats.top_keywords:
            line += ", top topics: " + ", ".join(kw for kw, _ in guild_stats.top_keywords[:6])
        lines.append(line)

    result = "\n".join(lines)
    if len(result) > max_chars:
        result = result[: max_chars - 24].rstrip() + "\n...(context truncated)"
    return result
