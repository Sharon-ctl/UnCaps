"""Smart hands-free engagement detection ("is the user talking to UnCaps?")."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .patterns import extract_keywords

ChannelMode = Literal["smart", "on", "off"]

_STOP_PHRASES_RE = re.compile(
    r"^(?:thanks?|thank\s+you|ty|bye|goodbye|cya|see\s+ya|stop|never\s*mind|nvm|gtg|brb|afk|done|quiet|shh|shush)(?:\s+uncaps)?[!.\s]*$",
    flags=re.IGNORECASE,
)

_FILLER_TOKEN = (
    r"(?:lol+|lmao+|lmfao+|rofl+|haha+|hehe+|xd+|gg+|wp+|rip|oof|bruh|fr+|ngl|"
    r"ok+|okay|kk+|k|nice|cool|bet|damn|wild|crazy|true|same|mood|real|facts|"
    r"valid|pog|w|l|f|😭+|😂+|🤣+|💀+|👍+|🙏+|🔥+)"
)
_AMBIENT_FILLER_RE = re.compile(
    rf"^{_FILLER_TOKEN}(?:[\s!.,]+{_FILLER_TOKEN}){{0,2}}[!.\s]*$",
    flags=re.IGNORECASE,
)

_FOLLOWUP_START_RE = re.compile(
    r"^(?:no+|nope|nah|yes+|yeah+|yep|yup|but|wait|hold\s+on|also|and|so|well|actually|"
    r"really|seriously|what\s+about|how\s+about|tell\s+me|show\s+me|check|explain|fix|"
    r"why|how|what|when|where|who|which|can\s+you|could\s+you|would\s+you|will\s+you|"
    r"do\s+you|are\s+you|am\s+i|is\s+it|did\s+i|don't|dont|my\b|ok\s+\w|alright\s+\w|"
    r"continue|more|again|elaborate|example|meaning|wdym|fr\?|huh|hmm|still)\b",
    flags=re.IGNORECASE,
)

_OTHER_BOT_PREFIX_RE = re.compile(r"^[!$%^&~><.;:][a-zA-Z0-9_]+")
_IMMEDIATE_WINDOW_SECONDS = 45.0
_MAX_TRACKED_SESSIONS = 2000


@dataclass(slots=True)
class _SessionState:
    last_bot_reply_at: float
    last_bot_keywords: frozenset[str]
    other_user_spoke: bool = False


@dataclass(frozen=True, slots=True)
class EngagementDecision:
    """Result of checking whether UnCaps should respond to a message."""

    should_respond: bool
    reason: str
    end_session: bool = False


class ConversationTracker:
    """Tracks short-lived (channel, user) active conversation sessions with UnCaps."""

    def __init__(
        self,
        followup_window_seconds: float = 120.0,
        *,
        max_sessions: int = _MAX_TRACKED_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window = followup_window_seconds
        self._max_sessions = max_sessions
        self._clock = clock
        self._sessions: OrderedDict[tuple[int, int], _SessionState] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [
            key
            for key, state in self._sessions.items()
            if (now - state.last_bot_reply_at) > self._window
        ]
        for key in expired:
            self._sessions.pop(key, None)

    def mark_bot_replied(self, channel_id: int, user_id: int, reply_text: str) -> None:
        """Open or refresh a natural follow-up window for `(channel_id, user_id)`."""
        if self._window <= 0:
            return
        now = self._clock()
        self._evict_expired(now)
        key = (channel_id, user_id)
        keywords = frozenset(extract_keywords(reply_text, limit=18))
        self._sessions[key] = _SessionState(
            last_bot_reply_at=now,
            last_bot_keywords=keywords,
            other_user_spoke=False,
        )
        self._sessions.move_to_end(key)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)

    def mark_other_message(self, channel_id: int, speaker_user_id: int) -> None:
        """Note that someone else spoke in `channel_id` so interrupted threads are detected."""
        now = self._clock()
        self._evict_expired(now)
        for (ch_id, uid), state in self._sessions.items():
            if ch_id == channel_id and uid != speaker_user_id:
                state.other_user_spoke = True

    def end_session(self, channel_id: int, user_id: int) -> None:
        self._sessions.pop((channel_id, user_id), None)

    def get_active(self, channel_id: int, user_id: int) -> tuple[float, frozenset[str], bool] | None:
        """Return (age_seconds, last_bot_keywords, other_user_spoke) if active, else None."""
        if self._window <= 0:
            return None
        now = self._clock()
        self._evict_expired(now)
        state = self._sessions.get((channel_id, user_id))
        if state is None:
            return None
        age = max(0.0, now - state.last_bot_reply_at)
        return age, state.last_bot_keywords, state.other_user_spoke


# "ai" is also an ordinary word ("AI is everywhere"), so it only counts when the
# message is clearly aimed at the bot: "hey ai ...", "ai, ...", "ai what is ...".
AI_ADDRESS_PATTERN = (
    r"^(?:(?:hey|hi|yo|ok|okay)[\s,]+ai(?!\w)[\s,.:;!?-]*"
    r"|ai(?:\s*[,:!?]+\s*|\s*$)"
    r"|ai\s+(?=(?:what|who|why|how|where|tell|show|give|help|explain|write|make|please|pls|"
    r"(?:can|could|will|would)\s+(?:you|u))(?!\w)))"
)


def contains_trigger_name(text: str, trigger_names: Iterable[str]) -> bool:
    """Return True if the message addresses the bot by one of its names.

    Short generic names like "ai" only match when directly addressing the bot
    (e.g., "hey ai ...", "ai what is ...", "..., ai?"), avoiding false positives
    in normal sentences like "I love AI art".
    """
    for name in trigger_names:
        cleaned = name.strip().lower()
        if len(cleaned) < 2:
            continue
        escaped = re.escape(cleaned)
        if cleaned == "ai":
            if re.search(
                rf"(?:{AI_ADDRESS_PATTERN}|,\s*ai[?!.\s]*$)",
                text,
                flags=re.IGNORECASE,
            ):
                return True
        elif len(cleaned) >= 3 and re.search(
            rf"(?<![\w@]){escaped}(?!\w)",
            text,
            flags=re.IGNORECASE,
        ):
            return True
    return False


def _starts_with_other_member_name(
    text: str,
    member_names: Sequence[str],
    author_names: set[str],
    trigger_names_lower: set[str],
) -> bool:
    lowered = text.lower().lstrip()
    for raw in member_names:
        name = raw.strip().lower()
        if len(name) < 3 or name in author_names or name in trigger_names_lower:
            continue
        if re.match(rf"^{re.escape(name)}(?:[,:\s]|$)", lowered):
            return True
    return False


def decide_engagement(
    *,
    content: str,
    channel_mode: ChannelMode,
    is_dm: bool,
    mentions_bot: bool,
    mentions_other_user: bool,
    reply_to_bot: bool,
    reply_to_other_user: bool,
    trigger_names: Sequence[str],
    session: tuple[float, frozenset[str], bool] | None,
    other_member_names: Sequence[str] = (),
    author_names: Sequence[str] = (),
) -> EngagementDecision:
    """Decide whether UnCaps should respond to an incoming Discord message."""
    text = content.strip()
    if not text:
        return EngagementDecision(mentions_bot or reply_to_bot or is_dm, "empty_direct")

    if is_dm:
        return EngagementDecision(True, "dm")
    if mentions_bot:
        return EngagementDecision(True, "mention")
    if reply_to_bot:
        return EngagementDecision(True, "reply_to_bot")

    # Never hijack explicit commands meant for other bots (e.g., !play, !ban).
    if _OTHER_BOT_PREFIX_RE.match(text):
        return EngagementDecision(False, "other_bot_command")

    # Strict off mode: only mentions, direct replies, and slash commands.
    if channel_mode == "off":
        return EngagementDecision(False, "mode_off")

    named_bot = contains_trigger_name(text, trigger_names)
    if named_bot:
        if _STOP_PHRASES_RE.match(text):
            return EngagementDecision(False, "farewell_with_name", end_session=True)
        return EngagementDecision(True, "named_bot")

    # If explicitly talking to another human, stay out of it.
    if reply_to_other_user:
        return EngagementDecision(False, "reply_to_other")
    if mentions_other_user:
        return EngagementDecision(False, "mentions_other")

    # Dedicated auto-chat channel: respond to natural messages (skip ambient filler only? No, respond naturally except other-bot commands/mentions).
    if channel_mode == "on":
        if _STOP_PHRASES_RE.match(text):
            return EngagementDecision(False, "mode_on_stop", end_session=True)
        return EngagementDecision(True, "mode_on")

    # Smart mode: natural follow-up detection inside an active (channel, user) session.
    if session is None:
        return EngagementDecision(False, "no_active_session")

    if _STOP_PHRASES_RE.match(text):
        return EngagementDecision(False, "session_ended", end_session=True)

    if _AMBIENT_FILLER_RE.match(text):
        return EngagementDecision(False, "ambient_filler")

    author_set = {n.strip().lower() for n in author_names if n.strip()}
    trigger_set = {n.strip().lower() for n in trigger_names if n.strip()}
    if _starts_with_other_member_name(text, other_member_names, author_set, trigger_set):
        return EngagementDecision(False, "addressed_other_member")

    age_seconds, last_bot_keywords, other_user_spoke = session
    has_question = "?" in text
    starts_like_followup = bool(_FOLLOWUP_START_RE.match(text))
    msg_keywords = set(extract_keywords(text, limit=12))
    topic_overlap = bool(msg_keywords & last_bot_keywords)

    # Very strong follow-up signals work even if someone else briefly spoke in the channel.
    if has_question and (topic_overlap or starts_like_followup or not other_user_spoke):
        return EngagementDecision(True, "followup_question")
    if topic_overlap and not other_user_spoke:
        return EngagementDecision(True, "followup_topic")
    if starts_like_followup and not other_user_spoke:
        return EngagementDecision(True, "followup_phrase")
    if not other_user_spoke and age_seconds <= _IMMEDIATE_WINDOW_SECONDS and len(text) >= 4:
        return EngagementDecision(True, "immediate_followup")

    return EngagementDecision(False, "not_for_bot")
