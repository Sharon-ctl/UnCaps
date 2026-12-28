"""Bounded, TTL-expiring per-conversation chat history."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(slots=True)
class _ConversationEntry:
    messages: list[ChatMessage] = field(default_factory=list)
    updated_at: float = 0.0


class ConversationMemory:
    """In-memory LRU conversation store with TTL expiry and character-budget trimming."""

    def __init__(
        self,
        max_messages: int = 16,
        max_chars: int = 12000,
        ttl_seconds: float = 1800.0,
        max_conversations: int = 500,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_messages = max_messages
        self._max_chars = max_chars
        self._ttl_seconds = ttl_seconds
        self._max_conversations = max_conversations
        self._clock = clock
        self._store: OrderedDict[int, _ConversationEntry] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._store.items()
            if (now - entry.updated_at) >= self._ttl_seconds
        ]
        for key in expired:
            self._store.pop(key, None)

    def _trim(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if self._max_messages <= 0:
            return []
        trimmed = messages[-self._max_messages :]
        while len(trimmed) > 1 and sum(len(m.content) for m in trimmed) > self._max_chars:
            trimmed.pop(0)
        # Avoid starting history with an orphaned assistant reply.
        while trimmed and trimmed[0].role == "assistant":
            trimmed.pop(0)
        return trimmed

    def get_history(self, conversation_id: int) -> list[dict[str, str]]:
        """Return recent non-expired messages formatted for OpenAI-compatible APIs."""
        if self._max_messages <= 0:
            return []
        now = self._clock()
        self._evict_expired(now)
        entry = self._store.get(conversation_id)
        if entry is None:
            return []
        self._store.move_to_end(conversation_id)
        return [{"role": m.role, "content": m.content} for m in entry.messages]

    def add_exchange(self, conversation_id: int, user_content: str, assistant_content: str) -> None:
        """Persist a completed user/assistant exchange, enforcing size and LRU bounds."""
        if self._max_messages <= 0:
            return
        now = self._clock()
        self._evict_expired(now)

        entry = self._store.get(conversation_id)
        if entry is None:
            entry = _ConversationEntry()
            self._store[conversation_id] = entry
        else:
            self._store.move_to_end(conversation_id)

        entry.messages.append(ChatMessage(role="user", content=user_content))
        entry.messages.append(ChatMessage(role="assistant", content=assistant_content))
        entry.messages = self._trim(entry.messages)
        entry.updated_at = now

        while len(self._store) > self._max_conversations:
            self._store.popitem(last=False)

    def reset(self, conversation_id: int) -> bool:
        """Clear history for a conversation. Returns True if history existed."""
        return self._store.pop(conversation_id, None) is not None

    @property
    def active_conversations(self) -> int:
        self._evict_expired(self._clock())
        return len(self._store)
