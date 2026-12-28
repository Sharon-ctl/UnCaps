from __future__ import annotations

from uncaps.memory import ConversationMemory


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_memory_add_get_and_reset() -> None:
    mem = ConversationMemory(max_messages=6)
    mem.add_exchange(1, "hi", "hello!")
    assert mem.get_history(1) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
    ]
    assert mem.reset(1) is True
    assert mem.reset(1) is False
    assert mem.get_history(1) == []


def test_memory_trims_by_max_messages_and_drops_orphan_assistant() -> None:
    mem = ConversationMemory(max_messages=3)
    mem.add_exchange(1, "u1", "a1")
    mem.add_exchange(1, "u2", "a2")
    history = mem.get_history(1)
    # Last 3 would be [a1, u2, a2], orphan assistant a1 is stripped -> [u2, a2].
    assert history == [
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]


def test_memory_trims_by_char_budget() -> None:
    mem = ConversationMemory(max_messages=10, max_chars=25)
    mem.add_exchange(1, "first question", "first answer")
    mem.add_exchange(1, "second", "ok")
    history = mem.get_history(1)
    assert history == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "ok"},
    ]


def test_memory_expires_after_ttl() -> None:
    clock = FakeClock()
    mem = ConversationMemory(ttl_seconds=60.0, clock=clock)
    mem.add_exchange(1, "hi", "hey")
    clock.advance(59.9)
    assert len(mem.get_history(1)) == 2
    clock.advance(0.2)
    assert mem.get_history(1) == []
    assert mem.active_conversations == 0


def test_memory_evicts_lru_conversation() -> None:
    mem = ConversationMemory(max_conversations=2)
    mem.add_exchange(1, "u1", "a1")
    mem.add_exchange(2, "u2", "a2")
    # Touch conversation 1 so conversation 2 becomes LRU.
    _ = mem.get_history(1)
    mem.add_exchange(3, "u3", "a3")
    assert mem.get_history(1) != []
    assert mem.get_history(2) == []
    assert mem.get_history(3) != []
