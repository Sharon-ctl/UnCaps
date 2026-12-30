from __future__ import annotations

from uncaps.storage import MemoryStore


def test_memory_store_deduplicates_and_rejects_secrets() -> None:
    store = MemoryStore(":memory:", max_memories_per_guild=10)
    try:
        assert store.add_memory(1, "hi", kind="fact") is None
        assert store.add_memory(1, "my key is gsk_1234567890abcdefghijklmnop") is None

        m1 = store.add_memory(1, "Alice loves iced coffee", kind="preference", importance=3, user_id=42)
        m2 = store.add_memory(1, "alice   loves iced coffee", kind="preference", importance=5, user_id=42)
        assert m1 is not None and m2 is not None
        assert m1.id == m2.id
        assert m2.importance == 5
        assert m2.hit_count == 1
    finally:
        store.close()


def test_memory_store_search_ranks_by_relevance_and_user() -> None:
    store = MemoryStore(":memory:")
    try:
        store.add_memory(1, "Bob hates pineapple on pizza", kind="preference", importance=3, user_id=10)
        store.add_memory(1, "Alice mains support in Valorant", kind="fact", importance=3, user_id=20)
        store.add_memory(1, "Server inside joke: never push on Friday", kind="joke", importance=4)

        results = store.search_memories(1, "pineapple pizza", user_id=10, limit=2)
        assert results
        assert "pineapple" in results[0].content

        # High-importance lore is still surfaced even when query doesn't share keywords.
        fallback = store.search_memories(1, "random weather chat", limit=3)
        assert any("never push on Friday" in r.content for r in fallback)
    finally:
        store.close()


def test_memory_store_prunes_oldest_lowest_importance() -> None:
    store = MemoryStore(":memory:", max_memories_per_guild=2)
    try:
        store.add_memory(1, "low priority note one", importance=1)
        store.add_memory(1, "very important server lore", importance=5)
        store.add_memory(1, "medium priority note two", importance=3)
        items = store.list_memories(1)
        assert len(items) == 2
        contents = {m.content for m in items}
        assert "low priority note one" not in contents
        assert "very important server lore" in contents
    finally:
        store.close()


def test_memory_store_delete_and_evolving_stats() -> None:
    store = MemoryStore(":memory:")
    try:
        rec = store.add_memory(1, "Temporary note to delete", importance=3)
        assert rec is not None
        assert store.delete_memory(1, rec.id) is True
        assert store.delete_memory(1, rec.id) is False

        store.record_interaction(1, 7, "Sharon", tone="joke", keywords=("memes", "python"))
        store.record_interaction(1, 7, "Sharon", tone="joke", keywords=("memes", "discord"))
        store.record_interaction(1, 7, "Sharon", tone="question", keywords=("python",))

        u_stats = store.get_user_stats(1, 7)
        assert u_stats is not None
        assert u_stats.interaction_count == 3
        assert u_stats.joke_count == 2
        assert u_stats.vibe_label == "joker / banter-heavy"

        g_stats = store.get_guild_stats(1)
        assert g_stats.total_interactions == 3
        assert g_stats.total_jokes == 2
        assert g_stats.top_keywords[0] == ("memes", 2) or g_stats.top_keywords[0] == ("python", 2)

        assert store.get_channel_mode(555) is None
        store.set_channel_mode(555, "on")
        assert store.get_channel_mode(555) == "on"
        store.set_channel_mode(555, "off")
        assert store.get_channel_mode(555) == "off"
    finally:
        store.close()


def test_saving_into_a_full_store_keeps_the_new_memory() -> None:
    store = MemoryStore(":memory:", max_memories_per_guild=2)
    try:
        store.add_memory(1, "first important note", importance=5)
        store.add_memory(1, "second important note", importance=5)
        for importance, content in ((3, "newer ordinary note"), (4, "newer useful note")):
            rec = store.add_memory(1, content, importance=importance)
            assert rec is not None and rec.content == content
        contents = {m.content for m in store.list_memories(1)}
        assert len(contents) == 2 and "newer useful note" in contents
    finally:
        store.close()


def test_memory_store_rejects_passwords_and_codes() -> None:
    store = MemoryStore(":memory:")
    try:
        for text in (
            "my wifi password is hunter2",
            "the OTP is 482913",
            "upi pin 4821",
            "my pin: 9090",
            "netflix passcode 1234",
        ):
            assert store.add_memory(1, text) is None, text
        for text in ("my pin code is 691331", "please pin that message", "spin is fun"):
            assert store.add_memory(1, text) is not None, text
    finally:
        store.close()
