from __future__ import annotations

from uncaps.engagement import ConversationTracker, contains_trigger_name, decide_engagement


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_contains_trigger_name() -> None:
    assert contains_trigger_name("hey uncaps tell me a joke", ("uncaps", "ai"))
    assert contains_trigger_name("UnCaps?", ("uncaps", "ai"))
    assert contains_trigger_name("hey ai what is python", ("uncaps", "ai"))
    assert contains_trigger_name("ai explain recursion", ("uncaps", "ai"))
    assert not contains_trigger_name("I'm studying AI right now", ("uncaps", "ai"))
    assert not contains_trigger_name("my uncapped limits", ("uncaps", "ai"))
    assert not contains_trigger_name("just chatting normally", ("uncaps", "ai"))


def test_decide_engagement_direct_and_name_triggers() -> None:
    d_dm = decide_engagement(
        content="yo",
        channel_mode="off",
        is_dm=True,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_dm.should_respond is True

    d_name = decide_engagement(
        content="hey uncaps what's up",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_name.should_respond is True
    assert d_name.reason == "named_bot"

    # Off mode ignores name calls.
    d_off = decide_engagement(
        content="hey uncaps what's up",
        channel_mode="off",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_off.should_respond is False


def test_decide_engagement_smart_followup_and_interruption() -> None:
    clock = FakeClock()
    tracker = ConversationTracker(followup_window_seconds=120.0, clock=clock)
    tracker.mark_bot_replied(1, 10, "Nope, you're not in any voice channel right now.")

    # Follow-up question without @mention succeeds immediately.
    clock.advance(8.0)
    d1 = decide_engagement(
        content="what about General?",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
        other_member_names=("Alex",),
        author_names=("Sharon",),
    )
    assert d1.should_respond is True

    # Ambient filler is skipped.
    d_filler = decide_engagement(
        content="lol 😂",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
    )
    assert d_filler.should_respond is False

    # Addressing another human member skips.
    d_other = decide_engagement(
        content="Alex hop into voice",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
        other_member_names=("Alex",),
        author_names=("Sharon",),
    )
    assert d_other.should_respond is False

    # Farewell ends the session cleanly.
    d_bye = decide_engagement(
        content="thanks uncaps",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
    )
    assert d_bye.should_respond is False
    assert d_bye.end_session is True

    # Another user speaking suppresses ambiguous non-question banter,
    # but a question referencing the bot's topic still gets answered.
    tracker.mark_other_message(1, speaker_user_id=99)
    clock.advance(50.0)
    d_ambig = decide_engagement(
        content="crazy stuff man",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
    )
    assert d_ambig.should_respond is False

    d_topic_q = decide_engagement(
        content="Wait which voice channel is empty?",
        channel_mode="smart",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=tracker.get_active(1, 10),
    )
    assert d_topic_q.should_respond is True

    # Expires after followup_window_seconds.
    clock.advance(121.0)
    assert tracker.get_active(1, 10) is None


def test_decide_engagement_mode_on_and_other_bot_commands() -> None:
    d_cmd = decide_engagement(
        content="!play despacito",
        channel_mode="on",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_cmd.should_respond is False

    d_on = decide_engagement(
        content="who won the match last night",
        channel_mode="on",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=False,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_on.should_respond is True
    assert d_on.reason == "mode_on"

    d_mention_other = decide_engagement(
        content="check this out",
        channel_mode="on",
        is_dm=False,
        mentions_bot=False,
        mentions_other_user=True,
        reply_to_bot=False,
        reply_to_other_user=False,
        trigger_names=("uncaps",),
        session=None,
    )
    assert d_mention_other.should_respond is False


def test_ai_only_counts_when_the_bot_is_addressed() -> None:
    names = ("uncaps", "ai")
    for text in (
        "AI is taking all the jobs",
        "AI art is cool",
        "ai tools keep getting better",
        "AI will replace us",
    ):
        assert not contains_trigger_name(text, names), text
    for text in ("ai, what's up", "ai?", "ai can you help me", "ok ai explain this", "thoughts, ai?"):
        assert contains_trigger_name(text, names), text
