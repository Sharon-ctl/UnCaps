from __future__ import annotations

from uncaps.patterns import analyze_message, extract_keywords, extract_memory_tags, looks_sensitive


def test_extract_keywords_filters_stopwords_and_duplicates() -> None:
    kw = extract_keywords("The python bot is awesome and Python really likes pizza pizza!")
    assert kw == ("python", "bot", "awesome", "likes", "pizza")


def test_analyze_message_detects_tones_and_intents() -> None:
    joke = analyze_message("bro that's such a skill issue 😂 tell me a joke")
    assert joke.primary_tone == "joke"
    assert joke.is_joke_like is True

    sarcasm = analyze_message("Oh sure, totally a genius move /s")
    assert sarcasm.primary_tone == "sarcasm"
    assert sarcasm.is_joke_like is True

    serious = analyze_message("Real talk, I'm really stressed and overwhelmed today.")
    assert serious.primary_tone == "serious"
    assert serious.is_joke_like is False

    code = analyze_message("Fix this python traceback exception in my api endpoint")
    assert code.primary_tone == "code"

    avatar = analyze_message("show me @alex avatar please", has_user_mentions=True)
    assert avatar.asks_for_avatar is True
    assert avatar.asks_about_user is True

    remember = analyze_message("Remember that my favorite game is Hollow Knight")
    assert remember.asks_to_remember is True
    assert remember.importance_hint >= 4


def test_extract_memory_tags_strips_visible_output_and_filters_secrets() -> None:
    raw = (
        "Got it, I'll remember that! "
        "[[MEM kind=preference importance=4: Sharon loves late-night coding]] "
        "[[MEM kind=fact importance=5: api key is gsk_1234567890abcdefghijklmnop]]"
    )
    cleaned, memories = extract_memory_tags(raw)
    assert "[[MEM" not in cleaned
    assert cleaned == "Got it, I'll remember that!"
    assert memories == [("preference", "Sharon loves late-night coding", 4)]


def test_looks_sensitive() -> None:
    assert looks_sensitive("token gsk_1234567890abcdefghijklmnop")
    assert not looks_sensitive("loves coffee and retro games")
