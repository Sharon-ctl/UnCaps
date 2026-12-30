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


def test_only_explicit_requests_count_as_asking_to_remember() -> None:
    for text in (
        "remember that my raid night is Friday",
        "hey uncaps, don't forget I'm vegetarian",
        "can you remember that I am allergic to nuts?",
        "please remember this: code review is on Tuesday",
        "keep in mind my exam is on Monday",
    ):
        assert analyze_message(text).asks_to_remember, text

    for text in (
        "i love this song lol",
        "i hate mondays",
        "call me later",
        "i'm a bit tired",
        "do you remember that time we lost?",
        "remember that time we lost the raid",
        "remember my old nickname?",
        "i remember that song",
    ):
        assert not analyze_message(text).asks_to_remember, text


def test_memory_tags_never_leak_into_the_reply() -> None:
    cleaned, memories = extract_memory_tags(
        "Noted! [[MEM kind=fact importance=4: Bob indexes with arr[0]]]"
    )
    assert (cleaned, memories) == ("Noted!", [("fact", "Bob indexes with arr[0]", 4)])

    cleaned, memories = extract_memory_tags(
        "Nice. [[MEM kind=lore importance=3: the [beta] club meets weekly]]"
    )
    assert (cleaned, memories) == ("Nice.", [("lore", "the [beta] club meets weekly", 3)])

    for broken in (
        "Sure thing. [[MEM kind=fact importance=4: Alice likes",
        "Sure thing. [[MEM kind=fact: no importance]]",
        "Sure thing. [[ME",
    ):
        assert extract_memory_tags(broken) == ("Sure thing.", []), broken


def test_keywords_include_malayalam_words() -> None:
    assert extract_keywords("ഇന്ന് കളി ഉണ്ട്") == ("ഇന്ന്", "കളി", "ഉണ്ട്")
