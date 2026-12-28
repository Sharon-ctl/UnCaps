from __future__ import annotations

from uncaps.formatting import (
    sanitize_username,
    split_message,
    strip_bot_mention,
    strip_thinking_blocks,
)


def test_strip_bot_mention_handles_nickname_syntax() -> None:
    assert strip_bot_mention("<@12345> hello there", 12345) == "hello there"
    assert strip_bot_mention("<@!12345> hello there <@12345>", 12345) == "hello there"
    assert strip_bot_mention("<@99999> hi", 12345) == "<@99999> hi"


def test_sanitize_username() -> None:
    assert sanitize_username("[Admin]:\nAlice\x00") == "(Admin) Alice"
    assert sanitize_username("   ") == "user"
    assert len(sanitize_username("a" * 100, max_length=20)) == 20


def test_strip_thinking_blocks() -> None:
    assert strip_thinking_blocks("<think>secret reasoning</think>\nFinal answer!") == "Final answer!"
    assert strip_thinking_blocks("Plain answer") == "Plain answer"
    # If response is only a think tag, don't return empty string.
    assert strip_thinking_blocks("<think>only thought</think>") == "<think>only thought</think>"


def test_split_message_short_and_empty() -> None:
    assert split_message("hello world") == ["hello world"]
    assert split_message("   ") == ["(empty response)"]


def test_split_message_preserves_fenced_code_blocks() -> None:
    code_lines = [f"print('line {i}')" for i in range(40)]
    text = "Intro\n```python\n" + "\n".join(code_lines) + "\n```\nOutro"
    chunks = split_message(text, limit=200)

    assert len(chunks) > 2
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Every chunk should have balanced triple backticks.
    for chunk in chunks:
        assert chunk.count("```") % 2 == 0
    # Reopened block keeps language tag.
    assert any(chunk.startswith("```python\n") for chunk in chunks[1:])
    assert "Outro" in chunks[-1]


def test_split_message_handles_unbroken_string() -> None:
    text = "x" * 4500
    chunks = split_message(text, limit=2000)
    assert all(len(c) <= 2000 for c in chunks)
    assert "".join(chunks) == text
