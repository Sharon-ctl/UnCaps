"""Discord message formatting, sanitization, and code-block-safe chunk splitting."""

from __future__ import annotations

import re

DISCORD_MESSAGE_LIMIT = 2000

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^```([^\s`]*)\s*$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def strip_bot_mention(content: str, bot_id: int) -> str:
    """Remove direct mentions (<@id> or <@!id>) of the bot from message content."""
    pattern = re.compile(rf"<@!?{bot_id}>")
    return pattern.sub("", content).strip()


def sanitize_username(name: str, max_length: int = 32) -> str:
    """Produce a safe single-line display name for prompt attribution."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", name)
    cleaned = cleaned.replace("[", "(").replace("]", ")").replace(":", "")
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return "user"
    return cleaned[:max_length]


def strip_thinking_blocks(text: str) -> str:
    """Strip <think>...</think> reasoning blocks emitted by some open-weight models."""
    if "<think>" not in text.lower():
        return text.strip()
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned if cleaned else text.strip()


def _track_fence_state(lines: list[str], current_lang: str | None) -> str | None:
    lang = current_lang
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if lang is None:
                match = _FENCE_OPEN_RE.match(stripped)
                lang = match.group(1) if match else ""
            elif stripped == "```":
                lang = None
            else:
                # Handles inline toggle rare edge cases conservatively.
                match = _FENCE_OPEN_RE.match(stripped)
                if match:
                    lang = match.group(1)
    return lang


def _find_split_index(text: str, max_len: int) -> int:
    if len(text) <= max_len:
        return len(text)
    window = text[:max_len]
    for sep in ("\n\n", "\n", " "):
        idx = window.rfind(sep)
        if idx > max_len // 3:
            return idx + len(sep)
    return max_len


def split_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Split text into chunks of at most `limit` characters.

    Preserves fenced code blocks by closing them at the end of a chunk and
    reopening them at the start of the next chunk.
    """
    if limit < 20:
        raise ValueError("limit must be at least 20 characters")

    normalized = text.strip()
    if not normalized:
        return ["(empty response)"]

    if len(normalized) <= limit:
        return [normalized]

    chunks: list[str] = []
    remaining = normalized
    open_lang: str | None = None
    closing_overhead = 4  # "\n```"

    while remaining:
        prefix = f"```{open_lang}\n" if open_lang is not None else ""
        # Reserve space for prefix and potential closing fence so chunk never exceeds limit.
        budget = limit - len(prefix) - closing_overhead
        if budget < 1:
            prefix = "```\n"
            budget = limit - len(prefix) - closing_overhead

        if len(prefix) + len(remaining) <= limit:
            candidate = remaining
            remaining = ""
        else:
            split_at = _find_split_index(remaining, budget)
            candidate = remaining[:split_at]
            remaining = remaining[split_at:]

        # Avoid emitting pure whitespace chunks.
        chunk_body = candidate.rstrip()
        if not chunk_body and remaining:
            continue

        new_open_lang = _track_fence_state(chunk_body.splitlines(), open_lang)
        if new_open_lang is not None and remaining:
            chunk = f"{prefix}{chunk_body}\n```"
        else:
            chunk = f"{prefix}{chunk_body}"

        # Final safety clamp (should never trigger, guards edge cases).
        if len(chunk) > limit:
            overflow = chunk[limit:]
            chunk = chunk[:limit]
            remaining = overflow + remaining
            new_open_lang = None

        chunks.append(chunk)
        open_lang = new_open_lang
        if open_lang is None:
            remaining = remaining.lstrip("\n")

    return chunks or ["(empty response)"]
