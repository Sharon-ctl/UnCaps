"""Fast, zero-token message pattern analyzer and inline memory-tag parser."""

from __future__ import annotations

import re
from dataclasses import dataclass

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "when", "where", "who", "whom", "why",
        "how", "can", "could", "would", "should", "will", "just", "like", "know", "think",
        "tell", "give", "show", "about", "from", "into", "over", "then", "than", "them",
        "they", "their", "there", "here", "been", "being", "does", "did", "doing", "done",
        "make", "made", "want", "need", "some", "more", "most", "very", "really", "also",
        "only", "yeah", "yep", "nope", "okay", "hey", "hello", "hiya", "lol", "lmao", "bro",
        "dude", "pls", "please", "thanks", "thank", "uncaps", "its", "it's", "i'm", "im",
        "don't", "dont", "cant", "can't", "isnt", "isn't", "whats", "what's", "whos", "who's",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")

_JOKE_RE = re.compile(
    r"(\b(joke|pun|roast|meme|funny|kidding|jk|j/k|sarcasm|sarcastic|bruh|cap|no cap|"
    r"ratio|cooked|skill issue|touch grass|plot twist|knock knock|yo mama|ligma|deez|"
    r"why did the|what do you call|tell me a joke|make me laugh|roast me|roast him|roast her|"
    r"clown|goofy|unhinged|cursed|cope|seethe|based|cringe|sus)\b"
    r"|(/s\b)|😂|🤣|💀|😭|🤡|😏)",
    flags=re.IGNORECASE,
)

_SARCASM_RE = re.compile(
    r"(\b(oh sure|yeah right|totally|genius move|great job|love that for me|big brain|"
    r"what a surprise|obviously|no way really)\b|/s\b|🙄|🙃)",
    flags=re.IGNORECASE,
)

_SERIOUS_RE = re.compile(
    r"\b(depressed|anxious|stressed|overwhelmed|lonely|hurt|grief|breakup|broke up|"
    r"lost my|failed|scared|worried|panic|mental health|advice|seriously|be honest|"
    r"real talk|no jokes|not joking|help me cope|rough day|bad day|exhausted|burnout)\b",
    flags=re.IGNORECASE,
)

_CODE_RE = re.compile(
    r"(```|\b(python|javascript|typescript|rust|golang|java|cpp|sql|html|css|bash|docker|"
    r"traceback|exception|error|bug|debug|compile|syntax|regex|api|endpoint|function|class)\b)",
    flags=re.IGNORECASE,
)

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

_PROFILE_RE = re.compile(
    r"\b(profile|who\s+is|who's|about\s+@?|info\s+on|info\s+about|check\s+out|"
    r"joined\s+server|created|account|status|playing|activity|listening\s+to|spotify|roles\s+of|"
    r"what\s+is\s+.+\s+doing|stalk|inspect|dossier|lookup|my\s+info|my\s+stats|"
    r"about\s+me|what\s+do\s+you\s+know\s+about)\b",
    flags=re.IGNORECASE,
)

_AVATAR_RE = re.compile(
    r"\b(avatar|pfp|profile\s+pic|profile\s+picture|icon|headshot|dp)\b",
    flags=re.IGNORECASE,
)

_REMEMBER_RE = re.compile(
    r"\b(remember\s+that|remember\s+this|don't\s+forget|dont\s+forget|keep\s+in\s+mind|"
    r"note\s+that|save\s+this|my\s+name\s+is|call\s+me|i\s+prefer|i\s+hate|i\s+love|"
    r"my\s+favorite|my\s+favourite|i\s+am\s+a|i'm\s+a|im\s+a|my\s+birthday|i\s+work\s+as|"
    r"we\s+always|inside\s+joke)\b",
    flags=re.IGNORECASE,
)

_RECALL_RE = re.compile(
    r"\b(remember|recall|what\s+did\s+i|do\s+you\s+know|what\s+do\s+you\s+remember|"
    r"last\s+time|earlier|before|history|lore|inside\s+joke|pattern|vibe)\b",
    flags=re.IGNORECASE,
)

_MEMORY_TAG_RE = re.compile(
    r"\[\[\s*MEM\s+kind=([a-z_]+)\s+importance=([1-5])\s*:\s*([^\]]+?)\s*\]\]",
    flags=re.IGNORECASE,
)

_VALID_MEMORY_KINDS = frozenset(
    {"fact", "preference", "joke", "lore", "chat_highlight", "pattern"}
)

_SECRET_LIKE_RE = re.compile(
    r"(sk-[a-zA-Z0-9_-]{16,}|AIza[a-zA-Z0-9_-]{20,}|gsk_[a-zA-Z0-9_-]{16,}|"
    r"csk-[a-zA-Z0-9_-]{16,}|[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{20,})"
)

_TONE_GUIDANCE: dict[str, str] = {
    "serious": (
        "The user seems serious or going through something real. Drop the jokes, "
        "be warm, clear, grounded, and genuinely helpful."
    ),
    "sarcasm": (
        "The user appears to be using sarcasm or dry humor. Acknowledge the irony "
        "cleverly and play along lightly without taking it literally."
    ),
    "joke": (
        "This looks like a joke, meme, roast, or playful banter. Match the energy — "
        "react naturally, comment on the punchline/pattern, riff or banter back, and "
        "don't give a stiff literal textbook reply."
    ),
    "code": (
        "Technical/coding message. Be crisp, accurate, and practical with clean examples; "
        "keep humor minimal unless they invite it."
    ),
    "question": (
        "Direct question. Answer clearly and concisely first; add personality or a witty "
        "comment only where it fits naturally."
    ),
    "casual": (
        "Casual chat. Stay natural, conversational, observant, and concise — feel free "
        "to crack a light joke or notice patterns if the moment fits."
    ),
}


@dataclass(frozen=True, slots=True)
class MessageAnalysis:
    """Lightweight classification of a single incoming Discord message."""

    primary_tone: str
    is_joke_like: bool
    asks_about_server: bool
    asks_about_user: bool
    asks_for_avatar: bool
    asks_to_remember: bool
    asks_about_memory: bool
    keywords: tuple[str, ...]
    importance_hint: int
    tone_guidance: str


def extract_keywords(text: str, *, limit: int = 12) -> tuple[str, ...]:
    """Extract unique lowercase content keywords for memory recall and topic tracking."""
    seen: set[str] = set()
    keywords: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if match in _STOPWORDS or match.isdigit():
            continue
        if match not in seen:
            seen.add(match)
            keywords.append(match)
            if len(keywords) >= limit:
                break
    return tuple(keywords)


def analyze_message(prompt: str, *, has_user_mentions: bool = False) -> MessageAnalysis:
    """Analyze tone, intents, keywords, and approximate importance without an LLM call."""
    text = prompt.strip()
    is_serious = bool(_SERIOUS_RE.search(text))
    is_sarcasm = bool(_SARCASM_RE.search(text))
    is_joke = bool(_JOKE_RE.search(text))
    is_code = bool(_CODE_RE.search(text))
    asks_server = bool(_SERVER_QUERY_RE.search(text))
    asks_avatar = bool(_AVATAR_RE.search(text))
    asks_user = asks_avatar or bool(_PROFILE_RE.search(text)) or (
        has_user_mentions and bool(re.search(r"\b(who|what|when|show|rate|roast|tell|about)\b", text, re.I))
    )
    asks_remember = bool(_REMEMBER_RE.search(text))
    asks_memory = bool(_RECALL_RE.search(text))

    if is_serious:
        tone = "serious"
    elif is_sarcasm:
        tone = "sarcasm"
    elif is_joke:
        tone = "joke"
    elif is_code:
        tone = "code"
    elif "?" in text:
        tone = "question"
    else:
        tone = "casual"

    importance = 1
    if asks_remember:
        importance = 4
    elif is_serious or (is_joke and len(text) >= 24) or len(text) >= 140:
        importance = 3
    elif len(text) >= 50:
        importance = 2

    return MessageAnalysis(
        primary_tone=tone,
        is_joke_like=is_joke or is_sarcasm,
        asks_about_server=asks_server,
        asks_about_user=asks_user,
        asks_for_avatar=asks_avatar,
        asks_to_remember=asks_remember,
        asks_about_memory=asks_memory,
        keywords=extract_keywords(text),
        importance_hint=importance,
        tone_guidance=_TONE_GUIDANCE[tone],
    )


def looks_sensitive(text: str) -> bool:
    """Return True if text looks like an API key, token, or password snippet."""
    return bool(_SECRET_LIKE_RE.search(text))


def extract_memory_tags(text: str) -> tuple[str, list[tuple[str, str, int]]]:
    """Strip inline [[MEM kind=... importance=...: ...]] tags from AI output.

    Returns (cleaned_visible_text, [(kind, content, importance), ...]).
    """
    memories: list[tuple[str, str, int]] = []

    def _collect(match: re.Match[str]) -> str:
        raw_kind = match.group(1).strip().lower()
        kind = raw_kind if raw_kind in _VALID_MEMORY_KINDS else "fact"
        importance = int(match.group(2))
        content = " ".join(match.group(3).split()).strip()
        if 4 <= len(content) <= 240 and not looks_sensitive(content):
            memories.append((kind, content, importance))
        return ""

    cleaned = _MEMORY_TAG_RE.sub(_collect, text)
    # Remove any stray half-formed tags at end of output cleanly.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, memories
