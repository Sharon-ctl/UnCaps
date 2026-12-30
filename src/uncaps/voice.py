"""Voice channel session manager, pure-Python VAD/WAV pipeline, wake-word filter, and STT client."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import math
import re
import struct
import time
import wave
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import discord
import httpx
from pydantic import SecretStr

from .engagement import AI_ADDRESS_PATTERN

logger = logging.getLogger("uncaps.voice")

# Join/leave only count as a command to the bot, so the whole message has to be one:
# "join my vc" does, "how do i join the call on zoom?" does not.
_VOICE_TARGET = r"(?:(?:my|the|this|our)\s+)?(?:vc|voice(?:\s+(?:channel|chat))?|call)(?!\w)"
_REQUEST = (
    r"(?:(?:(?:can|could|would|will)\s+(?:you|u)|i\s+(?:want|need)\s+(?:you|u)\s+to)\s+)?"
    r"(?:(?:please|pls|plz)\s+)?"
)
_ASKED = r"(?:can|could|would|will)\s+(?:you|u)\s+(?:(?:please|pls|plz)\s+)?"
_TAIL = (
    r"(?:\s+(?:with\s+(?:me|us)|rn|now|here|too|please|pls|plz|bro|dude))*"
    r"(?:\s*(?:[?!.,]|and(?!\w)).*)?\s*$"
)
_VOICE_JOIN_RE = re.compile(
    rf"(?:{_REQUEST}(?:"
    r"(?:(?:come\s+(?:and\s+)?)?(?:join|hop\s+in(?:to)?|get\s+in(?:to)?|enter|connect\s+to)"
    rf"|come\s+(?:to|in(?:to)?|on))(?:\s+(?:me|us))?(?:\s+(?:in|on|to))?\s+{_VOICE_TARGET}"
    r"|(?:come\s+)?join\s+(?:me|us)(?!\w)|(?:come\s+)?hop\s+in(?!\w))"
    rf"|{_ASKED}(?:join|hop\s+in|come\s+in)(?!\w)(?:\s+(?:me|us))?)" + _TAIL,
    flags=re.IGNORECASE,
)
_VOICE_LEAVE_RE = re.compile(
    rf"(?:{_REQUEST}(?:leave|disconnect(?:\s+from)?|exit|hop\s+out(?:\s+of)?|get\s+out(?:\s+of)?|quit)"
    rf"\s+{_VOICE_TARGET}|{_ASKED}(?:leave|disconnect)(?!\w))" + _TAIL,
    flags=re.IGNORECASE,
)
_LEAD_WORDS = ("hey", "hi", "yo", "ok", "okay", "so", "and", "please", "pls", "plz", "bro", "dude")

# Common Whisper phonetic transcriptions for "UnCaps" when spoken aloud.
_WAKE_ALIASES: dict[str, tuple[str, ...]] = {
    "uncaps": ("uncaps", "un caps", "uncap", "on caps", "on caps ai", "encaps"),
    "hey uncaps": ("hey uncaps", "hey un caps", "hey uncap", "hey on caps", "hi uncaps", "ok uncaps", "okay uncaps", "yo uncaps"),
    "uncaps ai": ("uncaps ai", "un caps ai", "uncaps a.i.", "uncaps a i", "on caps ai"),
    "ai": ("hey ai", "hi ai", "ok ai", "okay ai", "yo ai", "ai"),
}

# Some mis-hearings are ordinary words ("turn on caps lock"), so they only count
# at the very start of what was said.
_START_ONLY_ALIASES = frozenset({"uncap", "hey uncap", "on caps", "hey on caps", "on caps ai", "encaps"})

_WHISPER_HALLUCINATIONS = frozenset(
    {
        "thank you.",
        "thank you",
        "thanks for watching!",
        "thanks for watching.",
        "you",
        "bye.",
        "bye",
        ".",
        "...",
    }
)


def detect_voice_intent(prompt: str, names: Sequence[str] = ("uncaps", "ai")) -> str | None:
    """Return 'join', 'leave', or None for natural-language VC control requests.

    ``names`` are what the bot is called; they may appear before or after the command.
    """
    lead = "|".join(map(re.escape, (*_LEAD_WORDS, *names)))
    text = re.sub(rf"^\W*(?:(?:{lead})(?!\w)\W*)*", "", prompt.strip(), flags=re.IGNORECASE)
    if names:
        called = "|".join(map(re.escape, names))
        text = re.sub(rf"(?:[\s,]+(?:{called}))+(?=[?!.\s]*$)", "", text, flags=re.IGNORECASE)
    if _VOICE_JOIN_RE.match(text):
        return "join"
    if _VOICE_LEAVE_RE.match(text):
        return "leave"
    return None


def match_and_strip_wake_word(
    transcript: str,
    wake_words: Sequence[str],
) -> tuple[bool, str]:
    """Check whether spoken text addresses UnCaps and strip the wake phrase.

    Handles common Whisper variants (e.g., "un caps", "hey on caps") and prevents
    false positives when short words like "ai" appear mid-sentence.
    """
    text = " ".join(transcript.split()).strip()
    if not text:
        return False, ""

    candidates: list[str] = []
    seen: set[str] = set()
    for word in wake_words:
        lower = word.strip().lower()
        if not lower:
            continue
        for alias in _WAKE_ALIASES.get(lower, (lower,)):
            if alias not in seen:
                seen.add(alias)
                candidates.append(alias)
    # Match longest phrases first so "hey uncaps ai" beats "uncaps" / "ai".
    candidates.sort(key=len, reverse=True)

    for phrase in candidates:
        escaped = re.escape(phrase)
        if phrase == "ai":
            pattern = re.compile(AI_ADDRESS_PATTERN, flags=re.IGNORECASE)
        elif phrase in _START_ONLY_ALIASES:
            pattern = re.compile(
                rf"^(?:hey|hi|yo|ok|okay)?[\s,]*{escaped}(?!\s+lock\b)(?:[\s,.:;!?-]+|$)",
                flags=re.IGNORECASE,
            )
        else:
            pattern = re.compile(
                rf"(?:^(?:hey|hi|yo|ok|okay)?[\s,]*{escaped}(?:[\s,.:;!?-]+|$)|\b{escaped}\b[\s,.:;!?-]*)",
                flags=re.IGNORECASE,
            )
        match = pattern.search(text)
        if match:
            stripped = (text[: match.start()] + " " + text[match.end() :]).strip()
            stripped = stripped.lstrip(",.:;!?- ").strip()
            return True, stripped

    return False, text


def pcm_rms(pcm_bytes: bytes) -> float:
    """Compute RMS energy of 16-bit signed little-endian PCM bytes (stdlib only)."""
    sample_count = len(pcm_bytes) // 2
    if sample_count <= 0:
        return 0.0
    # Unpack a strided slice for speed on 48kHz stereo frames.
    step = 4 if sample_count > 1024 else 1
    usable_bytes = sample_count * 2
    total_sq = 0.0
    counted = 0
    for offset in range(0, usable_bytes, 2 * step):
        sample = struct.unpack_from("<h", pcm_bytes, offset)[0]
        total_sq += sample * sample
        counted += 1
    return math.sqrt(total_sq / counted) if counted else 0.0


def pcm_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
    sample_width: int = 2,
) -> bytes:
    """Encode raw PCM audio bytes into an in-memory WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass(slots=True)
class _SpeakerBuffer:
    user_id: int
    pcm: bytearray = field(default_factory=bytearray)
    started_at: float = 0.0
    last_voice_at: float = 0.0
    has_speech: bool = False


class VoiceUtteranceBuffer:
    """Segments multi-speaker raw PCM streams into per-user utterances."""

    def __init__(
        self,
        *,
        sample_rate: int = 48000,
        channels: int = 2,
        sample_width: int = 2,
        energy_threshold: float = 450.0,
        silence_seconds: float = 1.1,
        min_utterance_seconds: float = 0.6,
        max_utterance_seconds: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width = sample_width
        self._bytes_per_sec = sample_rate * channels * sample_width
        self._energy_threshold = energy_threshold
        self._silence_seconds = silence_seconds
        self._min_bytes = int(min_utterance_seconds * self._bytes_per_sec)
        self._max_bytes = int(max_utterance_seconds * self._bytes_per_sec)
        self._clock = clock
        self._buffers: dict[int, _SpeakerBuffer] = {}

    def push_pcm(self, user_id: int, pcm_chunk: bytes) -> bytes | None:
        """Feed PCM bytes for `user_id`; returns completed PCM utterance when ready."""
        if not pcm_chunk:
            return None
        now = self._clock()
        energy = pcm_rms(pcm_chunk)
        buf = self._buffers.get(user_id)

        if energy >= self._energy_threshold:
            if buf is None:
                buf = _SpeakerBuffer(user_id=user_id, started_at=now, last_voice_at=now, has_speech=True)
                self._buffers[user_id] = buf
            buf.pcm.extend(pcm_chunk)
            buf.last_voice_at = now
            buf.has_speech = True
            if len(buf.pcm) >= self._max_bytes:
                return self._pop_if_valid(user_id)
            return None

        # Silence frame
        if buf is None or not buf.has_speech:
            return None
        buf.pcm.extend(pcm_chunk)
        if (now - buf.last_voice_at) >= self._silence_seconds or len(buf.pcm) >= self._max_bytes:
            return self._pop_if_valid(user_id)
        return None

    def flush_stale(self) -> list[tuple[int, bytes]]:
        """Finalize any buffered utterances whose speaker stopped sending packets."""
        now = self._clock()
        ready: list[tuple[int, bytes]] = []
        for uid in list(self._buffers):
            buf = self._buffers[uid]
            if (now - buf.last_voice_at) >= self._silence_seconds:
                data = self._pop_if_valid(uid)
                if data is not None:
                    ready.append((uid, data))
        return ready

    def _pop_if_valid(self, user_id: int) -> bytes | None:
        buf = self._buffers.pop(user_id, None)
        if buf is None or len(buf.pcm) < self._min_bytes:
            return None
        return bytes(buf.pcm)


@dataclass(frozen=True, slots=True)
class VoiceCapabilities:
    """Honest runtime status of optional Discord voice-receive dependencies."""

    has_nacl: bool
    has_opus: bool
    has_voice_recv: bool
    has_davey: bool
    has_stt: bool

    @property
    def can_join(self) -> bool:
        return self.has_nacl

    @property
    def can_listen_live(self) -> bool:
        return self.has_nacl and self.has_opus and self.has_voice_recv and self.has_stt

    def missing_for_live_stt(self) -> list[str]:
        missing: list[str] = []
        if not self.has_nacl:
            missing.append("PyNaCl (`pip install -e '.[voice]'`)")
        if not self.has_opus:
            missing.append("system `libopus` (`sudo apt install libopus0`)")
        if not self.has_voice_recv:
            missing.append("`discord-ext-voice-recv` (`pip install -e '.[voice]'`)")
        if not self.has_davey:
            missing.append("`davey` (for Discord DAVE E2EE voice decryption)")
        if not self.has_stt:
            missing.append("STT API key (`GROQ_API_KEY` or `STT_API_KEY`)")
        return missing


def detect_voice_capabilities(*, has_stt: bool) -> VoiceCapabilities:
    """Probe installed optional packages and native opus library without crashing."""
    has_nacl = importlib.util.find_spec("nacl") is not None
    has_voice_recv = importlib.util.find_spec("discord.ext.voice_recv") is not None
    has_davey = importlib.util.find_spec("davey") is not None
    has_opus = discord.opus.is_loaded()
    if not has_opus:
        try:
            discord.opus._load_default()
            has_opus = discord.opus.is_loaded()
        except Exception:
            has_opus = False
    return VoiceCapabilities(
        has_nacl=has_nacl,
        has_opus=has_opus,
        has_voice_recv=has_voice_recv,
        has_davey=has_davey,
        has_stt=has_stt,
    )


class SpeechToTextClient:
    """Async OpenAI-compatible Whisper transcription client (works with Groq free tier)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr,
        model: str = "whisper-large-v3-turbo",
        language: str = "en",
        timeout_seconds: float = 25.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/audio/transcriptions"
        self._api_key = api_key
        self._model = model
        self._language = language.strip()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def transcribe_wav(self, wav_bytes: bytes) -> str:
        """Transcribe WAV bytes and return clean text (empty string on silence/hallucination)."""
        headers = {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}
        data: dict[str, str] = {"model": self._model, "response_format": "json"}
        if self._language:
            data["language"] = self._language
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        try:
            resp = await self._client.post(self._url, headers=headers, data=data, files=files)
        except httpx.HTTPError as exc:
            logger.warning("STT request failed: %s", type(exc).__name__)
            return ""
        if resp.status_code != 200:
            logger.warning("STT returned HTTP %s", resp.status_code)
            return ""
        try:
            payload = resp.json()
        except ValueError:
            return ""
        text = str(payload.get("text", "")).strip()
        if text.lower() in _WHISPER_HALLUCINATIONS:
            return ""
        return text


class VoiceSessionManager:
    """Manages guild voice connections, auto-leave timers, VC text chat binding, and wake words."""

    def __init__(
        self,
        *,
        wake_words: Sequence[str],
        followup_window_seconds: float = 30.0,
        empty_leave_seconds: float = 30.0,
        silence_seconds: float = 1.1,
        min_utterance_seconds: float = 0.6,
        max_utterance_seconds: float = 20.0,
        energy_threshold: float = 450.0,
        stt_client: SpeechToTextClient | None = None,
        on_transcript: Callable[[int, int, int, str], Awaitable[None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._wake_words = tuple(wake_words)
        self._followup_window = followup_window_seconds
        self._empty_leave_seconds = empty_leave_seconds
        self._silence_seconds = silence_seconds
        self._min_utterance_seconds = min_utterance_seconds
        self._max_utterance_seconds = max_utterance_seconds
        self._energy_threshold = energy_threshold
        self._stt = stt_client
        self._on_transcript = on_transcript
        self._clock = clock

        self._active_vc_channels: dict[int, int] = {}  # guild_id -> voice channel id
        self._voice_clients: dict[int, Any] = {}  # guild_id -> VoiceClient
        self._empty_tasks: dict[int, asyncio.Task[None]] = {}
        self._flush_tasks: dict[int, asyncio.Task[None]] = {}
        self._buffers: dict[int, VoiceUtteranceBuffer] = {}
        self._active_speakers: dict[tuple[int, int], float] = {}  # (vc_id, user_id) -> expires_at
        self._listening_guilds: set[int] = set()

    @property
    def capabilities(self) -> VoiceCapabilities:
        return detect_voice_capabilities(has_stt=self._stt is not None)

    def active_vc_id(self, guild_id: int) -> int | None:
        return self._active_vc_channels.get(guild_id)

    def is_listening(self, guild_id: int) -> bool:
        return guild_id in self._listening_guilds

    def should_handle_transcript(self, vc_channel_id: int, user_id: int, transcript: str) -> tuple[bool, str]:
        """Filter multi-speaker voice transcripts using wake words and short per-user follow-up."""
        text = " ".join(transcript.split()).strip()
        if not text:
            return False, ""
        now = self._clock()
        key = (vc_channel_id, user_id)
        woke, stripped = match_and_strip_wake_word(text, self._wake_words)
        if woke:
            self._active_speakers[key] = now + self._followup_window
            return True, stripped or "Hey!"

        expires_at = self._active_speakers.get(key, 0.0)
        if expires_at > now:
            self._active_speakers[key] = now + self._followup_window
            return True, text

        return False, ""

    async def join(self, voice_channel: Any) -> tuple[bool, str]:
        """Join or move into `voice_channel`, attaching live voice receive when supported."""
        caps = self.capabilities
        if not caps.can_join:
            return (
                False,
                "Voice support needs `PyNaCl` installed (`pip install -e '.[voice]'`).",
            )

        guild = voice_channel.guild
        guild_id = guild.id
        existing = self._voice_clients.get(guild_id) or getattr(guild, "voice_client", None)
        use_voice_recv = caps.has_voice_recv

        try:
            if existing is not None and getattr(existing, "is_connected", lambda: False)():
                if getattr(existing, "channel", None) and existing.channel.id == voice_channel.id:
                    self._active_vc_channels[guild_id] = voice_channel.id
                    return True, f"Already in **{voice_channel.name}**!"
                await existing.move_to(voice_channel)
                vc = existing
            else:
                if use_voice_recv:
                    from discord.ext import voice_recv  # type: ignore[import-not-found]

                    vc = await voice_channel.connect(cls=voice_recv.VoiceRecvClient, self_deaf=False)
                else:
                    vc = await voice_channel.connect(self_deaf=False)
        except Exception as exc:
            logger.exception("Failed to join voice channel %s", voice_channel.id)
            return False, f"Couldn't join **{voice_channel.name}**: `{type(exc).__name__}`."

        self._cancel_task(self._empty_tasks, guild_id)
        self._voice_clients[guild_id] = vc
        self._active_vc_channels[guild_id] = voice_channel.id

        # Attach live speech receive pipeline if all required deps + STT are available.
        if caps.can_listen_live and caps.has_davey and self._stt is not None and self._on_transcript is not None:
            started = self._start_listening(guild_id, voice_channel.id, vc)
            if started:
                self._listening_guilds.add(guild_id)
                return (
                    True,
                    f"Joined **{voice_channel.name}** and listening live! "
                    "Say **\"Hey UnCaps\"**, **\"UnCaps\"**, or **\"AI\"** — or just type right here in the VC chat.",
                )

        missing = caps.missing_for_live_stt()
        detail = ", ".join(missing) if missing else "voice receive adapter"
        return (
            True,
            f"Joined **{voice_channel.name}**! I'll respond hands-free right here in this VC's text chat.\n"
            f"*(Live voice-to-text listening isn't active yet — missing: {detail}.)*",
        )

    def _start_listening(self, guild_id: int, vc_channel_id: int, vc: Any) -> bool:
        try:
            from discord.ext import voice_recv  # type: ignore[import-not-found]
        except ImportError:
            return False

        loop = asyncio.get_running_loop()
        buf = VoiceUtteranceBuffer(
            energy_threshold=self._energy_threshold,
            silence_seconds=self._silence_seconds,
            min_utterance_seconds=self._min_utterance_seconds,
            max_utterance_seconds=self._max_utterance_seconds,
            clock=self._clock,
        )
        self._buffers[guild_id] = buf
        manager = self

        class _UnCapsSink(voice_recv.AudioSink):  # type: ignore[misc]
            def wants_opus(self) -> bool:
                return False

            def write(self, user: Any, data: Any) -> None:
                if user is None or getattr(user, "bot", False):
                    return
                pcm = getattr(data, "pcm", None)
                if not pcm:
                    return
                finished = buf.push_pcm(user.id, pcm)
                if finished is not None:
                    asyncio.run_coroutine_threadsafe(
                        manager._transcribe_and_dispatch(guild_id, vc_channel_id, user.id, finished),
                        loop,
                    )

            def cleanup(self) -> None:
                return None

        try:
            vc.listen(_UnCapsSink())
        except Exception:
            logger.exception("Failed to start voice listening in guild %s", guild_id)
            return False

        self._cancel_task(self._flush_tasks, guild_id)
        self._flush_tasks[guild_id] = asyncio.create_task(
            self._flush_loop(guild_id, vc_channel_id, buf)
        )
        return True

    async def _flush_loop(self, guild_id: int, vc_channel_id: int, buf: VoiceUtteranceBuffer) -> None:
        while guild_id in self._active_vc_channels:
            await asyncio.sleep(0.5)
            for user_id, pcm_bytes in buf.flush_stale():
                await self._transcribe_and_dispatch(guild_id, vc_channel_id, user_id, pcm_bytes)

    async def _transcribe_and_dispatch(
        self,
        guild_id: int,
        vc_channel_id: int,
        user_id: int,
        pcm_bytes: bytes,
    ) -> None:
        if self._stt is None or self._on_transcript is None:
            return
        wav_bytes = pcm_to_wav_bytes(pcm_bytes)
        transcript = await self._stt.transcribe_wav(wav_bytes)
        if not transcript:
            return
        should_respond, cleaned = self.should_handle_transcript(vc_channel_id, user_id, transcript)
        if not should_respond:
            logger.debug("Ignored ambient voice transcript from user %s in vc %s", user_id, vc_channel_id)
            return
        await self._on_transcript(guild_id, vc_channel_id, user_id, cleaned)

    async def leave(self, guild_id: int, guild: Any | None = None) -> bool:
        """Disconnect cleanly from a guild's voice channel."""
        self._cancel_task(self._empty_tasks, guild_id)
        self._cancel_task(self._flush_tasks, guild_id)
        self._listening_guilds.discard(guild_id)
        self._buffers.pop(guild_id, None)
        vc_id = self._active_vc_channels.pop(guild_id, None)
        vc = self._voice_clients.pop(guild_id, None) or (
            getattr(guild, "voice_client", None) if guild is not None else None
        )
        if vc_id is not None:
            for key in [k for k in self._active_speakers if k[0] == vc_id]:
                self._active_speakers.pop(key, None)
        if vc is None:
            return False
        try:
            stop_listening = getattr(vc, "stop_listening", None)
            if callable(stop_listening):
                stop_listening()
            if getattr(vc, "is_connected", lambda: False)():
                await vc.disconnect(force=False)
        except Exception:
            logger.warning("Error while disconnecting voice client in guild %s", guild_id)
        return True

    def handle_voice_state_update(self, member: Any, before: Any, after: Any) -> None:
        """Auto-leave when all humans leave the VC UnCaps is currently in."""
        guild = getattr(member, "guild", None)
        if guild is None or self._empty_leave_seconds <= 0:
            return
        guild_id = guild.id
        vc_id = self._active_vc_channels.get(guild_id)
        if vc_id is None:
            return
        vc = self._voice_clients.get(guild_id)
        channel = getattr(vc, "channel", None) if vc is not None else None
        if channel is None:
            return
        human_count = sum(1 for m in getattr(channel, "members", ()) if not getattr(m, "bot", False))
        if human_count == 0:
            if guild_id not in self._empty_tasks:
                self._empty_tasks[guild_id] = asyncio.create_task(
                    self._leave_if_still_empty(guild_id, vc_id, guild)
                )
        else:
            self._cancel_task(self._empty_tasks, guild_id)

    async def _leave_if_still_empty(self, guild_id: int, vc_id: int, guild: Any) -> None:
        await asyncio.sleep(self._empty_leave_seconds)
        if self._active_vc_channels.get(guild_id) != vc_id:
            return
        vc = self._voice_clients.get(guild_id)
        channel = getattr(vc, "channel", None) if vc is not None else None
        if channel is None:
            return
        human_count = sum(1 for m in getattr(channel, "members", ()) if not getattr(m, "bot", False))
        if human_count == 0:
            logger.info("Voice channel %s empty for %ss; leaving.", vc_id, self._empty_leave_seconds)
            await self.leave(guild_id, guild)

    async def close(self) -> None:
        for guild_id in list(self._active_vc_channels):
            await self.leave(guild_id)
        if self._stt is not None:
            await self._stt.close()

    @staticmethod
    def _cancel_task(store: dict[int, asyncio.Task[None]], guild_id: int) -> None:
        task = store.pop(guild_id, None)
        if task is not None and not task.done():
            task.cancel()
