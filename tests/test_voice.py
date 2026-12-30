from __future__ import annotations

import struct
import wave
from io import BytesIO

import httpx
from pydantic import SecretStr

from uncaps.voice import (
    SpeechToTextClient,
    VoiceSessionManager,
    VoiceUtteranceBuffer,
    detect_voice_intent,
    match_and_strip_wake_word,
    pcm_rms,
    pcm_to_wav_bytes,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 10.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_detect_voice_intent() -> None:
    assert detect_voice_intent("join my vc") == "join"
    assert detect_voice_intent("can you join?") == "join"
    assert detect_voice_intent("can u join me") == "join"
    assert detect_voice_intent("hop in") == "join"
    assert detect_voice_intent("hey uncaps hop into the voice channel") == "join"
    assert detect_voice_intent("come to call") == "join"
    assert detect_voice_intent("leave the vc") == "leave"
    assert detect_voice_intent("can you leave?") == "leave"
    assert detect_voice_intent("disconnect from voice") == "leave"
    assert detect_voice_intent("am i in a vc?") is None
    assert detect_voice_intent("tell me a joke") is None


def test_match_and_strip_wake_word_handles_whisper_variants_and_ai_guard() -> None:
    wakes = ("hey uncaps", "uncaps ai", "uncaps", "ai")

    assert match_and_strip_wake_word("Hey UnCaps what time is it?", wakes) == (
        True,
        "what time is it?",
    )
    assert match_and_strip_wake_word("hey un caps tell me a joke", wakes) == (
        True,
        "tell me a joke",
    )
    assert match_and_strip_wake_word("Hey AI, explain black holes", wakes) == (
        True,
        "explain black holes",
    )
    assert match_and_strip_wake_word("ai what is python", wakes) == (
        True,
        "what is python",
    )
    # "ai" mid-sentence must NOT trigger falsely!
    assert match_and_strip_wake_word("I think AI art is pretty cool", wakes) == (
        False,
        "I think AI art is pretty cool",
    )
    assert match_and_strip_wake_word("passing the salt to Alex", wakes) == (
        False,
        "passing the salt to Alex",
    )


def test_pcm_rms_and_wav_encoding() -> None:
    silence = struct.pack("<" + "h" * 64, *([0] * 64))
    loud = struct.pack("<" + "h" * 64, *([2000] * 64))
    assert pcm_rms(silence) == 0.0
    assert pcm_rms(loud) == 2000.0

    wav_bytes = pcm_to_wav_bytes(loud, sample_rate=16000, channels=1)
    with wave.open(BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 64


def test_utterance_buffer_separates_speakers_and_finalizes_on_silence() -> None:
    clock = FakeClock()
    buf = VoiceUtteranceBuffer(
        sample_rate=100,
        channels=1,
        sample_width=2,
        energy_threshold=400.0,
        silence_seconds=1.0,
        min_utterance_seconds=0.2,
        max_utterance_seconds=5.0,
        clock=clock,
    )
    loud = struct.pack("<" + "h" * 40, *([1500] * 40))  # 80 bytes
    silent = struct.pack("<" + "h" * 40, *([0] * 40))

    assert buf.push_pcm(1, loud) is None
    clock.advance(0.2)
    assert buf.push_pcm(2, loud) is None  # separate speaker
    clock.advance(0.9)
    # 1.1s elapsed for user 1 -> finalize immediately on silence frame!
    u1_out = buf.push_pcm(1, silent)
    assert u1_out is not None and len(u1_out) == 160
    # User 2 is only at 0.9s, still buffered until 1.0s passes.
    assert buf.flush_stale() == []
    clock.advance(0.2)
    u2_out = buf.push_pcm(2, silent)
    assert u2_out is not None and len(u2_out) == 160
    assert buf.push_pcm(3, loud) is None
    clock.advance(1.2)
    u3_ready = buf.flush_stale()
    assert len(u3_ready) == 1 and u3_ready[0][0] == 3 and len(u3_ready[0][1]) == 80


async def test_stt_client_transcribes_and_filters_hallucinations() -> None:
    responses = [
        httpx.Response(200, json={"text": "Hey UnCaps tell me a joke"}),
        httpx.Response(200, json={"text": "Thank you."}),
        httpx.Response(500, json={"error": "boom"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer groq-secret"
        assert request.url.path.endswith("/audio/transcriptions")
        return responses.pop(0)

    stt = SpeechToTextClient(
        base_url="https://api.groq.com/openai/v1",
        api_key=SecretStr("groq-secret"),
        transport=httpx.MockTransport(handler),
    )
    try:
        assert await stt.transcribe_wav(b"RIFFfake") == "Hey UnCaps tell me a joke"
        assert await stt.transcribe_wav(b"RIFFfake") == ""
        assert await stt.transcribe_wav(b"RIFFfake") == ""
    finally:
        await stt.close()


def test_voice_session_manager_multi_speaker_wake_and_followup() -> None:
    clock = FakeClock()
    mgr = VoiceSessionManager(
        wake_words=("hey uncaps", "uncaps ai", "uncaps", "ai"),
        followup_window_seconds=30.0,
        clock=clock,
    )
    # Background chatter from user 10 -> ignored.
    assert mgr.should_handle_transcript(999, 10, "pass me the shield") == (False, "")
    # User 10 wakes UnCaps -> accepted and opens follow-up window ONLY for user 10.
    assert mgr.should_handle_transcript(999, 10, "Hey UnCaps what's 9 plus 10?") == (
        True,
        "what's 9 plus 10?",
    )
    # User 20 speaks right after without wake word -> IGNORED (multi-speaker intelligence!).
    clock.advance(5.0)
    assert mgr.should_handle_transcript(999, 20, "yeah I agree with that") == (False, "")
    # User 10 follows up within 30s -> ACCEPTED without repeating wake word!
    clock.advance(5.0)
    assert mgr.should_handle_transcript(999, 10, "wait are you sure?") == (
        True,
        "wait are you sure?",
    )
    # After 31s of silence, user 10 must wake again.
    clock.advance(31.0)
    assert mgr.should_handle_transcript(999, 10, "random background talk") == (False, "")


def test_voice_commands_must_be_aimed_at_the_bot() -> None:
    for text in (
        "should i quit call of duty?",
        "how do i join the call on zoom?",
        "did he leave the call?",
        "we should leave the call early tomorrow",
        "join call of duty with me",
        "hop in the car and drive",
        "can you join us for dinner?",
    ):
        assert detect_voice_intent(text) is None, text
    for text in (
        "join vc",
        "uncaps join my vc pls",
        "hey, can you join the voice channel?",
        "come join us in vc",
        "join my vc and say hi",
    ):
        assert detect_voice_intent(text) == "join", text
    for text in ("leave vc", "pls leave the call now", "uncaps disconnect from voice"):
        assert detect_voice_intent(text) == "leave", text


def test_wake_words_ignore_ordinary_speech() -> None:
    wakes = ("hey uncaps", "uncaps ai", "uncaps", "ai")
    for text in ("turn on caps lock", "AI is taking all the jobs", "can you uncap the bottle"):
        assert match_and_strip_wake_word(text, wakes)[0] is False, text
    assert match_and_strip_wake_word("on caps what time is it", wakes) == (True, "what time is it")
