"""Sentence-by-sentence synthesis (TTSManager.speak_sentences).

Each sentence is handed to the caller as soon as it is ready. With Pocket's
persistent worker, the next sentence is already being synthesised (in the
worker process) while the caller plays the current one: no thread is added on
our side. Stopping early drops the sentence that was in flight.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from assistant.tts import LocalTTSProvider, TTSError, TTSManager, TTSResult, VoiceSpec
from tests.test_tts import FakeChatterboxRunner, FakePocketTTSProcess, FakeStore, fake_pocket_provider

SENTENCES = ["Quite well, thank you.", "The report is ready.", "Your meeting starts at ten."]


def _pocket_manager(tmp_path: Path):
    processes: list[FakePocketTTSProcess] = []

    def process_factory(*args, **kwargs):
        process = FakePocketTTSProcess(*args, **kwargs)
        processes.append(process)
        return process

    pocket = fake_pocket_provider(tmp_path, process_factory=process_factory, runner=FakeChatterboxRunner(), predefined_voice="anna")
    return TTSManager(provider=LocalTTSProvider([pocket]), store=FakeStore()), processes


def test_sentences_come_out_in_order_each_with_its_own_audio(tmp_path: Path) -> None:
    manager, processes = _pocket_manager(tmp_path)

    results = list(manager.speak_sentences(SENTENCES, response_language="en-GB"))

    assert [result.text_chars for result in results] == [len(sentence) for sentence in SENTENCES]
    assert all(result.provider == "pocket_tts" and result.audio_path.exists() for result in results)
    assert len({result.audio_path for result in results}) == 3
    assert len(processes) == 1 and processes[0].synthesis_count == 3


def test_next_sentence_is_already_requested_while_the_current_one_is_played(tmp_path: Path) -> None:
    manager, processes = _pocket_manager(tmp_path)
    requested_when_handed_over: list[int] = []

    for _result in manager.speak_sentences(SENTENCES, response_language="en-GB"):
        # The caller would be playing _result now.
        requested_when_handed_over.append(processes[0].synthesis_count)

    assert requested_when_handed_over == [2, 3, 3]


def test_stopping_early_drops_the_sentence_in_flight_and_the_voice_still_works(tmp_path: Path) -> None:
    manager, processes = _pocket_manager(tmp_path)
    process_outputs = lambda: [Path(__import__("json").loads(line)["output"]) for line in processes[0].received]  # noqa: E731

    stream = manager.speak_sentences(SENTENCES, response_language="en-GB")
    first = next(stream)
    stream.close()  # STOP or barge-in during the first sentence

    assert processes[0].synthesis_count == 2  # the third was never asked for
    abandoned = process_outputs()[1]

    after = manager.speak_to_file("Anything else?", response_language="en-GB")

    assert after.text_chars == len("Anything else?")
    assert after.audio_path == process_outputs()[2] and after.audio_path.exists()
    assert not abandoned.exists()  # the abandoned sentence's file was cleaned up
    assert first.audio_path.exists()
    assert len(processes) == 1  # the worker was not restarted


class _PlainProvider:
    """A provider with synthesize() only, like SAPI: no way to start ahead."""

    name = "plain"

    def __init__(self, tmp_path: Path, fail_on: str = "") -> None:
        self.tmp_path = tmp_path
        self.fail_on = fail_on
        self.spoken: list[str] = []

    def is_available(self) -> bool:
        return True

    def warmup(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def diagnostics(self) -> dict:
        return {}

    def list_voices(self) -> list[VoiceSpec]:
        return [VoiceSpec(voice_id="english_british_primary", display_name="Plain", provider="plain", language="en",
                          locale="en-GB", reference="plain", available=True)]

    def synthesize(self, text: str, voice: VoiceSpec) -> TTSResult:
        if text == self.fail_on:
            raise TTSError("synthesis failed")
        self.spoken.append(text)
        path = self.tmp_path / f"plain_{len(self.spoken)}.wav"
        path.write_bytes(b"RIFF....WAVE")
        return TTSResult(audio_path=path, provider="plain", voice_id=voice.voice_id, language=voice.language,
                         synthesis_ms=1.0, text_chars=len(text))


def test_provider_without_a_head_start_synthesises_one_sentence_at_a_time(tmp_path: Path) -> None:
    provider = _PlainProvider(tmp_path)
    manager = TTSManager(provider=provider, store=FakeStore())
    synthesised_when_handed_over: list[int] = []

    for result in manager.speak_sentences(SENTENCES, response_language="en-GB"):
        synthesised_when_handed_over.append(len(provider.spoken))
        assert result.provider == "plain"

    assert synthesised_when_handed_over == [1, 2, 3]
    assert provider.spoken == SENTENCES


def test_a_later_sentence_that_fails_raises_after_the_earlier_ones_were_delivered(tmp_path: Path) -> None:
    provider = _PlainProvider(tmp_path, fail_on=SENTENCES[1])
    manager = TTSManager(provider=provider, store=FakeStore())
    delivered: list[str] = []

    with pytest.raises(TTSError):
        for result in manager.speak_sentences(SENTENCES, response_language="en-GB"):
            delivered.append(result.audio_path.name)

    assert delivered == ["plain_1.wav"]


def test_empty_and_blank_sentences_are_skipped(tmp_path: Path) -> None:
    provider = _PlainProvider(tmp_path)
    manager = TTSManager(provider=provider, store=FakeStore())

    assert len(list(manager.speak_sentences(["One sentence here.", "  ", "", "And another one."], response_language="en-GB"))) == 2
    assert list(manager.speak_sentences([], response_language="en-GB")) == []
