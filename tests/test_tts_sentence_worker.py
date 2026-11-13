"""EchoTTSWorker speaks a reply sentence by sentence.

The first sentence plays as soon as it is synthesised (that is what
tts_to_first_audio_ms measures: playbackStarted is emitted once, for the
first sentence). STOP and barge-in set the worker's stop event: the sentence
being played stops, no later sentence is played, and the stream is closed.
A reply that cannot be split uses the previous single-file path unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from assistant.tts import TTSError, TTSResult
from prototype_web_ui.controller import EchoTTSWorker

LONG_REPLY = "Quite well, thank you. The report is ready, and your meeting with Francisca starts at ten o'clock. Shall I read it to you?"
SENTENCES = [
    "Quite well, thank you.",
    "The report is ready, and your meeting with Francisca starts at ten o'clock.",
    "Shall I read it to you?",
]


def _result(text: str, index: int = 0) -> TTSResult:
    return TTSResult(audio_path=Path(f"sentence_{index}.wav"), provider="pocket_tts", voice_id="english_british_primary",
                     language="en", synthesis_ms=500.0, text_chars=len(text), first_audio_ms=500.0, audio_duration_ms=1500.0)


class FakeManager:
    def __init__(self, *, fail_at: int | None = None, with_stream: bool = True) -> None:
        self.whole: list[str] = []
        self.requested: list[list[str]] = []
        self.synthesised: list[str] = []
        self.stream_closed = False
        self.fail_at = fail_at
        if not with_stream:
            self.speak_sentences = None  # an older manager without the stream

    def speak_to_file(self, text: str, response_language: str = "") -> TTSResult:
        self.whole.append(text)
        return _result(text, 99)

    def speak_sentences(self, sentences, response_language: str = ""):
        self.requested.append(list(sentences))
        try:
            for index, sentence in enumerate(sentences):
                if index == self.fail_at:
                    raise TTSError("synthesis failed")
                self.synthesised.append(sentence)
                yield _result(sentence, index)
        finally:
            self.stream_closed = True


class Recorder:
    def __init__(self, worker: EchoTTSWorker) -> None:
        self.events: list[tuple[str, dict | str]] = []
        worker.playbackStarted.connect(lambda payload: self.events.append(("started", json.loads(payload))))
        worker.finished.connect(lambda payload: self.events.append(("finished", json.loads(payload))))
        worker.failed.connect(lambda error: self.events.append(("failed", error)))

    def names(self) -> list[str]:
        return [name for name, _ in self.events]


def _worker(manager: FakeManager, text: str = LONG_REPLY, *, stop_on_play: int | None = None, stop_reason: str = "barge_in"):
    played: list[str] = []
    holder: dict[str, EchoTTSWorker] = {}

    def player(audio_path, should_stop, on_playback_event=None, allow_winsound_fallback=True) -> float:
        played.append(Path(audio_path).name)
        if stop_on_play is not None and len(played) == stop_on_play:
            holder["worker"].stop(reason=stop_reason)  # the user speaks over this sentence
        return 1500.0

    worker = EchoTTSWorker(manager, text, player, "en-GB")
    holder["worker"] = worker
    return worker, Recorder(worker), played


def test_each_sentence_is_played_in_order_and_playback_starts_once() -> None:
    manager = FakeManager()
    worker, recorder, played = _worker(manager)

    worker.run()

    assert manager.requested == [SENTENCES] and manager.whole == []
    assert played == ["sentence_0.wav", "sentence_1.wav", "sentence_2.wav"]
    assert recorder.names() == ["started", "finished"]
    started = recorder.events[0][1]
    # What the timing log reads: the first sentence's own numbers, not the whole reply's.
    assert started["text_chars"] == len(SENTENCES[0]) and started["sentences"] == 3
    finished = recorder.events[1][1]
    assert finished["playback_ms"] == 4500 and finished["sentences_played"] == 3
    assert manager.stream_closed is True


def test_first_sound_does_not_wait_for_later_sentences() -> None:
    manager = FakeManager()
    order: list[str] = []
    worker = EchoTTSWorker(manager, LONG_REPLY, lambda path, stop, **kwargs: order.append(f"play:{len(manager.synthesised)}") or 10.0, "en-GB")
    worker.playbackStarted.connect(lambda payload: order.append(f"started:{len(manager.synthesised)}"))

    worker.run()

    # playbackStarted and the first play happen with one sentence synthesised.
    assert order[:2] == ["started:1", "play:1"]


@pytest.mark.parametrize("reason", ["barge_in", "manual_stop"])
def test_stop_during_a_sentence_ends_the_whole_queue(reason: str) -> None:
    manager = FakeManager()
    worker, recorder, played = _worker(manager, stop_on_play=1, stop_reason=reason)

    worker.run()

    assert played == ["sentence_0.wav"]            # nothing after the interrupted sentence
    assert manager.synthesised == SENTENCES[:1]    # and no later sentence was collected
    assert manager.stream_closed is True
    assert recorder.names() == ["started", "finished"]
    assert recorder.events[1][1]["sentences_played"] == 1


def test_stop_before_the_first_sentence_is_ready_plays_nothing() -> None:
    manager = FakeManager()
    worker, recorder, played = _worker(manager)
    worker.stop(reason="manual_stop")

    worker.run()

    assert played == []
    assert recorder.names() == ["finished"] and recorder.events[0][1] == {"stopped": True}
    assert manager.stream_closed is True


@pytest.mark.parametrize("text", ["Good morning. All is in order.", "All good.", "A reply with no full stop that goes on for quite a while without any punctuation at all"])
def test_reply_that_is_not_split_uses_the_single_file_path(text: str) -> None:
    manager = FakeManager()
    worker, recorder, played = _worker(manager, text)

    worker.run()

    assert manager.whole == [text] and manager.requested == []
    assert played == ["sentence_99.wav"]
    assert recorder.names() == ["started", "finished"]
    assert "sentences" not in recorder.events[0][1]


def test_manager_without_a_stream_uses_the_single_file_path() -> None:
    manager = FakeManager(with_stream=False)
    worker, recorder, played = _worker(manager)

    worker.run()

    assert manager.whole == [LONG_REPLY] and played == ["sentence_99.wav"]


def test_first_sentence_failing_falls_back_to_the_whole_reply() -> None:
    manager = FakeManager(fail_at=0)
    worker, recorder, played = _worker(manager)

    worker.run()

    assert manager.whole == [LONG_REPLY]
    assert played == ["sentence_99.wav"]
    assert recorder.names() == ["started", "finished"]


def test_later_sentence_failing_ends_speech_without_an_error_or_a_repeat() -> None:
    manager = FakeManager(fail_at=1)
    worker, recorder, played = _worker(manager)

    worker.run()

    # The first sentence was already heard: the reply is not started again, and the
    # text is on screen in full. Speech just ends there.
    assert played == ["sentence_0.wav"] and manager.whole == []
    assert recorder.names() == ["started", "finished"]
    assert recorder.events[1][1]["sentences_played"] == 1
