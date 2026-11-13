"""Splitting a reply into sentences for speech (assistant/tts_sentences.py).

The first sentence is spoken as soon as it is synthesised, so a wrong split is
audible: "Dr." or "3.5" must not end a sentence, and a fragment like "Sir." is
never sent to the voice on its own.
"""
from __future__ import annotations

import pytest

from assistant.tts_sentences import MIN_CHUNK_CHARS, MIN_TEXT_CHARS, split_for_speech


def _same_words(text: str, chunks: list[str]) -> bool:
    return " ".join(text.split()) == " ".join(" ".join(chunks).split())


@pytest.mark.parametrize("text,expected", [
    (
        "Quite well, thank you. The report is ready, and your meeting with Francisca starts at ten o'clock.",
        ["Quite well, thank you.", "The report is ready, and your meeting with Francisca starts at ten o'clock."],
    ),
    (
        "Is the report finished? I can read it to you now! Otherwise it can wait until tomorrow morning.",
        ["Is the report finished?", "I can read it to you now!", "Otherwise it can wait until tomorrow morning."],
    ),
    (
        "Bom dia, Alexandre. O relatório está pronto e a reunião com a Francisca começa às dez horas da manhã.",
        ["Bom dia, Alexandre.", "O relatório está pronto e a reunião com a Francisca começa às dez horas da manhã."],
    ),
    (
        "I am not sure about that... Let me check the notes you gave me before answering properly.",
        ["I am not sure about that...", "Let me check the notes you gave me before answering properly."],
    ),
    (
        'He said "it is done." Then he left the office and nobody has heard from him since yesterday.',
        ['He said "it is done."', "Then he left the office and nobody has heard from him since yesterday."],
    ),
])
def test_splits_at_sentence_ends(text: str, expected: list[str]) -> None:
    assert split_for_speech(text) == expected


@pytest.mark.parametrize("text", [
    "The meeting with Dr. Silva and Mrs. Jones is at ten, and Prof. Matos will join by phone afterwards.",
    "A reunião com o Sr. Silva e a Dra. Marta é às dez, e o Eng. Paulo junta-se depois por telefone.",
    "The total came to 3.5 million euros, which is about 12.75 per cent more than we expected last year.",
    "O total foi de 3.500,75 euros, cerca de 12,5 por cento acima do que estava previsto no orçamento.",
    "You are in the 2.º ano of the master's degree, and the 1.ª fase of exams starts on the third of June.",
    "The file is called report.final.docx and it lives at docs.example.com/reports for the whole team.",
    "It starts at 10.30 a.m. sharp, so leaving at 9.45 a.m. should give you more than enough time to park.",
    "There are several options, e.g. the train, the bus or a lift from J. Silva, who lives near the club.",
    "Version 2.1.4 of the app fixes the crash, i.e. the one you saw on Tuesday when the window was closed.",
])
def test_abbreviations_numbers_and_names_do_not_end_a_sentence(text: str) -> None:
    assert split_for_speech(text) == [text]


@pytest.mark.parametrize("text,expected", [
    # "Sir." ends a sentence, but it is never a chunk by itself.
    (
        "Very good, Sir. The report is ready and I have left a copy on the desktop for you to read.",
        ["Very good, Sir.", "The report is ready and I have left a copy on the desktop for you to read."],
    ),
    (
        "The report is ready and I have left a copy on the desktop for you to read this evening. Yes, Sir.",
        ["The report is ready and I have left a copy on the desktop for you to read this evening. Yes, Sir."],
    ),
    (
        "Yes. No. The first one is finished, and the second one still needs your decision before Friday.",
        ["Yes. No. The first one is finished, and the second one still needs your decision before Friday."],
    ),
    (
        "It is done. Ok. The second part still needs your decision before Friday, and then we can send it.",
        ["It is done. Ok.", "The second part still needs your decision before Friday, and then we can send it."],
    ),
])
def test_short_fragments_are_joined_to_a_neighbour(text: str, expected: list[str]) -> None:
    chunks = split_for_speech(text)

    assert chunks == expected
    assert all(len(chunk) >= MIN_CHUNK_CHARS for chunk in chunks)


@pytest.mark.parametrize("text", [
    "", "   ", "All good.", "Good morning. All is in order.", "Yes, Sir.",
    "A reply with no full stop at all that just goes on and on without ever reaching any punctuation mark",
])
def test_short_or_unsplittable_text_is_one_chunk(text: str) -> None:
    chunks = split_for_speech(text)

    assert chunks == ([text.strip()] if text.strip() else [])
    assert len("Good morning. All is in order.") < MIN_TEXT_CHARS


def test_lines_are_boundaries_and_nothing_is_lost() -> None:
    text = (
        "Here is the plan for tomorrow morning:\n"
        "- Rowing at seven with the senior crew.\n"
        "- The review meeting at ten.\n\n"
        "After that you are free until three. Shall I remind you about the report?"
    )

    chunks = split_for_speech(text)

    assert len(chunks) >= 4
    assert chunks[0] == "Here is the plan for tomorrow morning:"
    assert _same_words(text, chunks)


@pytest.mark.parametrize("text", [
    "That sounds like a long day. You had two meetings, finished the report, and then went rowing in the evening. "
    "I would suggest an early night. Tomorrow starts at nine with the review, so there is no need to prepare anything else tonight.",
    "O Dr. Matos ligou às 10.30. Disse que a versão 2.1 está pronta! Queres que eu marque a reunião? Fica para amanhã, então.",
])
def test_every_word_is_spoken_exactly_once_in_order(text: str) -> None:
    chunks = split_for_speech(text)

    assert len(chunks) >= 2
    assert _same_words(text, chunks)
