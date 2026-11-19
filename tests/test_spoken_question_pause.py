from types import SimpleNamespace

import pytest

from assistant.conversation_guidance import update_optional_question_pause


@pytest.mark.parametrize("message", [
    "Hoje preferia só conversar sem perguntas.",
    "Podemos só falar um bocadinho, sem perguntas?",
])
def test_spoken_question_pause_persists_into_next_turn(message):
    session = SimpleNamespace(optional_questions_paused=False)
    update_optional_question_pause(session, message)
    assert session.optional_questions_paused
    update_optional_question_pause(session, "Assim consigo desligar mais facilmente.")
    assert session.optional_questions_paused


@pytest.mark.parametrize("message", [
    'Explica "Hoje preferia só conversar sem perguntas".',
    "A Ana preferia só conversar sem perguntas.",
    "Podemos só falar um bocadinho, sem perguntas sobre pintura?",
])
def test_spoken_question_pause_requires_a_direct_global_request(message):
    session = SimpleNamespace(optional_questions_paused=False)
    update_optional_question_pause(session, message)
    assert not session.optional_questions_paused
