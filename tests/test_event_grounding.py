from types import SimpleNamespace

import pytest

from assistant.response_composer import ComposerRequest, ResponseComposer


def compose(message, reply, *, history=(), language="en-GB", intent="conversation", discipline=""):
    calls = []

    def chat(message, **kwargs):
        calls.append((message, kwargs))
        return reply

    request = ComposerRequest(intent=intent, user_message=message, history=list(history),
                              response_language=language, facts=["Alexandre plays volleyball and works from home."],
                              question_discipline_instruction=discipline)
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(request)
    assert len(calls) == 1
    return result, calls[0]


@pytest.mark.parametrize("reply", [
    "Glad it went well. Volleyball drains you fairly thoroughly.",
    "Está bem, os treinos de voleibol são exigentes.",
    "Deve ter sido um treino físico intenso. Vai descansar um pouco?",
    "You must have worked up an appetite after your session.",
    "Foi um treino intenso, suponho?",
    "How was your volleyball training?",
])
def test_real_training_assumptions_are_not_licensed_by_profile(reply):
    result, _ = compose("Correu bem, mas fiquei cansado.", reply,
                        history=[{"role": "user", "content": "Voltei do treino."}])
    assert result == "I see."


@pytest.mark.parametrize("message,reply", [
    ("Voltei do trabalho.", "Working from home makes for a quiet day."),
    ("Acabei a reunião.", "Your meeting with the professor went well."),
    ("Hoje trabalhei no projeto.", "You finished the project. Well done."),
    ("I'm back from training.", "I presume it went well, sir?"),
])
def test_concrete_event_attributes_need_event_evidence(message, reply):
    result, _ = compose(message, reply)
    assert result == "I see."


@pytest.mark.parametrize("message,reply", [
    ("Voltei do treino de voleibol, foi intenso.", "Volleyball sounds intense today."),
    ("Hoje trabalhei em casa.", "You worked from home today."),
    ("Acabei a reunião com o professor.", "Your meeting with the professor is over."),
    ("Hoje terminei o projeto.", "You finished the project."),
    ("Voltei do treino.", "Foi um treino intenso?"),
    ("Voltei do treino.", "Was it volleyball or rowing?"),
    ("Voltei do treino.", "How did it go?"),
    ("Voltei do treino.", "I don't know whether it was intense."),
    ("Voltei do treino.", "If it was intense, a rest might help."),
])
def test_grounded_statements_neutral_questions_and_uncertainty_survive(message, reply):
    assert compose(message, reply)[0] == reply


def test_short_followup_uses_only_contiguous_user_event_evidence():
    history = [{"role": "user", "content": "Voltei do treino de voleibol."},
               {"role": "assistant", "content": "How did it go?"}]
    assert compose("Correu bem.", "Glad volleyball went well.", history=history)[0] == "Glad volleyball went well."


@pytest.mark.parametrize("earlier", [
    [{"role": "assistant", "content": "You went to volleyball training."}],
    [{"role": "user", "content": "Foi treino de voleibol?"}],
    [{"role": "user", "content": "Ontem fui ao treino de voleibol."}],
    [{"role": "user", "content": "O João voltou do treino de voleibol."}],
    [{"role": "user", "content": "Voltei do treino de voleibol."},
     {"role": "user", "content": "Quero falar sobre o jantar."}],
])
def test_other_events_questions_and_assistant_claims_are_not_evidence(earlier):
    assert compose("Voltei do treino.", "How was your volleyball training?", history=earlier)[0] == "I see."


def test_negative_evidence_does_not_authorise_positive_claim():
    assert compose("Voltei do treino, não foi intenso.", "It was intense.")[0] == "I see."


@pytest.mark.parametrize("reply", [
    "Was your volleyball training intense?",
    "I don't know the score, but volleyball was intense today.",
    "If you're tired, volleyball must have been intense.",
])
def test_question_or_unrelated_uncertainty_does_not_hide_an_assumption(reply):
    assert compose("Voltei do treino.", reply)[0] == "I see."


def test_grounded_fatigue_is_not_confused_with_inferred_intensity():
    reply = "You appear to be feeling fatigued."
    assert compose("Correu bem, mas fiquei cansado.", reply,
                   history=[{"role": "user", "content": "Voltei do treino."}])[0] == reply


def test_intervening_topic_breaks_event_followup_chain():
    history = [{"role": "user", "content": "Voltei do treino de voleibol."},
               {"role": "user", "content": "Quero falar sobre o jantar."}]
    _, (_, kwargs) = compose("Correu bem.", "I see.", history=history)
    assert "CURRENT_EVENT" not in kwargs["system_prompt"]


@pytest.mark.parametrize("language,expected", [("pt-PT", "Percebo."), ("en-GB", "I see.")])
def test_backstop_respects_language_and_does_not_add_questions(language, expected):
    assert compose("Voltei do treino.", "Your volleyball training was intense.", language=language)[0] == expected


def test_event_scope_reaches_payload_without_changing_original_history():
    history = [{"role": "user", "content": "Voltei do treino."}]
    _, (payload, kwargs) = compose("Correu bem.", "Glad it went well.", history=history)
    assert "CURRENT_EVENT" in kwargs["system_prompt"]
    assert "background" in kwargs["system_prompt"]
    assert "Voltei do treino." in kwargs["system_prompt"]
    assert kwargs["history"] == history
    assert "Reply in English" in payload


def test_document_text_and_general_explanations_are_not_filtered():
    reply = "Volleyball is an intense sport."
    assert compose("Explica o voleibol.", reply)[0] == reply
    assert compose("Voltei do treino.", reply, intent="document_rewrite")[0] == reply


def test_no_event_does_not_change_contextual_curiosity_goal():
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL: discover the appeal of watercolours."
    reply = "What draws you to watercolours?"
    result, (payload, kwargs) = compose("Quero conversar um pouco.", reply, discipline=instruction)
    assert result == reply
    assert instruction in kwargs["system_prompt"]
    assert "selected unknown aspect" in payload
    assert "CURRENT_EVENT" not in kwargs["system_prompt"]
