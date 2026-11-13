from datetime import datetime
from types import SimpleNamespace

import pytest

from assistant.conversation_guidance import grounded_guidance
from tests.test_automatic_routing_regressions import make_engine


def build(tmp_path, language="en-GB", hour=20):
    engine, _, local, _ = make_engine(tmp_path, mode="local", ollama_replies=["Understood."])
    engine._set_response_language(language)
    engine.now_provider = lambda: datetime(2026, 11, 13, hour, 30).astimezone()
    return engine, local


@pytest.mark.parametrize("language,phrase", [("en-GB", "your day"), ("pt-PT", "o dia")])
def test_evening_checkin_reciprocates_about_the_day(tmp_path, language, phrase):
    engine, local = build(tmp_path, language)
    reply = engine.respond("Como estás?")
    assert phrase in reply.lower()
    assert reply.count("?") == 1
    assert local.calls == []


def test_morning_checkin_does_not_assume_day_has_ended(tmp_path):
    engine, _ = build(tmp_path, hour=9)
    reply = engine.respond("How are you?")
    assert "your day" not in reply
    assert reply.count("?") == 1


@pytest.mark.parametrize("language,message", [("en-GB", "I've just got back from training."), ("pt-PT", "Voltei do treino.")])
def test_personal_share_allows_one_contextual_question_not_a_form(tmp_path, language, message):
    engine, _ = build(tmp_path, language)
    instruction = engine._presence_question_discipline_instruction(message, "GENERAL_CONVERSATION")
    assert "CONTEXTUAL_CURIOSITY" in instruction
    assert "at most one" in instruction.lower()
    assert "Do not invent a shared past" in instruction
    assert "genuinely required" not in instruction
    assert engine._turn_trace is None or not engine._turn_trace.get("personal_memory_written")


def test_permission_reaches_real_composer_payload_without_extra_call(tmp_path):
    engine, local = build(tmp_path)
    engine.respond("Voltei do treino.")
    assert len(local.calls) == 1
    system = local.calls[0]["messages"][0]["content"]
    assert "CONTEXTUAL_CURIOSITY" in system
    assert "at most one" in system.lower()
    user_payload = local.calls[0]["messages"][-1]["content"]
    assert "Answer without a follow-up question" not in user_payload
    assert "one short" in user_payload


@pytest.mark.parametrize("source", ["user_explicit", "user_confirmed"])
def test_new_consented_sources_are_available_for_open_conversation(source):
    fact = SimpleNamespace(confidence=100, status="confirmado", source=source,
                           description="Developing the Echo project", id=1)
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    instruction, sources = grounded_guidance("I want to just chat", [], None, model)
    assert sources == ["PERSONAL_MODEL"]
    assert "Echo project" in instruction


def test_receipt_is_not_mistaken_for_an_already_asked_question():
    fact = SimpleNamespace(confidence=100, status="confirmado", source="user_explicit",
                           description="gosto de pintar aguarelas", id=1)
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    history = [{"role": "user", "content": "lembra-te que gosto de pintar aguarelas"},
               {"role": "assistant", "content": 'Saved: "gosto de pintar aguarelas".'}]
    instruction, sources = grounded_guidance("Quero conversar um pouco.", history, None, model)
    assert sources == ["PERSONAL_MODEL"]
    assert "aguarelas" in instruction


@pytest.mark.parametrize("message", ["Thanks, that is all.", "Qual é a capital de França?", "Não quero falar disso."])
def test_closure_facts_and_declined_topics_do_not_open_an_interview(tmp_path, message):
    engine, _ = build(tmp_path)
    instruction = engine._presence_question_discipline_instruction(message, "GENERAL_CONVERSATION")
    assert "CONTEXTUAL_CURIOSITY" not in instruction


def test_even_without_a_question_the_composer_cannot_invent_consequences(tmp_path):
    engine, _ = build(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Correu bem, mas fiquei cansado.", "GENERAL_CONVERSATION")
    assert "Do not invent a shared past" in instruction
    assert "unobserved bodily states" in instruction


@pytest.mark.parametrize("message", ["Estou satisfeito, mas não consigo explicar porquê.", "I'm happy with it, but I can't explain why."])
def test_curiosity_does_not_quiz_someone_who_cannot_explain(tmp_path, message):
    engine, _ = build(tmp_path)
    assert "CONTEXTUAL_CURIOSITY" not in engine._presence_question_discipline_instruction(message, "GENERAL_CONVERSATION")


def test_curiosity_does_not_store_personal_facts_without_consent(tmp_path):
    from assistant.personal_model import PersonalModel
    engine, _ = build(tmp_path)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    engine.respond("Voltei do treino.")
    assert engine.personal_model.list_entries() == []


def test_questions_do_not_continue_after_two_question_turns(tmp_path):
    engine, _ = build(tmp_path)
    engine.memory.append_pair("Hello", "How was training?")
    engine.memory.append_pair("Fine", "What was the best part?")
    instruction = engine._presence_question_discipline_instruction("I got back from training.", "GENERAL_CONVERSATION")
    assert "CONTEXTUAL_CURIOSITY" not in instruction


def test_active_task_does_not_trigger_personal_curiosity(tmp_path):
    engine, _ = build(tmp_path)
    engine.respond("vamos escrever um mail")
    task = engine._active_task_context
    before = dict(task.entities)
    instruction = engine._presence_question_discipline_instruction("Voltei do treino.", "GENERAL_CONVERSATION")
    assert "CONTEXTUAL_CURIOSITY" not in instruction
    assert engine._active_task_context is task
    assert task.entities == before


def test_checkin_does_not_restart_a_task_or_repeat_a_question(tmp_path):
    engine, _ = build(tmp_path)
    engine.respond("vamos escrever um mail")
    reply = engine.respond("Como estás?")
    assert "pick up the email" not in reply
    assert reply.count("?") <= 1


def test_an_answered_question_does_not_block_curiosity_for_three_turns(tmp_path):
    engine, _ = build(tmp_path)
    engine.memory.append_pair("Who won?", "What match do you mean?")
    engine.memory.append_pair("Yesterday's match", "The home team won.")
    reply = engine.respond("How are you?")
    assert "your day" in reply


def test_declined_topic_is_not_retrieved_again():
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [SimpleNamespace(
        confidence=100, status="confirmado", source="user_confirmed", description="Working on the Echo project", id=1)])
    history = [{"role": "assistant", "content": "How is the Echo project going?"},
               {"role": "user", "content": "I don't want to talk about Echo."}]
    instruction, sources = grounded_guidance("just chat", history, None, model)
    assert sources == []
    assert "Working on the Echo project" not in instruction
