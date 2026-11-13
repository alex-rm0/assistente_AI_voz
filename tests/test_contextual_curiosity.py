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


def preference(text="gosto de pintar aguarelas", **kwargs):
    return SimpleNamespace(id=1, category="preferencias", confidence=100, status="confirmado",
                           source="user_confirmed", description=text, **kwargs)


def goal_from(instruction):
    import json
    return json.loads(instruction.split("\nQUESTION_GOAL:", 1)[1])


@pytest.mark.parametrize("text,topic", [
    ("gosto de pintar aguarelas", "pintar aguarelas"),
    ("I enjoy cooking", "cooking"),
    ("gosto de caminhar na natureza", "caminhar na natureza"),
])
def test_known_interest_selects_topic_and_unknown_aspect(text, topic):
    fact = preference(text)
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    instruction, _ = grounded_guidance("Quero conversar um pouco.", [], None, model)
    goal = goal_from(instruction)
    assert goal["topic"] == topic
    assert goal["gap"] == "appeal"
    assert goal["source_id"] == "1"
    assert "liking is already known" in instruction
    assert "Ask exactly one" in instruction


@pytest.mark.parametrize("history", [
    [{"role": "assistant", "content": "What draws you to painting?"}, {"role": "user", "content": "It calms me."}],
    [{"role": "assistant", "content": "O que te atrai nas aguarelas?"}, {"role": "user", "content": "A liberdade."}],
])
def test_recent_question_is_not_selected_again(history):
    fact = preference()
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    goal = goal_from(grounded_guidance("Quero conversar um pouco.", history, None, model)[0])
    assert goal["gap"] == "origin"


def test_saved_reason_is_not_treated_as_a_gap():
    fact = preference("gosto de pintar aguarelas porque me acalma")
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    goal = goal_from(grounded_guidance("Quero conversar um pouco.", [], None, model)[0])
    assert goal["topic"] == "pintar aguarelas"
    assert goal["gap"] == "origin"


def test_related_fact_already_answers_the_gap():
    fact = preference()
    reason = SimpleNamespace(id=2, category="preferencias", confidence=100, status="confirmado",
                             source="user_explicit", description="Pintar aguarelas ajuda-me a relaxar.")
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact, reason])
    assert goal_from(grounded_guidance("Quero conversar um pouco.", [], None, model)[0])["gap"] == "origin"


def test_user_already_explained_reason_in_conversation():
    fact = preference()
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    history = [{"role": "user", "content": "Pintar aguarelas ajuda-me a relaxar."},
               {"role": "assistant", "content": "Percebo."}]
    assert goal_from(grounded_guidance("Quero conversar um pouco.", history, None, model)[0])["gap"] == "origin"


def test_no_goal_reasks_known_aspects_or_assumes_activity_today():
    fact = preference("gosto de pintar aguarelas porque me acalma; comecei em criança")
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
    instruction, _ = grounded_guidance("Quero conversar um pouco.", [], None, model)
    assert "\nQUESTION_GOAL:" not in instruction


def test_selected_goal_reaches_final_prompt_in_both_languages(tmp_path):
    from assistant.personal_model import PersonalModel
    from assistant.response_composer import ComposerRequest
    for language in ("en-GB", "pt-PT"):
        engine, local = build(tmp_path / language, language)
        model = engine.personal_model = PersonalModel(tmp_path / language / "personal")
        engine.response_composer.personal_model = model
        model.add_or_update_entry("preferencias", "painting", "gosto de pintar aguarelas",
                                  source="user_confirmed", status="confirmado")
        instruction = engine._presence_question_discipline_instruction("Quero conversar um pouco.", "GENERAL_CONVERSATION")
        engine.response_composer.compose(ComposerRequest(intent="conversation", user_message="Quero conversar um pouco.",
            response_language=language, question_discipline_instruction=instruction))
        payload = local.calls[-1]["messages"]
        assert "\nQUESTION_GOAL:" in payload[0]["content"]
        tail = payload[-1]["content"]
        assert "don't force it" not in tail and "não a forces" not in tail
        assert ("selected" in tail if language == "en-GB" else "selecionad" in tail)


@pytest.mark.parametrize("language,decline,bad_reply", [
    ("en-GB", "I don't want to talk about painting today.", "What draws you to painting watercolours?"),
    ("pt-PT", "Não me apetece falar de pintura hoje.", "O que te atrai nas aguarelas?"),
])
def test_decline_survives_intervening_turns_and_reaches_composer(tmp_path, language, decline, bad_reply):
    from assistant.response_composer import ComposerRequest
    engine, local = build(tmp_path, language)
    engine.memory.append_pair(decline, "Understood.")
    for text in ("Obrigado.", "Certo.", "Está bem.", "Sim."):
        engine.memory.append_pair(text, "Understood.")
    instruction = engine._presence_question_discipline_instruction("Quero só conversar.", "GENERAL_CONVERSATION")
    assert "DECLINED_TOPIC:" in instruction
    assert decline in instruction
    local.replies = [bad_reply]
    reply = engine.response_composer.compose(ComposerRequest(intent="conversation", user_message="Quero só conversar.",
        history=engine._recent_conversation_history(), response_language=language,
        question_discipline_instruction=instruction))
    assert "?" not in reply
    assert len(local.calls) == 1


def test_generic_invitation_does_not_reopen_declined_topic():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return "You like painting. What draws you to it?"
    history = [{"role": "user", "content": "Não me apetece falar de pintura hoje."}]
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="conversation", user_message="Quero só conversar.", history=history, response_language="en-GB"))
    assert "?" not in result and "painting" not in result.lower()
    assert "DECLINED_TOPIC:" in calls[0]["system_prompt"]


def test_user_can_explicitly_reopen_topic_without_a_permanent_ban():
    from assistant.conversation_guidance import declined_topic_constraint
    history = [{"role": "user", "content": "Não quero falar de pintura hoje."},
               {"role": "user", "content": "Agora podemos falar de pintura."}]
    assert declined_topic_constraint("Quero só conversar.", history) == ""
    assert declined_topic_constraint("Quero só conversar.", []) == ""


def test_decline_does_not_block_an_explicit_new_subject_or_required_question():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    reply = "When is the exam?"
    history = [{"role": "user", "content": "I don't want to talk about painting."}]
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: reply)).compose(ComposerRequest(
        intent="conversation", user_message="Help me prepare for an exam.",
        history=history, response_language="en-GB")) == reply


def test_clear_segment_does_not_inherit_decline(tmp_path):
    engine, _ = build(tmp_path)
    engine.memory.append_pair("I don't want to talk about painting.", "Understood.")
    engine._conversation_segment_start = len(engine.memory.load())
    instruction = engine._presence_question_discipline_instruction("just chat", "GENERAL_CONVERSATION")
    assert "DECLINED_TOPIC:" not in instruction


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_final_anchor_names_actual_topic_and_gap(language):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference()])
    guidance, _ = grounded_guidance("Quero conversar.", [], None, model)
    request = ComposerRequest(intent="conversation", user_message="Quero conversar.",
                              response_language=language, question_discipline_instruction="CONTEXTUAL_CURIOSITY:\n" + guidance)
    prompt = ResponseComposer._user_prompt(request)
    last = prompt.splitlines()[-1]
    assert "pintar aguarelas" in last and "appeal" in last


@pytest.mark.parametrize("bad_reply,expected", [
    ("Of course. How has your week been so far?", "Of course."),
    ("What's on your mind?", "Of course."),
    ("What would you like to talk about?", "Of course."),
    ("Do you find painting helps you relax after a long day of studying?", "Of course."),
])
def test_selected_gap_does_not_turn_into_generic_or_leading_question(bad_reply, expected):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference()])
    guidance, _ = grounded_guidance("Quero conversar.", [], None, model)
    calls = []
    def chat(*a, **kw):
        calls.append(kw)
        return bad_reply
    reply = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="conversation", user_message="Quero conversar.", response_language="en-GB",
        question_discipline_instruction="CONTEXTUAL_CURIOSITY:\n" + guidance))
    assert reply == expected
    assert len(calls) == 1


@pytest.mark.parametrize("language,reply", [
    ("en-GB", "What draws you to painting watercolours?"),
    ("en-GB", "What do you like about it?"),
    ("en-GB", "What do you like most about it?"),
    ("pt-PT", "O que te atrai nas aguarelas?"),
])
def test_relevant_open_question_is_preserved(language, reply):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference()])
    guidance, _ = grounded_guidance("Quero conversar.", [], None, model)
    result = ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: reply)).compose(ComposerRequest(
        intent="conversation", user_message="Quero conversar.", response_language=language,
        question_discipline_instruction="CONTEXTUAL_CURIOSITY:\n" + guidance))
    assert result == reply


def test_question_about_another_subject_does_not_close_this_gap():
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference("I enjoy painting")])
    history = [{"role": "assistant", "content": "What draws you to cooking?"},
               {"role": "user", "content": "The flavours."}]
    assert goal_from(grounded_guidance("just chat", history, None, model)[0])["gap"] == "appeal"


def test_answered_aspect_is_not_asked_again_instead_of_selected_origin():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference("I enjoy painting because it calms me")])
    guidance, _ = grounded_guidance("just chat", [], None, model)
    assert goal_from(guidance)["gap"] == "origin"
    request = ComposerRequest(intent="conversation", user_message="just chat", response_language="en-GB",
                              question_discipline_instruction="CONTEXTUAL_CURIOSITY:\n" + guidance)
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: "What draws you to it?")).compose(request) == "Of course."
    good = "How did your interest in painting start?"
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: good)).compose(request) == good


def test_selected_goal_does_not_force_a_question_or_change_other_paths():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    model = SimpleNamespace(search_personal_model=lambda *a, **kw: [preference()])
    guidance, _ = grounded_guidance("just chat", [], None, model)
    request = ComposerRequest(intent="conversation", user_message="just chat", response_language="en-GB",
                              question_discipline_instruction="CONTEXTUAL_CURIOSITY:\n" + guidance)
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: "Of course.")).compose(request) == "Of course."
    request.question_discipline_instruction = ""
    question = "When is the exam?"
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: question)).compose(request) == question


@pytest.mark.parametrize("payload", ["not JSON", '[]', '{"source":"PERSONAL_MODEL","gap":[],"topic":"painting"}'])
def test_malformed_goal_is_not_an_executable_instruction(payload):
    from assistant.conversation_guidance import selected_question_goal
    assert selected_question_goal("CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + payload) is None


@pytest.mark.parametrize("language,decline,raw", [
    ("en-GB", "I don't want to talk about painting today.", "Noted, sir. I'll focus on other topics."),
    ("pt-PT", "Não me apetece falar de pintura hoje.", "Guardei essa informação."),
])
def test_output_guard_preserves_user_refusal_and_only_sanitized_reply(tmp_path, language, decline, raw):
    from assistant.personal_model import PersonalModel
    engine, local = build(tmp_path, language)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    engine.respond("lembra-te que gosto de pintar aguarelas")
    local.replies = [raw, "What draws you to painting watercolours?"]
    final = engine.respond(decline)
    assert engine._last_response_blocked
    history = engine.memory.load()
    assert history[-2:] == [{"role": "user", "content": decline}, {"role": "assistant", "content": final}]
    assert all(item["content"] != raw for item in history if item["role"] == "assistant")
    followup = engine.respond("Quero só conversar.")
    assert "?" not in followup
    assert "painting" not in followup.lower()
    assert "DECLINED_TOPIC:" in local.calls[-1]["messages"][0]["content"]
    assert len(local.calls) == 2  # one call per conversational turn, no regeneration
    assert len(engine.personal_model.list_entries()) == 1  # only the explicit save


def test_blocked_reply_still_respects_remember_false(tmp_path):
    engine, _ = build(tmp_path)
    before = engine.memory.load()
    engine._complete_turn("Don't ask about painting.", "Noted, sir.", "RESPONSE_COMPOSER", remember=False)
    assert engine._last_response_blocked
    assert engine.memory.load() == before


@pytest.mark.parametrize("language,gap,topic,reply", [
    ("pt-PT", "perspective", "projeto Atlas", "Como vês o futuro do projeto Atlas?"),
    ("en-GB", "perspective", "projeto Atlas", "What kind of management system do you envision for the regattas with Atlas?"),
    ("en-GB", "origin", "pintar aguarelas", "Where did you first learn to paint watercolours?"),
    ("en-GB", "origin", "painting", "When did you first pick up a brush?"),
    ("en-GB", "appeal", "painting", "Which part of painting appeals to you most?"),
    ("en-GB", "appeal", "pintar aguarelas", "Do you find watercolours difficult to control?"),
    ("pt-PT", "appeal", "pintar aguarelas", "Há alguma coisa nas aguarelas que te surpreenda?"),
])
def test_relevant_question_is_not_rejected_for_unrecognized_wording(language, gap, topic, reply):
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + json.dumps(
        dict(source="PERSONAL_MODEL", source_id="1", topic=topic, gap=gap))
    calls = []
    def chat(*a, **kw):
        calls.append(kw)
        return reply
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="conversation", user_message="Quero conversar um pouco.",
        question_discipline_instruction=instruction, response_language=language))
    assert result == reply
    assert len(calls) == 1


def test_relaxed_question_guard_still_enforces_one_question():
    from assistant.conversation_guidance import guard_selected_question
    instruction = 'CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:{"source":"PERSONAL_MODEL","topic":"painting","gap":"appeal"}'
    reply = "Of course. What draws you to painting? Where did you learn?"
    assert guard_selected_question(reply, instruction, "en-GB") == "Of course."
