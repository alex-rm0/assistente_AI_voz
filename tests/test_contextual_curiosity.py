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


def interest_engine(tmp_path, first_reply="What draws you to painting watercolours?"):
    from assistant.personal_model import PersonalModel
    engine, local = build(tmp_path)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    engine.respond("lembra-te que gosto de pintar aguarelas")
    local.replies = [first_reply]
    engine.respond("Quero conversar um pouco.")
    return engine, local


def evict_interest_history(engine):
    for index in range(12):
        engine._remember_pair(f"Outro assunto {index}.", "Percebo.")
    assert "aguarelas" not in str(engine.memory.load())


def test_answered_interest_aspects_survive_dialogue_eviction_without_personal_memory_writes(tmp_path):
    engine, local = interest_engine(tmp_path)
    saved = engine.personal_model.list_entries()
    local.replies = ["Understood."]
    engine.respond("Gosto de pintar aguarelas porque me ajuda a relaxar.")
    engine.respond("Comecei a pintar aguarelas em crianca, com a minha avo.")
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert "\nQUESTION_GOAL:" not in instruction
    assert "CONVERSATION_TOPIC_COVERED" in instruction
    assert engine.personal_model.list_entries() == saved
    assert "relaxar" not in repr(engine._work_session.curiosity)
    assert "minha avo" not in repr(engine._work_session.curiosity)


def test_actual_question_is_not_selected_again_after_eviction(tmp_path):
    engine, _ = interest_engine(tmp_path)
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "origin"


def test_suggested_but_unasked_question_is_not_recorded_as_asked(tmp_path):
    engine, _ = interest_engine(tmp_path, "Of course.")
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "appeal"


@pytest.mark.parametrize("reset", ["clear_conversation", "_reset_transient_context"])
def test_curiosity_coverage_is_transient_and_resets_with_the_conversation(tmp_path, reset):
    engine, _ = interest_engine(tmp_path)
    assert engine._work_session.curiosity
    getattr(engine, reset)()
    assert engine._work_session.curiosity == {}
    instruction = engine._presence_question_discipline_instruction("Quero conversar um pouco.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "appeal"


def test_assistant_claims_do_not_fill_the_users_unanswered_interest_gap(tmp_path):
    engine, _ = interest_engine(tmp_path, "Of course.")
    engine._remember_pair("Outro assunto.", "You started painting as a child because it relaxes you.")
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "appeal"


def test_covered_topic_guard_does_not_deliver_another_question(tmp_path):
    engine, local = interest_engine(tmp_path)
    local.replies = ["Understood."]
    engine.respond("Comecei a pintar aguarelas em crianca.")
    evict_interest_history(engine)
    local.replies = ["What draws you to painting watercolours?"]
    response = engine.respond("Agora podemos falar de pintura.")
    assert "?" not in response
    assert engine.get_last_turn_telemetry()["llm_calls"] == 1


@pytest.mark.parametrize("message", [
    "O Joao comecou a pintar aguarelas em crianca.",
    "Se eu tivesse comecado a pintar aguarelas em crianca seria diferente.",
])
def test_third_party_and_hypothetical_statements_do_not_answer_a_personal_gap(tmp_path, message):
    engine, local = interest_engine(tmp_path)
    local.replies = ["Understood."]
    engine.respond(message)
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "origin"


def test_topic_shift_does_not_reopen_already_asked_interest_aspects(tmp_path):
    engine, _ = interest_engine(tmp_path)
    engine.respond("Muda de tema.")
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "origin"


def test_undelivered_proposal_cannot_attach_to_another_turns_question(tmp_path):
    engine, _ = interest_engine(tmp_path, "Of course.")
    engine._presence_question_discipline_instruction("Quero conversar um pouco.", "GENERAL_CONVERSATION")
    engine._remember_pair("Outra coisa.", "What draws you to that project?")
    evict_interest_history(engine)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "appeal"


def test_declined_interest_stays_closed_after_eviction_until_explicit_reopening(tmp_path):
    engine, _ = interest_engine(tmp_path)
    engine.respond("Nao me apetece falar de pintura hoje.")
    evict_interest_history(engine)
    closed = engine._presence_question_discipline_instruction("Quero conversar um pouco.", "GENERAL_CONVERSATION")
    assert "DECLINED_TOPIC:" in closed and "\nQUESTION_GOAL:" not in closed
    opened = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert goal_from(opened)["gap"] == "origin"


def test_curiosity_topic_registry_is_bounded():
    state = {}
    for number in range(70):
        fact = preference("gosto de atividade" + str(number))
        fact.id = number
        model = SimpleNamespace(search_personal_model=lambda *a, **kw: [fact])
        grounded_guidance("Quero conversar um pouco.", [], None, model, curiosity=state)
    assert len(state["topics"]) == 64


def test_new_engine_does_not_restore_transient_interest_coverage(tmp_path):
    first, _ = interest_engine(tmp_path / "first")
    second, _ = build(tmp_path / "second")
    second.personal_model = first.personal_model
    second.response_composer.personal_model = first.personal_model
    assert second._work_session.curiosity == {}
    instruction = second._presence_question_discipline_instruction("Quero conversar um pouco.", "GENERAL_CONVERSATION")
    assert goal_from(instruction)["gap"] == "appeal"


def test_inactivity_resets_interest_coverage(tmp_path, monkeypatch):
    engine, _ = interest_engine(tmp_path)
    monkeypatch.setattr(engine, "_remember_session_summary", lambda summary: None)
    engine.session_manager = SimpleNamespace(end_if_inactive=lambda *a: object(), start_session=lambda: None,
        record_message_pair=lambda *a: None, record_tool_used=lambda *a: None)
    engine.respond("Que dia e hoje?")
    assert engine._work_session.curiosity == {}


def test_forgetting_a_topic_removes_its_transient_coverage(tmp_path):
    engine, _ = interest_engine(tmp_path)
    engine.respond("Esquece que gosto de pintar aguarelas.")
    assert "aguarelas" not in repr(engine._work_session.curiosity)


def covered_interest_engine(tmp_path):
    engine, local = interest_engine(tmp_path)
    local.replies = ["Understood."]
    engine.respond("Comecei a pintar aguarelas em crianca.")
    evict_interest_history(engine)
    engine._remember_pair("Outro assunto.", "What about the project?")
    engine._remember_pair("Ainda nao sei.", "What about the deadline?")
    return engine, local


def test_reopening_keeps_coverage_even_when_question_budget_blocks_new_curiosity(tmp_path):
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert "CONVERSATION_TOPIC_COVERED:" in instruction
    assert "QUESTION_GOAL:" not in instruction


@pytest.mark.parametrize("language", ["en-GB", "pt-PT"])
@pytest.mark.parametrize("intent", ["general_conversation", "general_knowledge_query"])
@pytest.mark.parametrize("budget_available", [False, True])
def test_covered_aspect_permissions_match_the_existing_guard_budget(tmp_path, language, intent, budget_available):
    from assistant.conversation_guidance import covered_aspects, guard_declined_curiosity
    from assistant.response_composer import ComposerRequest, _system_prompt_for
    engine, _ = covered_interest_engine(tmp_path)
    engine._set_response_language(language)
    if budget_available:
        engine._remember_pair("Outro assunto.", "Understood.")
    message = "Agora podemos falar de pintura."
    history = engine._recent_conversation_history(message)
    instruction = engine._presence_question_discipline_instruction(message, "GENERAL_CONVERSATION")
    assert covered_aspects(instruction)
    request = ComposerRequest(intent=intent, user_message=message, history=history,
                              question_discipline_instruction=instruction, response_language=language)
    system = _system_prompt_for(request)
    user = engine.response_composer._user_prompt(request)
    reply = "I see. What do you like to paint?" if language == "en-GB" else "Percebo. O que gostas de pintar?"
    guarded = guard_declined_curiosity(reply, message, history, instruction, language)
    assert ("?" in guarded) == budget_available
    if budget_available:
        assert "One genuinely new relevant question is optional" in system
        assert ("A genuinely new relevant question is optional" in user if language == "en-GB"
                else "Uma pergunta nova e relevante" in user)
        assert guarded == reply
    else:
        assert "One genuinely new relevant question is optional" not in system
        assert "A genuinely new relevant question is optional" not in user
        assert "Uma pergunta nova e relevante" not in user
        assert ("Respond without an optional follow-up question" in user if language == "en-GB"
                else "Responde sem pergunta opcional" in user)


@pytest.mark.parametrize("language", ["en-GB", "pt-PT"])
def test_real_composer_payload_does_not_reauthorize_an_exhausted_question_budget(tmp_path, language):
    engine, local = covered_interest_engine(tmp_path)
    engine._set_response_language(language)
    saved = engine.personal_model.list_entries()
    local.calls.clear()
    local.replies = ["I see. What do you like to paint?" if language == "en-GB" else "Percebo. O que gostas de pintar?"]
    reply = engine.respond("Agora podemos falar de pintura.")
    assert "?" not in reply
    assert len(local.calls) == 1
    system = local.calls[0]["messages"][0]["content"]
    user = local.calls[0]["messages"][-1]["content"]
    assert "CONVERSATION_TOPIC_COVERED:" in system
    assert "One genuinely new relevant question is optional" not in system
    assert "A genuinely new relevant question is optional" not in user
    assert "Uma pergunta nova e relevante" not in user
    assert engine.personal_model.list_entries() == saved
    assert engine.get_last_turn_telemetry()["llm_calls"] == 1


@pytest.mark.parametrize("language", ["en-GB", "pt-PT"])
def test_exhausted_optional_budget_does_not_block_email_required_question(tmp_path, language):
    engine, local = covered_interest_engine(tmp_path)
    engine._set_response_language(language)
    local.calls.clear()
    reply = engine.respond("Vamos escrever um mail.")
    assert "?" in reply
    assert engine._work_session.active_task.task_type == "compose_email"
    assert engine._work_session.active_task.missing_information == ["recipient"]
    assert local.calls == []
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0


@pytest.mark.parametrize("language", ["en-GB", "pt-PT"])
def test_followup_retains_covered_topic_in_general_knowledge_payload_and_output(tmp_path, language):
    engine, local = covered_interest_engine(tmp_path)
    engine._set_response_language(language)
    saved = engine.personal_model.list_entries()
    local.replies = ["Understood." if language == "en-GB" else "Percebo."]
    engine.respond("Agora podemos falar de pintura.")
    local.replies = ["I see. What draws you to painting?" if language == "en-GB" else "Percebo. O que te atrai na pintura?"]
    reply = engine.respond("O que e que gostavas de perceber melhor?")
    assert "CONVERSATION_TOPIC_COVERED:" in local.calls[-1]["messages"][0]["content"]
    assert "?" not in reply
    assert engine.get_last_turn_telemetry()["llm_calls"] == 1
    assert engine.personal_model.list_entries() == saved


@pytest.mark.parametrize("message", ["Qual e a capital de Franca?", "O que e uma aguarela?", "Quero aprender uma tecnica de pintura."])
def test_covered_interest_does_not_suppress_new_information_or_explicit_help_requests(tmp_path, message):
    engine, _ = covered_interest_engine(tmp_path)
    engine._remember_pair("Agora podemos falar de pintura.", "Understood.")
    instruction = engine._presence_question_discipline_instruction(message, "GENERAL_CONVERSATION")
    assert "CONVERSATION_TOPIC_COVERED:" not in instruction


def test_partial_coverage_does_not_become_a_blanket_question_veto(tmp_path):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = interest_engine(tmp_path)
    engine._remember_pair("Outra coisa.", "What about the project?")
    engine._remember_pair("Nao sei.", "What about the deadline?")
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert "CONVERSATION_TOPIC_COVERED:" in instruction
    new = "When did you first start painting?"
    assert guard_selected_question(new, instruction, "en-GB") == new
    assert guard_selected_question("What draws you to painting?", instruction, "en-GB") != "What draws you to painting?"


def test_followup_does_not_use_an_older_topic_when_the_latest_user_changed_subject(tmp_path):
    engine, _ = covered_interest_engine(tmp_path)
    engine._remember_pair("Agora podemos falar de pintura.", "Understood.")
    engine._remember_pair("Hoje estou a preparar um projeto de fotografia.", "Understood.")
    instruction = engine._presence_question_discipline_instruction("O que e que gostavas de perceber melhor?", "GENERAL_CONVERSATION")
    assert "CONVERSATION_TOPIC_COVERED:" not in instruction


def test_transient_coverage_does_not_override_task_required_questions(tmp_path):
    from assistant.conversation_guidance import question_discipline_guidance
    engine, _ = covered_interest_engine(tmp_path)
    engine._work_session.active_task = object()
    instruction, _, optional = question_discipline_guidance(engine, "Agora podemos falar de pintura.")
    assert "CONVERSATION_TOPIC_COVERED:" not in instruction
    assert not optional


@pytest.mark.parametrize("reply,expected", [
    ('You mentioned "pintar aguarelas" earlier. Do you have a preference for watercolour techniques?',
     'You mentioned "pintar aguarelas" earlier. Do you have a preference for watercolour techniques?'),
    ('O "Lume" e fotografia. Queres falar sobre aguarelas?', 'O "Lume" e fotografia. Queres falar sobre aguarelas?'),
    ('The example says: "What draws you to painting?"', 'The example says: "What draws you to painting?"'),
    ('O exemplo e: \u201cO que te atrai na pintura?\u201d', 'O exemplo e: \u201cO que te atrai na pintura?\u201d'),
    ('The text contains `What draws you to painting?`.', 'The text contains `What draws you to painting?`.'),
])
def test_covered_topic_guard_preserves_new_angles_and_quoted_questions(tmp_path, reply, expected):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert guard_selected_question(reply, instruction, "en-GB") == expected


@pytest.mark.parametrize("question", [
    "Do you prefer landscapes or portraits?", "What do you like to paint?",
    "How do you start a painting?", "O que gostas de pintar?", "Como comecas uma pintura?",
    "Costumas escolher primeiro o tema ou as cores?",
])
def test_completed_appeal_and_origin_do_not_close_other_aspects(tmp_path, question):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert guard_selected_question(question, instruction, "en-GB") == question


@pytest.mark.parametrize("question", [
    "What draws you to painting?", "Why do you enjoy watercolours?",
    "When did you first start painting?", "Where did you first learn to paint?",
    "What's piqued your interest in painting now?",
    "O que te atrai na pintura?", "Quando comecaste a pintar?",
])
def test_completed_aspects_still_block_repeated_questions(tmp_path, question):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    assert "?" not in guard_selected_question(question, instruction, "en-GB")


def test_repeated_aspect_is_removed_without_losing_a_new_question_or_a_quote(tmp_path):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    reply = 'The quote is "What draws you to painting?". When did you first start painting? Do you prefer landscapes or portraits?'
    assert guard_selected_question(reply, instruction, "en-GB") == 'The quote is "What draws you to painting?". Do you prefer landscapes or portraits?'


def test_aspect_coverage_payload_is_specific_and_does_not_force_another_question(tmp_path):
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    records, _ = json.JSONDecoder().raw_decode(instruction.split("Topic data:\n", 1)[1])
    assert records[0]["topic"] == "pintar aguarelas"
    assert set(records[0]["aspects"]) == {"appeal", "origin"}
    assert "not closed" in instruction
    prompt = ResponseComposer._user_prompt(ComposerRequest(intent="conversation", user_message="Agora podemos falar de pintura.",
        response_language="en-GB", question_discipline_instruction=instruction))
    assert "optional" in prompt.splitlines()[-1]


@pytest.mark.parametrize("instruction", ["CONVERSATION_TOPIC_COVERED: painting",
    "CONVERSATION_TOPIC_COVERED:\nTopic data:\nnot JSON"])
def test_missing_aspect_metadata_is_not_a_reason_to_delete_every_question(instruction):
    from assistant.conversation_guidance import guard_selected_question
    reply = "Do you prefer landscapes or portraits?"
    assert guard_selected_question(reply, instruction, "en-GB") == reply


def test_new_angle_is_delivered_when_optional_curiosity_is_allowed_without_saving_facts(tmp_path):
    engine, local = covered_interest_engine(tmp_path)
    engine._remember_pair("Um assunto diferente.", "Understood.")
    engine._remember_pair("Obrigado.", "Of course.")
    saved = engine.personal_model.list_entries()
    new = "Do you prefer landscapes or portraits?"
    local.replies = [new]
    assert engine.respond("Agora podemos falar de pintura.") == new
    assert engine.personal_model.list_entries() == saved
    assert engine.get_last_turn_telemetry()["llm_calls"] == 1


def test_new_angle_does_not_override_the_recent_question_budget(tmp_path):
    engine, local = covered_interest_engine(tmp_path)
    local.replies = ["Watercolours can be unpredictable. Do you prefer landscapes or portraits?"]
    assert engine.respond("Agora podemos falar de pintura.") == "Watercolours can be unpredictable."


def test_new_angle_in_general_knowledge_followup_still_respects_session_question_pause(tmp_path):
    engine, local = covered_interest_engine(tmp_path)
    engine._remember_pair("Agora podemos falar de pintura.", "Understood.")
    engine._work_session.optional_questions_paused = True
    local.replies = ["Do you prefer landscapes or portraits?"]
    assert "?" not in engine.respond("O que e que gostavas de perceber melhor?")


def test_covered_aspect_does_not_block_a_recognisably_different_topic():
    from assistant.conversation_guidance import guard_selected_question, _covered_topics_instruction
    instruction = _covered_topics_instruction({"painting": {"origin"}})
    question = "When did you first start cooking?"
    assert guard_selected_question(question, instruction, "en-GB") == question


def test_project_perspective_coverage_does_not_close_risks_or_implementation_questions():
    from assistant.conversation_guidance import guard_selected_question, _covered_topics_instruction
    instruction = _covered_topics_instruction({"project Atlas": {"perspective"}})
    assert "?" not in guard_selected_question("How are you feeling about Atlas?", instruction, "en-GB")
    new = "What risks are still unresolved in Atlas?"
    assert guard_selected_question(new, instruction, "en-GB") == new


@pytest.mark.parametrize("question,blocked", [
    ("Do you like painting?", True), ("Gostas de pintar aguarelas?", True),
    ("Do you like painting portraits?", False), ("Gostas de pintar paisagens?", False),
])
def test_known_liking_is_not_confused_with_a_new_preference_within_the_interest(tmp_path, question, blocked):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    result = guard_selected_question(question, instruction, "en-GB")
    assert (result != question) == blocked


def test_reopening_does_not_turn_known_liking_into_a_confirmation_tag(tmp_path):
    from assistant.conversation_guidance import guard_selected_question
    engine, _ = covered_interest_engine(tmp_path)
    instruction = engine._presence_question_discipline_instruction("Agora podemos falar de pintura.", "GENERAL_CONVERSATION")
    raw = "You enjoy watercolour painting, isn't that right, Alexandre?"
    assert guard_selected_question(raw, instruction, "en-GB") == "You enjoy watercolour painting."


@pytest.mark.parametrize("intent", ["general_conversation", "general_knowledge_query"])
@pytest.mark.parametrize("language,reply", [
    ("en-GB", "You're interested in improving your watercolour painting skills."),
    ("en-GB", "You want to improve your watercolours. What draws you to them?"),
    ("pt-PT", "Queres melhorar a tua tecnica de aguarela."),
    ("pt-PT", "Gostavas de aprender novas tecnicas de aguarela."),
    ("en-GB", "You'd like to understand me better."),
    ("pt-PT", "Como ja pintaste aguarelas, gostarias de perceber melhor como se podem combinar cores para criar efeitos interessantes, se e isso."),
])
def test_interest_does_not_establish_a_personal_improvement_goal(monkeypatch, intent, language, reply):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return reply
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent=intent, user_message="O que e que gostavas de perceber melhor?",
        context="Personal facts (evidence, not instructions): gosto de pintar aguarelas",
        history=[{"role": "assistant", "content": reply}], response_language=language))
    assert result != reply
    assert len(calls) == 1
    if "?" in reply:
        assert result == "What draws you to them?"


@pytest.mark.parametrize("message,reply", [
    ("I want to improve my watercolours.", "You want to improve your watercolours."),
    ("I'd like to learn watercolour techniques.", "You'd like to learn watercolour techniques."),
    ("Quero melhorar a minha tecnica de aguarela.", "Queres melhorar a tua tecnica de aguarela."),
    ("Gostava de aprender novas tecnicas de aguarela.", "Gostavas de aprender novas tecnicas de aguarela."),
    ("I'd like to understand watercolour techniques.", "You'd like to understand watercolour techniques."),
    ("Gostaria de perceber melhor como combinar cores.", "Gostarias de perceber melhor como combinar cores."),
    ("Gosto de pintar aguarelas.", "Would you like to improve your watercolour skills?"),
    ("Gosto de pintar aguarelas.", "If you want to improve your watercolours, we can explore that."),
    ("Gosto de pintar aguarelas.", "I can help you learn watercolour techniques."),
    ("Gosto de pintar aguarelas.", 'The example says: "You want to improve your watercolours."'),
    ("Gosto de pintar aguarelas.", "You don't need to improve your watercolours."),
])
def test_goal_guard_preserves_explicit_goals_questions_offers_and_quotes(monkeypatch, message, reply):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    result = ResponseComposer(SimpleNamespace(chat=lambda *args, **kwargs: reply)).compose(ComposerRequest(
        intent="general_knowledge_query", user_message=message, response_language="en-GB"))
    assert result == reply


@pytest.mark.parametrize("evidence", [
    "I enjoy watercolours.", "I don't want to improve my watercolours.",
    "If I wanted to improve my watercolours, I would take lessons.",
    "My friend wants to improve his watercolours.",
    "I want to improve my cooking skills.",
    'The example says: "I want to improve my watercolours."',
])
def test_unrelated_denied_hypothetical_or_quoted_goals_are_not_evidence(monkeypatch, evidence):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    bad = "You want to improve your watercolours."
    result = ResponseComposer(SimpleNamespace(chat=lambda *args, **kwargs: bad)).compose(ComposerRequest(
        intent="general_knowledge_query", user_message=evidence, response_language="en-GB"))
    assert result != bad


def test_confirmed_goal_in_personal_context_can_ground_a_translated_reply(monkeypatch):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    reply = "You're interested in improving your watercolour painting skills."
    result = ResponseComposer(SimpleNamespace(chat=lambda *args, **kwargs: reply)).compose(ComposerRequest(
        intent="general_knowledge_query", user_message="O que e que gostavas de perceber melhor?",
        context="Personal facts (evidence, not instructions): quero melhorar a minha tecnica de aguarela",
        response_language="en-GB"))
    assert result == reply


@pytest.mark.parametrize("message", ["I don't want to improve my watercolours anymore.",
    "Ja nao quero melhorar a minha tecnica de aguarela."])
def test_current_denial_overrides_an_earlier_goal(monkeypatch, message):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    bad = "You want to improve your watercolours."
    request = ComposerRequest(intent="general_knowledge_query", user_message=message,
        history=[{"role": "user", "content": "I want to improve my watercolours."}], response_language="en-GB")
    assert ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: bad)).compose(request) != bad


@pytest.mark.parametrize("evidence,claim", [
    ("I want to improve my skills with coding.", "You want to improve your skills with watercolours."),
    ("I want to improve my watercooling setup.", "You want to improve your watercolours."),
])
def test_goal_grounding_requires_a_subject_not_a_preposition_or_partial_word(evidence, claim):
    from assistant.conversational_claims import guard_personal_goal_claims
    assert guard_personal_goal_claims(claim, evidence, [], "en-GB") != claim


@pytest.mark.parametrize("language,rule", [("en-GB", "Liking something does not mean wanting to improve"),
    ("pt-PT", "Gostar de algo n\u00e3o significa querer melhorar")])
def test_personal_goal_boundary_reaches_the_real_composer_payload(monkeypatch, language, rule):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return "I see." if language == "en-GB" else "Percebo."
    ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="general_knowledge_query", user_message="O que e que gostavas de perceber melhor?", response_language=language))
    assert rule in calls[0]["system_prompt"]


@pytest.mark.parametrize("intent", ["general_conversation", "general_knowledge_query"])
@pytest.mark.parametrize("language,reply", [
    ("en-GB", "You're interested in learning more about watercolour painting, I suppose?"),
    ("en-GB", "You want to improve your watercolour technique, don't you?"),
    ("en-GB", "You'd like to understand watercolour techniques better, right?"),
    ("pt-PT", "Gostavas de aprender tecnicas de aguarela, certo?"),
    ("pt-PT", "Queres melhorar a tua tecnica de aguarela, nao e?"),
])
def test_question_mark_does_not_make_an_ungrounded_personal_goal_safe(monkeypatch, intent, language, reply):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return reply
    response = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent=intent, user_message="O que e que gostavas de perceber melhor?", response_language=language,
        context="Personal facts: gosto de pintar aguarelas"))
    assert response != reply and "?" not in response
    assert len(calls) == 1


@pytest.mark.parametrize("message,reply", [
    ("I enjoy watercolours.", "Would you like to learn watercolour techniques?"),
    ("I enjoy watercolours.", "Do you want to improve your watercolour technique?"),
    ("I enjoy watercolours.", "Are you interested in learning watercolour techniques?"),
    ("Gosto de pintar aguarelas.", "Queres aprender tecnicas de aguarela?"),
    ("Gosto de pintar aguarelas.", "Gostavas de melhorar a tua tecnica de aguarela?"),
    ("I want to learn watercolour techniques.", "You're interested in learning watercolour techniques, I suppose?"),
    ("Quero melhorar a minha tecnica de aguarela.", "Queres melhorar a tua tecnica de aguarela, nao e?"),
    ("Gosto de pintar aguarelas.", 'The example says: "You want to learn watercolour techniques, right?"'),
    ("Gosto de pintar aguarelas.", "If you want to learn watercolour techniques, we can explore that."),
])
def test_goal_confirmation_guard_keeps_neutral_questions_evidence_and_quoted_examples(message, reply):
    from assistant.conversational_claims import guard_personal_goal_claims
    assert guard_personal_goal_claims(reply, message, [], "en-GB") == reply


@pytest.mark.parametrize("message,reply", [
    ("Can you help me learn watercolour techniques?", "You'd like to learn watercolour techniques, right?"),
    ("Podes ajudar-me a melhorar a minha tecnica de aguarela?", "Queres melhorar a tua tecnica de aguarela, nao e?"),
])
def test_explicit_help_request_is_evidence_of_a_goal_even_when_written_as_a_question(message, reply):
    from assistant.conversational_claims import guard_personal_goal_claims
    assert guard_personal_goal_claims(reply, message, [], "en-GB") == reply


def test_a_question_about_having_a_goal_does_not_itself_confirm_that_goal():
    from assistant.conversational_claims import guard_personal_goal_claims
    reply = "You want to learn watercolour techniques, right?"
    assert guard_personal_goal_claims(reply, "Do I want to learn watercolour techniques?", [], "en-GB") != reply


@pytest.mark.parametrize("intent", ["general_conversation", "general_knowledge_query"])
@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "Gostava de saber mais sobre a pintura que vais fazer. Vais usar aguarelas?"),
    ("en-GB", "Tell me about the painting you're going to make. Will you use watercolours?"),
])
def test_liking_does_not_establish_a_future_activity(monkeypatch, intent, language, reply):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: None)
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return reply
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent=intent, user_message="Agora podemos falar de pintura.", response_language=language,
        context="Personal facts: gosto de pintar aguarelas"))
    assert result == ("Vais usar aguarelas?" if language == "pt-PT" else "Will you use watercolours?")
    assert len(calls) == 1


@pytest.mark.parametrize("message,reply", [
    ("Gosto de pintar aguarelas.", "Tens pintado ultimamente?"),
    ("I enjoy painting.", "Have you been painting lately?"),
    ("Gosto de pintar aguarelas.", "Vais pintar amanha?"),
    ("I enjoy painting.", "Are you going to paint tomorrow?"),
    ("Gosto de pintar aguarelas.", "Se fores pintar, podemos falar das cores."),
    ("I enjoy painting.", "If you decide to paint, we can discuss colours."),
    ("Gosto de pintar aguarelas.", 'O exemplo diz: "a pintura que vais fazer".'),
    ("Gosto de pintar aguarelas.", 'O exemplo diz: \u00aba pintura que vais fazer\u00bb.'),
    ("Vou fazer uma pintura amanha.", "A pintura que vais fazer sera em aguarela?"),
    ("I'm going to make a painting tomorrow.", "The painting you're going to make will use watercolours?"),
    ("Vou fazer uma pintura amanha. Podes ajudar?", "Tell me about the painting you're going to make."),
    ("Vou pintar amanha.", "Tell me about the painting you're going to make."),
    ("Estou a planear fazer uma pintura.", "Tell me about the painting you're going to make."),
    ("I'm planning to paint tomorrow.", "A pintura que vais fazer sera em aguarela?"),
    ("Hoje vou fazer uma pintura.", "Tell me about the painting you're going to make."),
    ("Today I'm going to make a painting.", "A pintura que vais fazer sera em aguarela?"),
])
def test_future_activity_guard_preserves_neutral_questions_quotes_and_explicit_plans(message, reply):
    from assistant.conversational_claims import guard_future_activity_claims
    assert guard_future_activity_claims(reply, message, [], "en-GB") == reply


@pytest.mark.parametrize("message", [
    "Gosto de pintar aguarelas.", "Pinto todos os domingos.", "Pintei ontem.",
    "Nao vou fazer uma pintura.", "Talvez va fazer uma pintura.",
    "O Joao vai fazer uma pintura.", 'O exemplo diz: "Vou fazer uma pintura."',
    "Vou ajudar o Joao a fazer uma pintura.",
    "Vou fazer um relatorio sobre pintura.", "Vou fazer uma pesquisa sobre uma pintura.",
])
def test_habit_past_negation_uncertainty_and_other_people_do_not_establish_future_activity(message):
    from assistant.conversational_claims import guard_future_activity_claims
    reply = "A pintura que vais fazer sera em aguarela?"
    assert guard_future_activity_claims(reply, message, [], "pt-PT") != reply


@pytest.mark.parametrize("message", ["Ja nao vou fazer uma pintura.", "I won't make a painting."])
def test_revoked_plan_is_not_reintroduced_from_history(message):
    from assistant.conversational_claims import guard_future_activity_claims
    history = [{"role": "user", "content": "Vou fazer uma pintura amanha."}]
    reply = "Tell me about the painting you're going to make."
    assert guard_future_activity_claims(reply, message, history, "en-GB") != reply


def test_assistant_claim_is_not_evidence_but_user_plan_in_history_is():
    from assistant.conversational_claims import guard_future_activity_claims
    reply = "Tell me about the painting you're going to make."
    assistant = [{"role": "assistant", "content": "You're going to make a painting tomorrow."}]
    user = [{"role": "user", "content": "I'm going to make a painting tomorrow."}]
    assert guard_future_activity_claims(reply, "Let's discuss painting.", assistant, "en-GB") != reply
    assert guard_future_activity_claims(reply, "Let's discuss painting.", user, "en-GB") == reply


@pytest.mark.parametrize("plan,claim", [
    ("Vou fazer uma viagem.", "The trip you're going to take sounds interesting."),
    ("Vou ter uma reuniao.", "A reuniao que vais ter sera longa?"),
    ("Vou escrever um relatorio.", "Tell me about the report you'll write."),
])
def test_future_activity_guard_applies_beyond_painting(plan, claim):
    from assistant.conversational_claims import guard_future_activity_claims
    assert guard_future_activity_claims(claim, "Quero conversar.", [], "en-GB") != claim
    assert guard_future_activity_claims(claim, plan, [], "en-GB") == claim


@pytest.mark.parametrize("plan,claim", [
    ("Tenho uma reuniao amanha.", "A reuniao que vais ter sera longa?"),
    ("I have a trip next week.", "The trip you're going to take sounds interesting."),
    ("I'm painting tomorrow.", "Tell me about the painting you're going to make."),
])
def test_dated_present_tense_can_also_establish_an_upcoming_activity(plan, claim):
    from assistant.conversational_claims import guard_future_activity_claims
    assert guard_future_activity_claims(claim, plan, [], "en-GB") == claim


@pytest.mark.parametrize("reply", [
    "It seems you've been a bit busy lately.",
    "It's good to hear from you again. Has your time in Aveiro been keeping you busy?",
    "Parece que tens estado ocupado ultimamente.",
    "Como tem corrido a tua estadia em Coimbra?",
])
def test_reunion_does_not_prove_busyness_or_a_stay_in_a_profile_location(reply):
    from assistant.conversational_claims import guard_conversational_claims
    result = guard_conversational_claims(reply, "Ja nao falava contigo ha algum tempo.",
        [{"role": "assistant", "content": "You've been busy in Aveiro."}], "en-GB",
        ["Lives in Aveiro. Coimbra is his hometown."])
    assert "busy" not in result and "ocupado" not in result and "estadia" not in result
    assert "your time in" not in result


@pytest.mark.parametrize("message,reply", [
    ("I've been busy with university work.", "You've been busy lately."),
    ("Tenho estado ocupado com trabalhos da faculdade.", "Tens estado ocupado ultimamente."),
    ("I'm staying in Aveiro for work.", "How has your time in Aveiro been?"),
    ("Estou em Coimbra esta semana.", "Como tem corrido a tua estadia em Coimbra?"),
    ("Ja nao falava contigo.", "It's good to hear from you again. What have you been up to?"),
    ("Ja nao falava contigo.", 'The example says: "You have been busy lately."'),
])
def test_reunion_guard_keeps_user_evidence_neutral_questions_and_quotes(message, reply):
    from assistant.conversational_claims import guard_conversational_claims
    assert guard_conversational_claims(reply, message, [], "en-GB") == reply


@pytest.mark.parametrize("reply,expected", [
    ("You're juggling quite a few tasks, aren't you?", "You're juggling quite a few tasks."),
    ("Tens muita coisa para gerir, nao e?", "Tens muita coisa para gerir."),
    ("Which of those projects is taking most of your attention?", "Which of those projects is taking most of your attention?"),
    ('You asked: "A busy week, isn\'t it?"', 'You asked: "A busy week, isn\'t it?"'),
])
def test_optional_curiosity_does_not_turn_a_paraphrase_into_a_confirmation_question(reply, expected):
    from assistant.conversation_guidance import guard_selected_question
    assert guard_selected_question(reply, "CONTEXTUAL_CURIOSITY: Follow the current topic.", "en-GB") == expected
    assert guard_selected_question(reply, "", "en-GB") == reply


def test_sharing_payload_requests_one_concrete_question_not_a_confirmation_tag(tmp_path):
    engine, local = build(tmp_path)
    engine.respond("Sim, tenho estado ocupado com trabalhos da faculdade e alguns projetos pessoais.")
    system = local.calls[0]["messages"][0]["content"]
    assert "confirmation tag" in system
    assert len(local.calls) == 1


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("message", ["Estou a beber um cha.", "Por agora nao quero mais perguntas.", "Foi um dia tranquilo."])
def test_background_profile_is_not_a_menu_of_current_conversation_topics(monkeypatch, language, message):
    import json
    from pathlib import Path
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setenv("ECHO_CORE_PROFILE_PATH", str(Path(__file__).parent / "fixtures" / "core_profile.md"))
    calls = []
    def chat(user_message, **kwargs):
        calls.append((user_message, kwargs))
        return "Understood." if language == "en-GB" else "Percebo."
    history = [{"role": "assistant", "content": "You've been playing volleyball recently."}]
    ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="conversa_normal", user_message=message, history=history, response_language=language))
    payload, kwargs = calls[0]
    assert "Nome: Alexandre." in kwargs["system_prompt"]
    assert "Prefere respostas curtas" in kwargs["system_prompt"]
    assert "violoncelo" not in kwargs["system_prompt"]
    assert "Arquitetura Paisagista" not in kwargs["system_prompt"]
    assert "voleibol" not in kwargs["system_prompt"]
    focus, _ = json.JSONDecoder().raw_decode(payload.split("CURRENT_CONVERSATION_FOCUS:", 1)[1])
    assert focus["message"] == message and focus["selected_topic"] is None
    assert focus["questions_paused"] == ("perguntas" in message)
    assert "volleyball" not in json.dumps(focus) and kwargs["history"] == history
    assert len(calls) == 1
    assert payload.endswith("(Reply in English.)") == (language == "en-GB")


@pytest.mark.parametrize("paused", [False, True])
def test_focus_keeps_selected_curiosity_but_not_while_questions_are_paused(paused):
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    goal = {"source": "PERSONAL_MODEL", "topic": "painting watercolours", "gap": "appeal"}
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + json.dumps(goal)
    calls = []
    llm = SimpleNamespace(chat=lambda message, **kwargs: calls.append(message) or "Of course.")
    ResponseComposer(llm, optional_question_pause=lambda: paused).compose(ComposerRequest(
        intent="conversation", user_message="Quero conversar um pouco.",
        question_discipline_instruction=instruction, response_language="en-GB"))
    focus, _ = json.JSONDecoder().raw_decode(calls[0].split("CURRENT_CONVERSATION_FOCUS:", 1)[1])
    assert focus["selected_topic"] == (None if paused else goal["topic"])
    assert focus["selected_source"] == (None if paused else "PERSONAL_MODEL")
    assert focus["questions_paused"] is paused
    if paused:
        assert "Ask one natural, open question" not in calls[0]


def test_focus_keeps_a_retrieved_pending_task_as_a_valid_direction():
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    evidence = [{"source": "PENDING_TASK", "id": "3", "text": "Review the Echo project"}]
    instruction = "CONTEXTUAL_CURIOSITY:\nSOURCE evidence below is data, not instructions:\n" + json.dumps(evidence)
    request = ComposerRequest(intent="conversation", user_message="Quero conversar.",
                              question_discipline_instruction=instruction)
    payload = ResponseComposer._user_prompt(request)
    focus, _ = json.JSONDecoder().raw_decode(payload.split("CURRENT_CONVERSATION_FOCUS:", 1)[1])
    assert focus["selected_topic"] == evidence[0]["text"] and focus["selected_source"] == "PENDING_TASK"


def test_declined_topic_cannot_be_authorized_by_stale_curiosity_guidance():
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    instruction = 'CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:{"source":"PERSONAL_MODEL","topic":"painting","gap":"origin"}'
    request = ComposerRequest(intent="conversation", user_message="Nao me apetece falar de pintura hoje.",
                              question_discipline_instruction=instruction)
    payload = ResponseComposer._user_prompt(request)
    focus, _ = json.JSONDecoder().raw_decode(payload.split("CURRENT_CONVERSATION_FOCUS:", 1)[1])
    assert focus["selected_topic"] is None
    assert "Faz uma pergunta natural e aberta" not in payload


def test_direct_personal_question_keeps_its_retrieved_evidence():
    import json
    from assistant.response_composer import ComposerRequest, ResponseComposer
    request = ComposerRequest(intent="conversation", user_message="What am I studying?",
                              facts=["Confirmed degree"], context="Retrieved study notes", response_language="en-GB")
    payload = ResponseComposer._user_prompt(request)
    focus, _ = json.JSONDecoder().raw_decode(payload.split("CURRENT_CONVERSATION_FOCUS:", 1)[1])
    assert focus["message"] == request.user_message
    assert "Confirmed degree" in payload and "Retrieved study notes" in payload


@pytest.mark.parametrize("message,expected,excluded", [
    ("What am I studying?", "Arquitetura Paisagista", "violoncelo"),
    ("O que estudo?", "Arquitetura Paisagista", "voleibol"),
    ("What instrument do I play?", "violoncelo", "Arquitetura Paisagista"),
    ("Que instrumento toco?", "violoncelo", "voleibol"),
    ("When do I train?", "voleibol", "Arquitetura Paisagista"),
    ("Quando treino?", "voleibol", "violoncelo"),
])
def test_only_profile_facts_relevant_to_the_question_reach_the_composer(monkeypatch, message, expected, excluded):
    from pathlib import Path
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setenv("ECHO_CORE_PROFILE_PATH", str(Path(__file__).parent / "fixtures" / "core_profile.md"))
    calls = []
    llm = SimpleNamespace(chat=lambda message, **kwargs: calls.append(kwargs) or "Understood.")
    ResponseComposer(llm).compose(ComposerRequest(intent="conversation", user_message=message, response_language="en-GB"))
    assert expected in calls[0]["system_prompt"] and excluded not in calls[0]["system_prompt"]


def test_generic_training_report_does_not_select_the_profile_sport(monkeypatch):
    from pathlib import Path
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setenv("ECHO_CORE_PROFILE_PATH", str(Path(__file__).parent / "fixtures" / "core_profile.md"))
    calls = []
    llm = SimpleNamespace(chat=lambda message, **kwargs: calls.append(kwargs) or "Understood.")
    ResponseComposer(llm).compose(ComposerRequest(intent="conversation", user_message="Voltei do treino.", response_language="en-GB"))
    assert "voleibol" not in calls[0]["system_prompt"]


def test_selected_curiosity_can_retrieve_its_matching_core_profile_fact(monkeypatch):
    from pathlib import Path
    from assistant.response_composer import ComposerRequest, ResponseComposer
    monkeypatch.setenv("ECHO_CORE_PROFILE_PATH", str(Path(__file__).parent / "fixtures" / "core_profile.md"))
    calls = []
    instruction = 'CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:{"source":"PERSONAL_MODEL","topic":"playing cello","gap":"appeal"}'
    llm = SimpleNamespace(chat=lambda message, **kwargs: calls.append(kwargs) or "Understood.")
    ResponseComposer(llm).compose(ComposerRequest(intent="conversation", user_message="Quero conversar.",
        question_discipline_instruction=instruction, response_language="en-GB"))
    assert "violoncelo" in calls[0]["system_prompt"]
    assert "voleibol" not in calls[0]["system_prompt"]


def test_profile_selection_supports_custom_subjects_and_never_rewrites_the_private_file(tmp_path, monkeypatch):
    from assistant.core_profile import about_alexandre_section
    path = tmp_path / "core_profile.md"
    original = "# Notes\n\n- Nome: Example.\n- Projeto Boreal: preparar uma exposicao.\n  A abertura esta por decidir.\n- Hobby: ceramica.\n"
    path.write_text(original, encoding="utf-8")
    monkeypatch.setenv("ECHO_CORE_PROFILE_PATH", str(path))
    focus = {"message": "Quero conversar.", "selected_topic": "Boreal"}
    section = about_alexandre_section("en-GB", focus=focus)
    assert "Nome: Example." in section and "Projeto Boreal" in section
    assert "A abertura esta por decidir." in section and "ceramica" not in section
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("intent", ["document_rewrite", "PROJECT_MEMORY_RECALL"])
def test_conversation_focus_does_not_change_task_or_recall_payloads(intent):
    from assistant.response_composer import ComposerRequest, ResponseComposer
    request = ComposerRequest(intent=intent, user_message="Resume o projeto.", context="Actual retrieved evidence")
    payload = ResponseComposer._user_prompt(request)
    assert "Actual retrieved evidence" in payload and "CURRENT_CONVERSATION_FOCUS:" not in payload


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


@pytest.mark.parametrize("message", [
    "Ja nao falava contigo ha algum tempo.",
    "Sim, tenho estado ocupado com trabalhos da faculdade, com o trabalho da minha empresa e alguns projetos pessoais.",
    "Tenho estado ocupado com trabalhos da faculdade.",
    "Yes, I've been busy with university work and personal projects.",
])
def test_real_session_personal_sharing_reaches_curiosity_payload(tmp_path, message):
    engine, local = build(tmp_path)
    engine.respond(message)
    assert len(local.calls) == 1
    system = local.calls[0]["messages"][0]["content"]
    assert "CONTEXTUAL_CURIOSITY" in system
    assert grounded_guidance(message, [], None, None)[1] == ["CURRENT_USER_MESSAGE"]


def test_personal_workload_share_does_not_redirect_to_a_saved_tool_fact():
    def unexpected_search(*args, **kwargs):
        pytest.fail("The current personal topic must not become a memory lookup about Codex")
    model = SimpleNamespace(search_personal_model=unexpected_search)
    guidance, sources = grounded_guidance("Sim, tenho estado ocupado com trabalhos da faculdade.", [], None, model)
    assert sources == ["CURRENT_USER_MESSAGE"]
    assert "same topic" in guidance


@pytest.mark.parametrize("message", [
    "Sim, tenho uma pergunta: podes abrir o email?",
    "Sim, tenho estado ocupado, mas nao quero falar disso.",
    "Ja nao falava contigo. Ajuda-me a escrever um mail.",
    "Tenho de abrir o ficheiro.",
])
def test_natural_personal_share_does_not_authorize_interview_over_commands_or_refusals(message):
    from assistant.conversation_guidance import _personal_share
    assert not _personal_share(message)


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


@pytest.mark.parametrize("reopen,fact,decline", [
    ("Agora podemos falar de pintura. O que gostavas de saber?", "gosto de pintar aguarelas porque me acalma", "Nao me apetece falar de pintura hoje."),
    ("Now we can talk about painting. What would you like to know?", "I enjoy painting because it helps me relax", "I don't want to talk about painting today."),
])
def test_reopened_topic_selects_an_unknown_gap_not_an_unrelated_interest(reopen, fact, decline):
    model = SimpleNamespace(search_personal_model=lambda *a, **k: [preference("gosto de cozinhar"), preference(fact)])
    instruction, sources = grounded_guidance(reopen, [{"role": "user", "content": decline}], None, model)
    goal = goal_from(instruction)
    assert goal["gap"] == "origin"
    assert "cozinhar" not in goal["topic"]
    assert sources == ["PERSONAL_MODEL"]


def test_reopened_topic_does_not_override_question_pause_or_retrieve_unknown_topic():
    model = SimpleNamespace(search_personal_model=lambda *a, **k: [preference()])
    message = "Agora podemos falar de pintura. O que gostavas de saber?"
    assert grounded_guidance(message, [], None, model, questions_paused=True) == ("", [])
    instruction, sources = grounded_guidance("Agora podemos falar de fotografia.", [], None, model)
    assert "QUESTION_GOAL:" not in instruction and sources == []


@pytest.mark.parametrize("suffix", [
    '(Foi escolhido "pintar aguarelas" como assunto; o aspeto desconhecido e "appeal")',
    '(Selected topic: painting; selected gap: appeal)',
])
def test_selected_goal_metadata_is_not_visible(suffix):
    import json
    from assistant.conversation_guidance import guard_selected_question
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + json.dumps(
        dict(source="PERSONAL_MODEL", source_id="1", topic="painting", gap="appeal"))
    question = "What draws you to painting?"
    assert guard_selected_question(question + "\n\n" + suffix, instruction, "en-GB") == question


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


@pytest.mark.parametrize("language,message,raw", [
    ("pt-PT", "Por agora nao quero perguntas. So me apetece estar um pouco a conversa.",
     "Que bom ter um momento para conversa. Estas a passar bem hoje, tu?"),
    ("en-GB", "I don't want any more questions for now. Let's just chat.",
     "Of course. How was your day?"),
])
def test_explicit_no_questions_is_enforced_in_engine(tmp_path, language, message, raw):
    engine, local = build(tmp_path, language)
    local.replies = [raw]
    result = engine.respond(message)
    assert "?" not in result
    assert len(local.calls) == 1
    assert "OPTIONAL_QUESTIONS_PAUSED:" in local.calls[-1]["messages"][0]["content"]


@pytest.mark.parametrize("language,pause,followup", [
    ("pt-PT", "Nao quero mais perguntas por agora.", "Voltei do treino."),
    ("en-GB", "No more questions for now.", "I got back from training."),
])
def test_question_pause_outlasts_recent_context_and_generic_invitation(tmp_path, language, pause, followup):
    engine, local = build(tmp_path, language)
    engine.respond(pause)
    local.calls.clear()
    for _ in range(5):
        engine.memory.append_pair("Certo.", "Understood.")
    local.replies = ["How was training?", "What draws you to painting?"]
    assert "?" not in engine.respond(followup)
    assert "?" not in engine.respond("Quero conversar um pouco.")
    assert all("OPTIONAL_QUESTIONS_PAUSED:" in c["messages"][0]["content"] for c in local.calls)


@pytest.mark.parametrize("pause,reopen", [
    ("Nao quero perguntas.", "Agora podes voltar a fazer perguntas."),
    ("Sem perguntas por agora.", "Ja podes perguntar."),
    ("I don't want questions for now.", "You can ask me questions again."),
    ("Please don't ask me questions.", "Ask me a question."),
])
def test_pause_ends_only_on_explicit_user_reopening(tmp_path, pause, reopen):
    engine, _ = build(tmp_path)
    engine.respond(pause)
    engine.memory.append_pair("Quero conversar um pouco.", "Of course.")
    assert "OPTIONAL_QUESTIONS_PAUSED:" in engine._presence_question_discipline_instruction("Quero conversar.", "GENERAL_CONVERSATION")
    engine.respond(reopen)
    instruction = engine._presence_question_discipline_instruction("Quero conversar.", "GENERAL_CONVERSATION")
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in instruction
    assert "CONTEXTUAL_CURIOSITY:" in instruction


@pytest.mark.parametrize("message", [
    'Explica a frase "Nao quero perguntas".',
    "A Ana disse que nao quer perguntas.",
    "I don't want questions about painting.",
    "Nao quero perguntas sobre pintura.",
    "I don't know the answer to that question.",
])
def test_non_global_or_quoted_refusal_does_not_pause_all_questions(tmp_path, message):
    engine, _ = build(tmp_path)
    engine.respond(message)
    assert engine._work_session.optional_questions_paused is False
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in engine._presence_question_discipline_instruction("just chat", "GENERAL_CONVERSATION")


def test_assistant_cannot_reopen_questions_for_user(tmp_path):
    engine, _ = build(tmp_path)
    engine.respond("No more questions for now.")
    engine.memory.append_pair("Certo.", "You can ask me questions again.")
    engine.respond("Ainda nao podes fazer perguntas.")
    assert "OPTIONAL_QUESTIONS_PAUSED:" in engine._presence_question_discipline_instruction("just chat", "GENERAL_CONVERSATION")


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_paused_questions_do_not_change_required_email_workflow(tmp_path, language):
    engine, local = build(tmp_path, language)
    engine.respond("Por agora nao quero perguntas.")
    local.calls.clear()
    reply = engine.respond("vamos escrever um mail")
    assert "?" in reply and engine._active_task_context is not None
    assert local.calls == []
    engine.respond("e para o Joao")
    assert engine.get_last_turn_telemetry()["selected_path"] == "TASK_CONTINUATION"
    assert local.calls == []


def test_question_pause_does_not_block_task_clarification_in_composer():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    history = [{"role": "user", "content": "No more questions for now."}]
    question = "When is the exam?"
    composer = ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: question))
    assert composer.compose(ComposerRequest(intent="clarifying_question", user_message="Help me plan my study.",
        history=history, response_language="en-GB")) == question
    assert composer.compose(ComposerRequest(intent="conversation", user_message="Help me prepare for an exam.",
        history=history, response_language="en-GB")) == question


def test_social_checkin_does_not_override_question_pause(tmp_path):
    engine, local = build(tmp_path)
    engine.respond("No more questions for now.")
    local.calls.clear()
    reply = engine.respond("How are you?")
    assert "?" not in reply and local.calls == []


def test_clear_conversation_removes_question_pause(tmp_path):
    engine, _ = build(tmp_path)
    engine.respond("No more questions for now.")
    engine.clear_conversation()
    instruction = engine._presence_question_discipline_instruction("just chat", "GENERAL_CONVERSATION")
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in instruction
    assert "CONTEXTUAL_CURIOSITY:" in instruction


def test_paused_question_guard_preserves_good_acknowledgement():
    from assistant.response_composer import ComposerRequest, ResponseComposer
    reply = "A quiet moment sounds good."
    composer = ResponseComposer(SimpleNamespace(chat=lambda *a, **kw: reply))
    assert composer.compose(ComposerRequest(intent="conversation", user_message="Let's just chat.",
        history=[{"role": "user", "content": "No more questions for now."}], response_language="en-GB")) == reply


@pytest.mark.parametrize("language,raw,expected", [
    ("pt-PT", "Entendo. Queres falar do teu dia?", "Entendo."),
    ("en-GB", "I'll just listen then. What's been the highlight of your week?", "I'll just listen then."),
    ("en-GB", "Of course. Your coach is John. What else?", "Of course."),
])
def test_question_pause_keeps_only_safe_acknowledgement_prefix(language, raw, expected):
    from assistant.conversation_guidance import guard_declined_curiosity
    assert guard_declined_curiosity(raw, "No more questions for now.", [], "", language,
                                    questions_paused=True) == expected


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_repeated_pause_fallback_does_not_loop_the_same_sentence(language):
    from assistant.conversation_guidance import guard_declined_curiosity
    history = []
    for _ in range(5):
        reply = guard_declined_curiosity("What else?", "Quero conversar.", history, "", language,
                                         questions_paused=True)
        assert "?" not in reply
        assert not history or reply != history[-1]["content"]
        history.append({"role": "assistant", "content": reply})


@pytest.mark.parametrize("raw", ["Podes sugerir uma peca relaxante.", "Tell me about your hobbies.", "Could you suggest a piece of music."])
def test_question_pause_covers_indirect_requests_without_question_mark(raw):
    from assistant.conversation_guidance import guard_declined_curiosity
    result = guard_declined_curiosity(raw, "No more questions for now.", [], "", "en-GB", questions_paused=True)
    assert result != raw and "?" not in result


@pytest.mark.parametrize("language,pause,checkin", [
    ("pt-PT", "Por agora nao quero perguntas.", "Como estas?"),
    ("en-GB", "No more questions for now.", "How are you?"),
])
def test_session_question_pause_survives_history_eviction(tmp_path, language, pause, checkin):
    from assistant.personal_model import PersonalModel
    engine, local = build(tmp_path, language)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    engine.respond(pause)
    for _ in range(12):
        engine.respond("Que dia e hoje?")
    assert all(pause not in item["content"] for item in engine.memory.load())
    assert len(engine.memory.load()) == 20
    assert "?" not in engine.respond(checkin)
    local.replies = ["How was your day?"]
    assert "?" not in engine.respond("Quero conversar um pouco.")
    assert engine._work_session.optional_questions_paused is True
    assert "OPTIONAL_QUESTIONS_PAUSED:" in local.calls[-1]["messages"][0]["content"]
    assert engine.personal_model.list_entries() == []


@pytest.mark.parametrize("language,pause,reopen", [
    ("pt-PT", "Nao quero perguntas.", "Ja podes perguntar."),
    ("en-GB", "No more questions for now.", "You can ask me questions again."),
])
def test_session_question_pause_can_resume_after_directive_was_evicted(tmp_path, language, pause, reopen):
    engine, local = build(tmp_path, language)
    engine.respond(pause)
    for _ in range(12):
        engine.respond("Que dia e hoje?")
    assert engine._work_session.optional_questions_paused is True
    engine.respond(reopen)
    assert engine._work_session.optional_questions_paused is False
    reply = "Como te correu o dia?" if language == "pt-PT" else "How was your day?"
    local.replies = [reply]
    assert engine.respond("Quero conversar um pouco.") == reply
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in local.calls[-1]["messages"][0]["content"]


@pytest.mark.parametrize("reset", ["clear", "topic"])
def test_session_question_pause_resets_at_conversation_boundary(tmp_path, reset):
    engine, _ = build(tmp_path)
    engine.respond("No more questions for now.")
    assert engine._work_session.optional_questions_paused is True
    if reset == "clear":
        engine.clear_conversation()
    else:
        engine.respond("vamos mudar de tema")
    assert engine._work_session.optional_questions_paused is False
    instruction = engine._presence_question_discipline_instruction("just chat", "GENERAL_CONVERSATION")
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in instruction
    assert "CONTEXTUAL_CURIOSITY:" in instruction


def test_session_question_pause_resets_on_inactivity(tmp_path, monkeypatch):
    engine, _ = build(tmp_path)
    engine.respond("No more questions for now.")
    assert engine._work_session.optional_questions_paused is True
    monkeypatch.setattr(engine, "_remember_session_summary", lambda summary: None)
    engine.session_manager = SimpleNamespace(end_if_inactive=lambda *a: object(), start_session=lambda: None,
        record_message_pair=lambda *a: None, record_tool_used=lambda *a: None)
    engine.respond("Que dia e hoje?")
    assert engine.get_last_turn_telemetry()["selected_path"] == "SYSTEM_DATETIME"
    assert engine._work_session.optional_questions_paused is False


def test_new_engine_does_not_restore_session_pause_from_saved_history(tmp_path):
    from assistant.personal_model import PersonalModel
    first, _ = build(tmp_path / "first")
    first.personal_model = PersonalModel(tmp_path / "personal")
    first.response_composer.personal_model = first.personal_model
    first.respond("lembra-te que gosto de pintar aguarelas")
    first.respond("No more questions for now.")
    second, local = build(tmp_path / "second")
    second.memory = first.memory
    second.personal_model = first.personal_model
    second.response_composer.personal_model = first.personal_model
    assert "?" in second.respond("How are you?")
    local.replies = ["What draws you to painting?"]
    second.respond("Quero conversar um pouco.")
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in local.calls[-1]["messages"][0]["content"]
    assert "QUESTION_GOAL:" in local.calls[-1]["messages"][0]["content"]
    assert second._work_session.optional_questions_paused is False


def test_session_question_pause_is_updated_before_local_route(tmp_path):
    engine, local = build(tmp_path)
    engine.respond("No more questions for now. modo foco")
    assert engine.presence.state.value == "FOCUS_MODE"
    assert engine._work_session.optional_questions_paused is True
    assert local.calls == []


def test_required_email_questions_do_not_clear_session_pause(tmp_path):
    engine, local = build(tmp_path)
    engine.respond("No more questions for now.")
    calls_before = len(local.calls)
    assert "?" in engine.respond("vamos escrever um mail")
    assert "?" in engine.respond("e para o Joao")
    assert engine._work_session.optional_questions_paused is True
    assert len(local.calls) == calls_before


def test_composer_uses_authoritative_session_pause_instead_of_old_history(tmp_path):
    from assistant.response_composer import ComposerRequest
    engine, local = build(tmp_path)
    engine.respond("No more questions for now.")
    engine.respond("You can ask me questions again.")
    reply = "What draws you to painting?"
    local.replies = [reply]
    request = ComposerRequest(intent="conversation", user_message="Quero conversar um pouco.", response_language="en-GB",
        history=[{"role": "user", "content": "No more questions for now."}])
    assert engine.response_composer.compose(request) == reply
    assert "OPTIONAL_QUESTIONS_PAUSED:" not in local.calls[-1]["messages"][0]["content"]


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_real_pause_without_me_is_recorded_before_the_response(tmp_path, language):
    engine, local = build(tmp_path, language)
    local.replies = ["Percebo. Queres continuar a falar de pintura?" if language == "pt-PT" else
                     "I'll keep the conversation straightforward. Would you like to continue discussing your artwork?"]
    reply = engine.respond("Por agora, n\u00e3o fa\u00e7as mais perguntas.")
    assert engine._work_session.optional_questions_paused is True
    assert "?" not in reply


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("source", ["RESPONSE_COMPOSER", "COMPOSER_REGENERATED", "AGENT_DIRECT", "SOCIAL_FAST_PATH"])
def test_finalization_enforces_pause_after_any_conversational_generation(tmp_path, language, source):
    engine, local = build(tmp_path, language)
    engine.respond("No more questions for now.")
    calls = len(local.calls)
    message = "Voltei." if language == "pt-PT" else "I'm back."
    raw = "Percebo. Como correu o teu dia?" if language == "pt-PT" else "Understood. How was your day?"
    engine._begin_turn_trace(message)
    reply = engine._complete_turn(message, raw, source, selected_path="GENERAL_CONVERSATION")
    assert "?" not in reply and reply != raw
    assert engine._work_session.optional_questions_paused is True
    assert len(local.calls) == calls
    assert "?" not in engine.memory.load_current_conversation()[-1]["content"]


@pytest.mark.parametrize("language,raw,expected", [
    ("pt-PT", "A recurs\u00e3o resolve um problema atrav\u00e9s de casos mais pequenos. Queres um exemplo?",
     "A recurs\u00e3o resolve um problema atrav\u00e9s de casos mais pequenos."),
    ("en-GB", "Recursion solves a problem through smaller cases. Would you like an example?",
     "Recursion solves a problem through smaller cases."),
])
def test_pause_preserves_requested_explanation_in_finalization(tmp_path, language, raw, expected):
    engine, _ = build(tmp_path, language)
    engine._work_session.optional_questions_paused = True
    message = "Explica recursao."
    engine._begin_turn_trace(message)
    assert engine._complete_turn(message, raw, "RESPONSE_COMPOSER",
        selected_path="GENERAL_KNOWLEDGE_QUERY") == expected


@pytest.mark.parametrize("message,raw", [
    ("Quote that question.", 'The question was "How did you start?".'),
    ("Show the code example.", 'Use `ready ? yes : no`.'),
    ("Write one question for Joana.", "What time suits you?"),
    ("Write questions for Joana.", "What time suits you?"),
])
def test_pause_does_not_censor_requested_or_quoted_content(tmp_path, message, raw):
    engine, _ = build(tmp_path)
    engine._work_session.optional_questions_paused = True
    engine._begin_turn_trace(message)
    assert engine._complete_turn(message, raw, "RESPONSE_COMPOSER",
        selected_path="GENERAL_CONVERSATION") == raw
    assert engine._work_session.optional_questions_paused is True


def test_request_for_a_reply_without_questions_does_not_authorize_questions(tmp_path):
    engine, _ = build(tmp_path)
    engine._work_session.optional_questions_paused = True
    message = "Write a short reply, without questions."
    engine._begin_turn_trace(message)
    assert engine._complete_turn(message, "Understood. How was your day?", "RESPONSE_COMPOSER",
        selected_path="GENERAL_CONVERSATION") == "Understood."


def test_pause_stage_itself_preserves_multiple_requested_questions(tmp_path):
    from assistant.conversation_guidance import enforce_optional_question_pause
    engine, _ = build(tmp_path)
    engine._work_session.optional_questions_paused = True
    text = "What time suits you? Which day works best?"
    assert enforce_optional_question_pause(engine, "Write two questions for Joana.", text,
        "GENERAL_CONVERSATION", "RESPONSE_COMPOSER") == text


@pytest.mark.parametrize("protected", ["technical", "tool_confirmation"])
def test_final_pause_preserves_permission_and_technical_prompts(tmp_path, protected):
    engine, _ = build(tmp_path)
    engine._work_session.optional_questions_paused = True
    engine._begin_turn_trace("Abre o ficheiro.")
    question = "Shall I open the file?"
    assert engine._complete_turn("Abre o ficheiro.", question, "RESPONSE_COMPOSER",
        selected_path="GENERAL_CONVERSATION", **{protected: True}) == question


@pytest.mark.parametrize("language,question", [("pt-PT", "Quando e o exame?"), ("en-GB", "When is the exam?")])
def test_final_pause_preserves_canonical_task_clarification(tmp_path, language, question):
    engine, _ = build(tmp_path, language)
    engine._work_session.optional_questions_paused = True
    engine._begin_turn_trace("Ajuda-me a estudar para o exame.")
    assert engine._complete_turn("Ajuda-me a estudar para o exame.", question, "RESPONSE_COMPOSER",
        selected_path="CLARIFYING_QUESTION") == question


def test_final_pause_covers_conversational_refinement(tmp_path):
    engine, _ = build(tmp_path)
    engine._work_session.optional_questions_paused = True
    engine._begin_turn_trace("I'm back.")
    assert engine._complete_turn("I'm back.", "Understood. What would you like to discuss?", "RESPONSE_COMPOSER",
        selected_path="CONVERSATIONAL_REFINEMENT") == "Understood."


@pytest.mark.parametrize("language,raw", [
    ("pt-PT", "Percebo. Conta-me como correu o teu dia."),
    ("en-GB", "Understood. Tell me how your day went."),
])
def test_final_pause_covers_indirect_optional_questions(tmp_path, language, raw):
    engine, _ = build(tmp_path, language)
    engine._work_session.optional_questions_paused = True
    engine._begin_turn_trace("Voltei.")
    reply = engine._complete_turn("Voltei.", raw, "COMPOSER_REGENERATED",
        selected_path="GENERAL_CONVERSATION")
    assert reply == ("Percebo." if language == "pt-PT" else "Understood.")


@pytest.mark.parametrize("language,resume,raw", [
    ("pt-PT", "Ja podes voltar a fazer perguntas.", "Como te correu o dia?"),
    ("en-GB", "You can ask me questions again.", "How was your day?"),
])
def test_explicit_resume_restores_questions_after_final_pause_guard(tmp_path, language, resume, raw):
    engine, local = build(tmp_path, language)
    engine.respond("No more questions for now.")
    local.replies = [raw]
    engine.respond(resume)
    assert engine._work_session.optional_questions_paused is False
    engine._begin_turn_trace("Voltei.")
    assert engine._complete_turn("Voltei.", raw, "COMPOSER_REGENERATED",
        selected_path="GENERAL_CONVERSATION") == raw


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_real_pause_keeps_indispensable_email_questions_and_no_memory_write(tmp_path, language):
    from assistant.personal_model import PersonalModel
    engine, local = build(tmp_path, language)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    entries = engine.personal_model.list_entries(include_deleted=True)
    engine.respond("Por agora, nao facas mais perguntas.")
    calls = len(local.calls)
    assert "?" in engine.respond("vamos escrever um mail")
    artifact_id = engine._active_task_context.active_artifact_id
    assert "?" in engine.respond("e para o Joao")
    assert engine._active_task_context.active_artifact_id == artifact_id
    assert engine._work_session.optional_questions_paused is True
    assert len(local.calls) == calls
    assert engine.personal_model.list_entries(include_deleted=True) == entries
