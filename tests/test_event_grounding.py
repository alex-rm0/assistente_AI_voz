from types import SimpleNamespace

import pytest

from assistant.response_composer import ComposerRequest, ResponseComposer


def compose(message, reply, *, history=(), language="en-GB", intent="conversation", discipline="", facts=None, context=""):
    calls = []

    def chat(message, **kwargs):
        calls.append((message, kwargs))
        return reply

    request = ComposerRequest(intent=intent, user_message=message, history=list(history),
                              response_language=language, context=context,
                              facts=["Alexandre plays volleyball and works from home."] if facts is None else facts,
                              question_discipline_instruction=discipline)
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(request)
    assert len(calls) == 1
    return result, calls[0]


@pytest.mark.parametrize("language,reply,expected", [
    ("pt-PT", "Tranquilo \u00e9 bom. Continuas a trabalhar no projeto de arquitetura?", "Tranquilo \u00e9 bom."),
    ("en-GB", "A quiet day is welcome. Are you still working on the architecture project?", "A quiet day is welcome."),
    ("pt-PT", "Como vai o teu projeto Atlas?", "Percebo."),
    ("en-GB", "How is your Atlas project coming along?", "I see."),
    ("pt-PT", "Avan\u00e7aste no projeto Pauta?", "Percebo."),
    ("en-GB", "How is project Atlas going?", "I see."),
])
def test_project_questions_cannot_invent_a_project_from_studies(language, reply, expected):
    assert compose("Foi um dia tranquilo.", reply, language=language,
                   facts=["Estudo arquitetura paisagista."])[0] == expected


@pytest.mark.parametrize("reply", [
    "Tens algum projeto em curso?", "Are you working on any projects?",
    "Do you have an architecture project?", "Est\u00e1s a trabalhar num projeto de arquitetura?",
    "Gostavas de come\u00e7ar um projeto de arquitetura?", "Would you like to start a project?",
    "O que gostas mais no teu curso de arquitetura?",
])
def test_open_project_questions_and_confirmed_studies_are_not_blocked(reply):
    assert compose("Quero conversar.", reply, facts=["Estudo arquitetura."])[0] == reply


@pytest.mark.parametrize("source", ["message", "history", "facts", "context"])
@pytest.mark.parametrize("fact", [
    "O meu projeto Atlas \u00e9 um portal de eventos.",
    "Estou a desenvolver o projeto Atlas, uma aplicacao de gestao de regatas.",
    "I am developing the Atlas project.",
])
@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "Como vai o projeto Atlas?"),
    ("en-GB", "How is your Atlas project coming along?"),
])
def test_project_question_can_use_explicit_project_evidence(source, fact, language, reply):
    kwargs = {"history": [{"role": "user", "content": fact}]} if source == "history" else {}
    if source in {"facts", "context"}:
        kwargs[source] = [fact] if source == "facts" else fact
    assert compose(fact if source == "message" else "Quero conversar.", reply,
                   language=language, **kwargs)[0] == reply


@pytest.mark.parametrize("evidence", [
    "Estudo arquitetura.", "Tenho o projeto Pauta.", "Como vai o projeto Atlas?",
    "N\u00e3o tenho nenhum projeto Atlas.", "Talvez comece o projeto Atlas.",
    'Li o exemplo "Tenho o projeto Atlas".', "O Jo\u00e3o tem o projeto Atlas.",
    "I have no project Atlas.", "N\u00e3o \u00e9 o meu projeto Atlas.",
    "My Atlas project doesn't exist.",
])
def test_unrelated_uncertain_quoted_or_third_party_projects_are_not_proof(evidence):
    assert compose("Quero conversar.", "How is your Atlas project going?",
                   history=[{"role": "user", "content": evidence}])[0] == "I see."


def test_assistant_cannot_launder_an_invented_project_into_evidence():
    assert compose("Quero conversar.", "Como vai o teu projeto Atlas?", language="pt-PT",
                   history=[{"role": "assistant", "content": "Tens o projeto Atlas."}])[0] == "Percebo."


def test_project_evidence_does_not_establish_another_named_project():
    assert compose("Quero conversar.", "How is your Atlas project going?",
                   facts=["My Pauta project is an events portal."])[0] == "I see."


@pytest.mark.parametrize("fact", ["My Atlas project is not finished.", "O meu projeto Atlas ainda n\u00e3o acabou."])
def test_negative_progress_does_not_deny_project_existence(fact):
    reply = "How is your Atlas project going?"
    assert compose("Quero conversar.", reply, facts=[fact])[0] == reply


def test_supported_project_question_keeps_original_paragraphs():
    reply = "That sounds good.\n\nHow is your Atlas project going?"
    assert compose("Quero conversar.", reply, facts=["My Atlas project is an events portal."])[0] == reply


def test_document_rewrite_is_not_filtered_as_personal_project_curiosity():
    reply = "How is your Atlas project going?"
    assert compose("Reescreve esta pergunta.", reply, intent="document_rewrite")[0] == reply


@pytest.mark.parametrize("topic,source,expected", [
    ("projeto Atlas", "PERSONAL_MODEL", "Como vai o projeto Atlas?"),
    ("estou a desenvolver o projeto Atlas, uma aplicacao de gestao de regatas", "PERSONAL_MODEL", "Como vai o projeto Atlas?"),
    ("projeto Pauta", "PERSONAL_MODEL", "Percebo."),
    ("projeto Atlas", "LLM", "Percebo."),
])
def test_project_guard_honours_only_the_confirmed_selected_topic(topic, source, expected):
    import json
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + json.dumps(
        dict(source=source, source_id="1", topic=topic, gap="perspective"))
    assert compose("Quero conversar.", "Como vai o projeto Atlas?", language="pt-PT",
                   discipline=instruction)[0] == expected


def test_project_guard_uses_explicit_profile_project_not_only_retrieved_facts(monkeypatch):
    from assistant.core_profile import CoreProfile
    profile = CoreProfile("O meu projeto Atlas \u00e9 um portal de eventos.")
    monkeypatch.setattr("assistant.core_profile.load_core_profile", lambda: profile)
    monkeypatch.setattr("assistant.response_composer.load_core_profile", lambda: profile)
    reply = "How is your Atlas project going?"
    assert compose("Quero conversar.", reply)[0] == reply


@pytest.mark.parametrize("reply", [
    "O que te motiva no desenvolvimento do projeto Atlas?",
    "What's your current view on the potential impact of the Atlas project on the community?",
    "What's the current state of your vision for the Atlas project?",
    "Como v\u00eas o futuro do projeto Atlas?",
    "How do you see the management of regattas evolving with the Atlas project?",
])
def test_live_confirmed_atlas_questions_are_not_removed(reply):
    import json
    fact = "estou a desenvolver o projeto Atlas, uma aplicacao de gestao de regatas"
    instruction = "CONTEXTUAL_CURIOSITY:\nQUESTION_GOAL:" + json.dumps(
        dict(source="PERSONAL_MODEL", source_id="1", topic=fact, gap="perspective"))
    assert compose("Quero conversar um pouco.", reply, discipline=instruction)[0] == reply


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
    assert result == ("Glad it went well." if reply.startswith("Glad it went well.") else "I see.")


def test_grounded_event_acknowledgement_is_not_lost_with_a_later_invention():
    assert compose("Voltei do treino.", "Welcome back. How was your volleyball training?")[0] == "Welcome back."
    assert compose("Voltei do treino.", "Your volleyball training was intense. You deserve a rest.")[0] == "I see."


@pytest.mark.parametrize("reply", [
    "Queres que te explique como funciona a arquitetura em um projeto de software?",
    "Como se organiza um projeto de software?",
    "Would you like an explanation of software architecture in a project?",
])
def test_generic_projects_do_not_need_a_personal_project_record(reply):
    assert compose("Ainda so desenhei a arquitetura do Atlas.", reply)[0] == reply


def test_english_project_predicate_is_not_part_of_its_name():
    reply = "Could the Atlas project also manage waterways?"
    assert compose("Quero conversar.", reply, facts=["My Atlas project manages regattas."])[0] == reply


def test_indefinite_word_does_not_excuse_a_personal_project_presupposition():
    reply = "Continuas a trabalhar num projeto de arquitetura?"
    assert compose("Foi um dia tranquilo.", reply)[0] == "I see."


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
    ("Hoje toquei violoncelo.", "Your cello practice session was today."),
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


@pytest.mark.parametrize("message,reply", [
    ("Foi um dia tranquilo.", "Boa escolha de dia para um voleibol tranquilo, ent\u00e3o?"),
    ("Foi um dia tranquilo.", "Jogaste voleibol hoje."),
    ("It was a quiet day.", "You played volleyball today."),
    ("My day was quiet.", "How was your volleyball training today?"),
    ("O meu dia foi calmo.", "Como correu o teu treino de voleibol?"),
    ("It was a quiet day.", "Working from home made today peaceful."),
    ("Foi um dia tranquilo.", "Trabalhaste em casa hoje."),
    ("Foi um dia tranquilo.", "Que bom. A tua sess\u00e3o de pr\u00e1tica de violoncelo foi tranquila tamb\u00e9m?"),
    ("It was a quiet day.", "How was your cello practice session?"),
])
@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_daily_report_does_not_turn_profile_habits_into_events(message, reply, language):
    result, (_, kwargs) = compose(message, reply, language=language)
    expected = "Que bom." if reply.startswith("Que bom.") and language == "pt-PT" else ("Percebo." if language == "pt-PT" else "I see.")
    assert result == expected
    assert "CURRENT_EVENT" in kwargs["system_prompt"]


@pytest.mark.parametrize("reply", [
    "Did you play volleyball today?", "Jogaste voleibol hoje?",
    "You play volleyball regularly.", "Costumas jogar voleibol.",
    "What do you enjoy about volleyball?", "O que gostas no voleibol?",
    "Would you like to play volleyball tomorrow?",
    "Did your volleyball training happen today?",
    "Did you have a cello practice session today?",
    "Tiveste uma sess\u00e3o de violoncelo hoje?",
    "What do you enjoy about cello practice?",
    "Maybe you played volleyball today.",
    "If you played volleyball today, a rest might help.",
    "You didn't play volleyball today.",
])
def test_daily_grounding_preserves_habits_neutral_questions_and_conditionals(reply):
    assert compose("Foi um dia tranquilo.", reply)[0] == reply


@pytest.mark.parametrize("previous", [
    "Jogo voleibol todas as semanas.", "I play volleyball every Tuesday.",
    "Ontem joguei voleibol.", "I played volleyball yesterday.",
    "Hoje joguei voleibol?", "Hoje n\u00e3o joguei voleibol.",
    "O Jo\u00e3o jogou voleibol hoje.",
    "Today I was thinking about volleyball.",
    "Hoje estive a pensar em jogar voleibol.",
])
def test_daily_report_needs_own_actual_event_not_habit_or_another_day(previous):
    history = [{"role": "user", "content": previous}]
    assert compose("Foi um dia tranquilo.", "You played volleyball today.", history=history)[0] == "I see."


@pytest.mark.parametrize("previous", [
    'I read this example: "I played volleyball today."',
    'Hoje disse "hoje joguei voleibol" como exemplo.',
    "If I had time, I played volleyball today.",
])
def test_daily_grounding_does_not_treat_quotes_or_conditions_as_reports(previous):
    assert compose("Foi um dia tranquilo.", "You played volleyball today.",
                   history=[{"role": "user", "content": previous}])[0] == "I see."


def test_daily_grounding_accepts_explicit_event_in_current_message():
    reply = "You played volleyball today."
    assert compose("Foi um dia tranquilo, hoje joguei voleibol.", reply)[0] == reply


@pytest.mark.parametrize("previous,reply", [
    ("Hoje joguei voleibol.", "You played volleyball today."),
    ("I played volleyball today.", "Jogaste voleibol hoje."),
    ("Hoje trabalhei em casa.", "You worked from home today."),
    ("Hoje toquei violoncelo.", "Your cello practice session was today."),
])
def test_daily_report_retains_explicit_recent_same_day_events(previous, reply):
    assert compose("Foi um dia tranquilo.", reply,
                   history=[{"role": "user", "content": previous}])[0] == reply


def test_daily_report_does_not_accept_assistant_activity_as_evidence():
    assert compose("Foi um dia tranquilo.", "You played volleyball today.",
                   history=[{"role": "assistant", "content": "You played volleyball today."}])[0] == "I see."


@pytest.mark.parametrize("language,message,reply", [
    ("en-GB", "Comecei a pintar aguarelas em crianca, com a minha avo.",
     "That's lovely. You started painting watercolours as a child with your grandfather."),
    ("pt-PT", "Comecei a pintar com a minha av\u00f3.", "Pintavas com o teu av\u00f4."),
    ("en-GB", "Comecei a pintar com o meu av\u00f4.", "You started painting with your grandmother."),
    ("pt-PT", "I started painting with my grandmother.", "Come\u00e7aste a pintar com o teu av\u00f4."),
    ("pt-PT", "I started painting with my grandfather.", "Come\u00e7aste a pintar com a tua av\u00f3."),
    ("en-GB", "I learned to paint with my grandma.", "You learned to paint with your grandpa."),
    ("en-GB", "I learned to paint with my grandpa.", "You learned to paint with your grandma."),
    ("pt-PT", "Aprendi com o meu avo.", "Aprendeste com a tua avo."),
    ("en-GB", "I learned to paint with my grandmother.", "You learned with your grandfather, didn't you?"),
    ("pt-PT", "Aprendi com a minha av\u00f3.", "Aprendeste com o teu av\u00f4, n\u00e3o foi?"),
])
def test_explicit_current_grandparent_role_is_not_swapped(language, message, reply):
    result, _ = compose(message, reply, language=language)
    assert result == ("Percebo." if language == "pt-PT" else "I see.")


@pytest.mark.parametrize("message,reply", [
    ("Aprendi com a minha av\u00f3.", "You learned with your grandmother."),
    ("Aprendi com o meu av\u00f4.", "You learned with your grandfather."),
    ("I learned with my grandmother.", "Aprendeste com a tua av\u00f3."),
    ("I learned with my grandfather.", "Aprendeste com o teu av\u00f4."),
    ("Aprendi com a minha av\u00f3.", "That's lovely. Did your grandmother teach you?"),
    ("Aprendi com a minha av\u00f3.", "Did your grandfather teach you too?"),
    ("Aprendi com a minha av\u00f3.", "Foi o teu av\u00f4 que te ensinou tamb\u00e9m?"),
    ("Aprendi com a minha av\u00f3.", "What did your grandfather enjoy painting?"),
    ("Aprendi com a minha av\u00f3.", "O teu av\u00f4 tamb\u00e9m pintava?"),
    ("Aprendi com a minha av\u00f3.", "It wasn't your grandfather who taught you."),
    ("Aprendi com a minha av\u00f3.", "You haven't learned with your grandfather."),
    ("Aprendi com a minha av\u00f3.", "Your grandfather can't teach you to paint."),
    ("Aprendi com a minha av\u00f3.", "If your grandfather painted too, that might interest you."),
    ("Aprendi com a minha av\u00f3.", "Maybe your grandfather painted too."),
    ("Aprendi com a minha av\u00f3.", "You learned with your grandmother, not your grandfather."),
    ("Aprendi com a minha av\u00f3.", "Joao learned with his grandfather."),
    ("Aprendi com a minha av\u00f3.", "O Joao aprendeu com o avo dele."),
    ("Aprendi com a minha av\u00f3.", "A tua av\u00f3 pintava com o av\u00f4 do Joao."),
    ("Aprendi com a minha av\u00f3.", 'A traducao de "teu avo" e "your grandfather".'),
    ("Aprendi com a minha av\u00f3.", "Your grandfather's mother painted too."),
    ("Aprendi com a minha av\u00f3.", "A mae do teu avo tambem pintava."),
    ("Aprendi com a minha av\u00f3.", "Grandmothers and grandfathers can both enjoy painting."),
    ("Aprendi com a minha av\u00f3.", "You painted as a child."),
    ("O Joao aprendeu com a av\u00f3 dele.", "Joao learned with his grandfather."),
    ("Aprendi com a minha av\u00f3 e o meu av\u00f4.", "You learned with your grandfather."),
    ("Aprendi com a minha av\u00f3, e o Joao com o av\u00f4 dele.", "Joao learned with his grandfather."),
    ("Foi com a minha av\u00f3?", "You learned with your grandfather."),
    ("Talvez tenha sido com a minha av\u00f3.", "You learned with your grandfather."),
    ("Nao aprendi com a minha av\u00f3.", "You learned with your grandfather."),
    ('O Joao disse: "Aprendi com a minha avo".', "You learned with your grandfather."),
    ("Nao foi com o meu av\u00f4; foi com a minha av\u00f3.", "You learned with your grandmother."),
])
def test_relation_guard_preserves_supported_or_ambiguous_content(message, reply):
    # Ambiguous/out-of-scope cases are not certified as true; this guard must not guess.
    assert compose(message, reply)[0] == reply


def test_relation_guard_does_not_promote_history_to_current_evidence():
    reply = "You learned with your grandfather."
    history = [{"role": "user", "content": "Aprendi com a minha av\u00f3."}]
    assert compose("Quero conversar um pouco.", reply, history=history)[0] == reply


def test_relation_guard_does_not_modify_requested_document_content():
    reply = "You learned with your grandfather."
    assert compose("Aprendi com a minha av\u00f3.", reply, intent="document_rewrite")[0] == reply
