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
    assert result == ("Percebo." if language == "pt-PT" else "I see.")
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
