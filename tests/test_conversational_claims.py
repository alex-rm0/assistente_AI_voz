from types import SimpleNamespace

import pytest

from assistant.response_composer import ComposerRequest, ResponseComposer


def compose(message, reply, *, history=(), facts=(), language="en-GB"):
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return reply
    result = ResponseComposer(SimpleNamespace(chat=chat)).compose(ComposerRequest(
        intent="conversation", user_message=message, history=list(history), facts=list(facts), response_language=language))
    assert len(calls) == 1
    return result


@pytest.mark.parametrize("message,reply", [
    ("Quero so conversar.", "O tempo em Aveiro esta para um dia ensolarado."),
    ("Just chatting.", "The weather in Aveiro is sunny today."),
    ("Just chatting.", "It is raining today."),
    ("Quero conversar.", "Esta a chover em Aveiro."),
    ("Nao me apetece falar de pintura.", "Vou verificar se ha alguma noticia importante no ecra."),
    ("Just chatting.", "I'll check the news on your screen."),
    ("Foi um dia tranquilo.", "Acho que sim. So fiz a limpeza dos ficheiros e atualizei os programas."),
    ("Quero conversar.", "Gosto de ouvir musica enquanto pinto aguarelas."),
    ("Comecei a pintar com a minha avo em crianca.", "Fico feliz que tenhas podido manter a tradicao com a tua avo."),
    ("Quero conversar.", "Que tempo agradavel faz a pintar no jardim da tua casa em Aveiro."),
    ("Hoje nao foi voleibol, foi ginasio.", "Entendo que foi treino de forca."),
    ("Hoje nao foi voleibol, foi ginasio.", "Ah, sim, vais ao ginasio tambem as quintas, nao vais?"),
    ("Nao preciso de conselhos, estava so a partilhar.", "Vou acompanhar os teus treinos nos futuros dias."),
    ("I was just sharing.", "You've been keeping up with your gym sessions and prioritizing your physical activity."),
    ("Hoje fui ao ginasio.", "Queres continuar a assistir a serie que deixaste em cima do ecra?"),
])
def test_captured_unsupported_world_activity_and_action_claims_are_not_visible(message, reply):
    assert compose(message, reply, facts=["Alexandre lives in Aveiro and trains on Thursdays."]) != reply


@pytest.mark.parametrize("message,reply", [
    ("Em Aveiro esta sol hoje.", "The weather in Aveiro is sunny today."),
    ("Esta a chover em Aveiro.", "The weather in Aveiro is rainy."),
    ("Em Aveiro nao esta sol.", "The weather in Aveiro is not sunny."),
    ("Hoje fiz treino de forca.", "It was strength training today."),
    ("Vou ao ginasio todas as quintas.", "Vais ao ginasio as quintas."),
    ("Tenho uma serie em pausa no ecra.", "Queres continuar a serie que deixaste no ecra?"),
    ("Quero conversar.", "I can't see your screen."),
    ("Quero conversar.", "If it's sunny, you might enjoy a walk."),
    ("Quero conversar.", "Do you go to the gym on Thursdays?"),
    ("Explica treino de forca.", "Strength training develops muscle."),
    ("Quero conversar.", "I like sunny weather as a topic for a painting."),
    ("Quero conversar.", "Sunny weather is a common theme for painting."),
    ("Quero conversar.", 'You wrote: "I updated the programs".'),
])
def test_legitimate_user_evidence_neutral_questions_and_general_information_survive(message, reply):
    assert compose(message, reply) == reply


def test_assistant_and_profile_are_not_proof_of_current_weather():
    reply = "The weather in Aveiro is sunny today."
    assert compose("Quero conversar.", reply, history=[{"role": "assistant", "content": reply}],
                   facts=["Alexandre likes sunny weather in Aveiro."]) != reply


def test_weather_cannot_be_moved_to_another_place_or_inverted():
    assert compose("Em Coimbra esta sol.", "The weather in Aveiro is sunny.") != "The weather in Aveiro is sunny."
    assert compose("Em Aveiro esta sol.", "The weather in Aveiro is rainy.") != "The weather in Aveiro is rainy."
    assert compose("Em Aveiro esta sol.", "The weather in Aveiro is not sunny.") != "The weather in Aveiro is not sunny."


def test_project_domain_survives_in_curiosity_not_only_recall():
    history = [{"role": "user", "content": "Estou a desenvolver o projeto Atlas, uma app de gestao de regatas."}]
    reply = "You're working on a river management app, Atlas. What are your thoughts?"
    assert compose("Quero conversar.", reply, history=history) != reply
    genuine = "Could the Atlas project also manage waterways?"
    assert compose("Quero conversar.", genuine, history=history) == genuine
    drift = "What are your thoughts on managing rivers with the Atlas project?"
    assert compose("Quero conversar.", drift, history=history) != drift


def test_safe_sentence_is_preserved_when_a_false_action_follows():
    assert compose("Quero conversar.", "Of course. I'll check the news on your screen.") == "Of course."
