from copy import deepcopy

import pytest

from tests.test_automatic_routing_regressions import make_engine


def ready_email(tmp_path, language="pt-PT"):
    engine, _, local, _ = make_engine(tmp_path, mode="local", ollama_replies=["Percebo." if language == "pt-PT" else "I see."])
    engine._set_response_language(language)
    engine.respond("vamos escrever um mail")
    engine.respond("E para o Joao.")
    engine.respond("E para perguntar se pode rever o relatorio ate sexta-feira.")
    task = engine._active_task_context
    assert task.task_type == "compose_email" and task.status == "ready"
    return engine, task, local


@pytest.mark.parametrize("message", [
    "Ainda nao escrevas o rascunho.",
    "Qual era o destinatario?",
    "O que ficou por decidir nas ferias?",
    "Quero so conversar, sem falar de trabalho.",
    "Estou a beber um cha.",
    "Nao tenho nada para acrescentar.",
    "Obrigado, fico por aqui.",
])
def test_ready_email_does_not_capture_unrelated_long_dialogue_turns(tmp_path, message):
    engine, task, _ = ready_email(tmp_path)
    before = deepcopy((task.entities, task.parameters, task.key_points, task.collected_facts))
    engine.respond(message)
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] != "TASK_CONTINUATION"
    assert (task.entities, task.parameters, task.key_points, task.collected_facts) == before
    assert not task.parameters.get("generated_draft")


def test_explicit_topic_shift_is_not_stored_as_email_content(tmp_path):
    engine, task, local = ready_email(tmp_path)
    before = list(task.key_points)
    engine.respond("Muda de tema.")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "TOPIC_SHIFT"
    assert task.key_points == before
    assert local.calls == []


@pytest.mark.parametrize("fragment", [
    "o funcionamento e as limitacoes",
    "as vantagens e desvantagens em relacao ao Dijkstra",
])
def test_positive_nominal_email_content_remains_available(tmp_path, fragment):
    engine, task, local = ready_email(tmp_path)
    task.parameters["topic"] = "algoritmo Bellman Ford"
    engine.respond(fragment)
    assert engine.get_last_turn_telemetry()["selected_path"] == "TASK_CONTINUATION"
    assert task.key_points == [fragment]
    assert local.calls == []
