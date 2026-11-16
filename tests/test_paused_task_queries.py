from copy import deepcopy

import pytest

from assistant.task_intelligence import update_task_knowledge
from tests.test_automatic_routing_regressions import make_engine


def trip_with_active_email(tmp_path, language="en-GB"):
    engine, _, local, _ = make_engine(tmp_path, mode="local", ollama_replies=["Unrelated model response."])
    engine._set_response_language(language)
    engine.respond("Vamos preparar umas ferias em Estocolmo.")
    trip = engine._active_task_context
    engine.respond("Quero descansar e caminhar na natureza.")
    engine.respond("Vamos escrever um mail.")
    engine.respond("E para o Joao.")
    engine.respond("E para perguntar se pode rever o relatorio ate sexta-feira.")
    email = engine._active_task_context
    assert email.task_type == "compose_email" and trip.status == "paused"
    return engine, trip, email, local


@pytest.mark.parametrize("language,message,gap", [
    ("pt-PT", "O que ficou por decidir nas ferias?", "datas"),
    ("en-GB", "O que ficou por decidir nas ferias?", "dates"),
    ("en-GB", "What remains undecided for the holidays?", "dates"),
])
def test_paused_trip_query_uses_real_knowledge_without_resuming_or_mutation(tmp_path, language, message, gap):
    engine, trip, email, local = trip_with_active_email(tmp_path, language)
    before = deepcopy(engine._work_session)
    response = engine.respond(message)
    assert gap in response.lower()
    assert "Estocolmo" in response
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "TASK_INTELLIGENCE"
    assert trace["task_intelligence_task_id"] == trip.id
    assert trace["llm_calls"] == 0
    assert "TASK_KNOWLEDGE" in trace["grounding_sources"]
    assert engine._active_task_context is email
    assert engine._work_session == before
    assert local.calls == []


def test_two_paused_trips_require_clarification_but_a_named_trip_is_unambiguous(tmp_path):
    engine, trip, email, local = trip_with_active_email(tmp_path)
    other = engine._create_task_context("plan_trip")
    other.status = "paused"
    other.parameters["destination"] = "Lisboa"
    update_task_knowledge(engine._work_session, other, "Vamos preparar uma viagem em Lisboa.")
    engine._update_task_artifact_ui(other)
    engine._work_session.paused_task_stack.append(other)
    before = deepcopy(engine._work_session)
    response = engine.respond("O que ficou por decidir nas ferias?")
    assert "?" in response
    assert "Estocolmo" in response and "Lisboa" in response
    assert engine._work_session == before
    response = engine.respond("O que ficou por decidir na viagem a Lisboa?")
    assert "Lisboa" in response and "Estocolmo" not in response
    assert engine.get_last_turn_telemetry()["task_intelligence_task_id"] == other.id
    assert engine._active_task_context is email
    assert engine._work_session == before
    assert local.calls == []


def test_missing_trip_does_not_answer_from_the_active_email(tmp_path):
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine._set_response_language("en-GB")
    engine.respond("Vamos escrever um mail.")
    email = engine._active_task_context
    response = engine.respond("O que ficou por decidir nas ferias?")
    assert "no" in response.lower() and "trip" in response.lower()
    assert engine._active_task_context is email
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert local.calls == []


def test_unknown_named_trip_is_not_substituted_with_the_only_known_trip(tmp_path):
    engine, _, email, local = trip_with_active_email(tmp_path)
    response = engine.respond("O que ficou por decidir na viagem a Lisboa?")
    assert "Estocolmo" not in response
    assert "no" in response.lower() or "?" in response
    assert engine._active_task_context is email
    assert engine.get_last_turn_telemetry()["llm_calls"] == 0
    assert local.calls == []


def test_paused_comparison_query_uses_the_same_resolver_without_switching_tasks(tmp_path):
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine._set_response_language("en-GB")
    engine.respond("Compara Samsung com Apple.")
    comparison = engine._active_task_context
    engine.respond("Vamos escrever um mail.")
    email = engine._active_task_context
    before = deepcopy(engine._work_session)
    response = engine.respond("O que sabemos sobre a comparacao?")
    assert "Samsung" in response and "Apple" in response
    assert engine._active_task_context is email
    assert engine._work_session == before
    assert engine.get_last_turn_telemetry()["task_intelligence_task_id"] == comparison.id
    assert local.calls == []


def test_unqualified_query_keeps_existing_active_task_wording(tmp_path):
    from assistant.task_intelligence import answer_task_query
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine.respond("Vamos preparar umas ferias em Estocolmo.")
    task = engine._active_task_context
    message = "Ha informacao contraditoria?"
    expected = answer_task_query(engine._work_session, task, message)
    assert engine.respond(message) == expected
    assert local.calls == []
