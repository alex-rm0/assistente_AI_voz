from __future__ import annotations

import pytest

from assistant.delegation import DelegationManager, DelegationTarget


def test_delegates_codebase_work_to_codex() -> None:
    manager = DelegationManager()

    decision = manager.decide("Implementa testes para este projeto.", "Programacao")

    assert decision.target == DelegationTarget.CODEX
    assert "Codex" in decision.prepared_prompt
    assert "Implementa testes" in decision.prepared_prompt


def test_delegates_broad_reasoning_to_chatgpt() -> None:
    manager = DelegationManager()

    decision = manager.decide("Faz uma estrategia para estudar RVCC.", "RVCC")

    assert decision.target == DelegationTarget.CHATGPT
    assert "ChatGPT" in decision.prepared_prompt


def test_delegates_external_tool_request() -> None:
    manager = DelegationManager()

    decision = manager.decide("Abre o Word para escrever isto.", "Documentos")

    assert decision.target == DelegationTarget.EXTERNAL_TOOL


def test_local_simple_request_stays_local() -> None:
    manager = DelegationManager()

    decision = manager.decide("Ola, como estas?", "Geral")

    assert decision.target == DelegationTarget.LOCAL


@pytest.mark.parametrize("message", [
    "Ainda só desenhei a arquitetura do Atlas. Não comecei a implementar.",
    "Estou a implementar o projeto aos poucos.",
    "Não comecei a implementar, mas já desenhei a arquitetura.",
    "Hoje fiz um commit no projeto.",
    "Estou a trabalhar com Git.",
    "Como funciona um commit?",
    "Qual é a diferença entre implementar e refatorar?",
    "Hoje fiz a digitalização das notas.",
    "Não quero usar Codex.",
    "Por favor, não faças commit.",
    'O professor disse: "Implementa os testes".',
    "O professor disse: «Implementa os testes».",
    "I designed the architecture but haven't started implementing yet.",
    "I made a commit yesterday.",
])
def test_reports_negations_and_technical_words_are_not_work_requests(message):
    decision = DelegationManager().decide(message, "Programacao", "TECH_CONTEXT: projeto, testes e arquitetura")
    assert decision.target == DelegationTarget.LOCAL


@pytest.mark.parametrize("message", [
    "Implementa testes para este projeto.",
    "Podes implementar isto?",
    "Corrige este erro.",
    "Consegues corrigir este erro no código?",
    "Refatora este módulo.",
    "Cria testes para este módulo.",
    "Faz um commit com estas alterações.",
    "Revê esta pull request.",
    "Mostra o git diff.",
    "Ainda não comecei a implementar. Mas implementa os testes.",
    "Não faças commit; corrige apenas os testes.",
    "Manda para o Codex este pedido.",
    "Prepara para o Codex.",
    "Quero usar Codex para isto.",
    'Implementa a função "Atlas".',
    "Por favor, podes implementar os testes?",
])
def test_actual_work_requests_still_delegate(message):
    assert DelegationManager().decide(message).target == DelegationTarget.CODEX


@pytest.mark.parametrize("language,message,reply", [
    ("pt-PT", "Ainda só desenhei a arquitetura do Atlas. Não comecei a implementar.", "Já tens a estrutura pensada."),
    ("en-GB", "Ainda só desenhei a arquitetura do Atlas. Não comecei a implementar.", "You have the structure in mind."),
    ("en-GB", "I designed the architecture but haven't started implementing yet.", "You have the structure in mind."),
])
def test_project_progress_stays_in_conversation_without_tool_selection(tmp_path, language, message, reply):
    from tests.test_automatic_routing_regressions import make_engine
    engine, _, local, cloud = make_engine(tmp_path, mode="local", ollama_replies=[reply])
    engine._set_response_language(language)
    result = engine.respond(message)
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "GENERAL_CONVERSATION"
    assert trace["response_source"] == "RESPONSE_COMPOSER"
    assert trace["llm_calls"] == 1
    assert [call["component"] for call in trace["llm_call_details"]] == ["RESPONSE_COMPOSER"]
    assert len(local.calls) == 1 and cloud.calls == []
    assert result == reply


def test_explicit_work_after_progress_report_still_delegates_in_engine(tmp_path):
    from tests.test_automatic_routing_regressions import make_engine
    engine, _, local, cloud = make_engine(tmp_path, mode="local")
    engine.respond("Ainda só desenhei a arquitetura do Atlas. Mas implementa os testes.")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "DELEGATION"
    assert trace["llm_calls"] == 0
    assert local.calls == [] and cloud.calls == []
