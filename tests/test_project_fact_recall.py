import pytest

from assistant.personal_model import PersonalModel
from tests.test_automatic_routing_regressions import make_engine


FACT = "estou a desenvolver o projeto Atlas, uma aplicação de gestão de regatas"
UPDATE = "Ainda só desenhei a arquitetura do Atlas. Não comecei a implementar."


def build(tmp_path, language="en-GB", replies=None):
    engine, _, local, cloud = make_engine(tmp_path, mode="local", ollama_replies=replies or ["Atlas is a regatta management app."])
    engine._set_response_language(language)
    engine.personal_model = PersonalModel(tmp_path / "personal")
    engine.response_composer.personal_model = engine.personal_model
    return engine, local, cloud


def save(engine, description=FACT, confidence=100, source="user_explicit"):
    return engine.personal_model.add_or_update_entry("projetos", description, description,
        confidence=confidence, source=source, status="confirmado")


@pytest.mark.parametrize("language,question", [
    ("pt-PT", "O que é que já te contei sobre o Atlas?"),
    ("en-GB", "O que é que já te contei sobre o Atlas?"),
    ("en-GB", "What have I already told you about Atlas?"),
])
def test_project_recall_receives_saved_fact_and_recent_user_update(tmp_path, language, question):
    summary = "O Atlas gere regatas; a arquitetura está desenhada, mas a implementação não começou." if language == "pt-PT" else "Atlas manages regattas; the architecture is designed, but implementation hasn't started."
    engine, local, cloud = build(tmp_path, language, ["Understood." if language == "en-GB" else "Percebo.", summary])
    engine.respond("lembra-te que " + FACT)
    engine.respond(UPDATE)
    result = engine.respond(question)
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert trace["memory_recall_detected"] is True
    assert set(trace["grounding_sources"]) >= {"PERSONAL_MODEL", "CONVERSATION_HISTORY"}
    assert trace["llm_calls"] == 1
    assert [c["component"] for c in trace["llm_call_details"]] == ["RESPONSE_COMPOSER"]
    messages = local.calls[-1]["messages"]
    payload = "\n".join(m["content"] for m in messages)
    assert FACT in payload and UPDATE in payload
    assert "PROJECT_MEMORY_RECALL" in payload
    assert ("Preserve the meaning" in payload if language == "en-GB" else "Preserva o significado" in payload)
    assert "Não uses memória persistente por defeito" not in payload
    assert len(local.calls) == 2 and cloud.calls == []
    assert result == summary
    assert len(engine.personal_model.list_entries()) == 1


def test_saved_project_is_recalled_without_conversation_history(tmp_path):
    engine, local, _ = build(tmp_path)
    entry = save(engine)
    engine.memory.clear()
    engine.respond("What did I tell you about Atlas?")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert trace["grounding_sources"] == ["PERSONAL_MODEL"]
    assert trace["selected_memory_ids"] == [entry.id]
    assert FACT in local.calls[-1]["messages"][-1]["content"]


def test_project_evidence_excludes_other_projects_and_assistant_inventions(tmp_path):
    engine, local, _ = build(tmp_path)
    save(engine)
    save(engine, "O projeto Orion já está implementado em Java.")
    engine.memory.append_pair(UPDATE, "Atlas was deployed to production in Java.")
    engine.respond("O que já te contei sobre o Atlas?")
    payload = "\n".join(m["content"] for m in local.calls[-1]["messages"])
    assert FACT in payload and UPDATE in payload
    assert "Orion" not in payload and "Java" not in payload and "deployed" not in payload


def test_unknown_project_has_no_grounded_facts_and_does_not_call_model(tmp_path):
    engine, local, cloud = build(tmp_path)
    save(engine)
    result = engine.respond("What did I tell you about project Orion?")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert trace["grounding_sources"] == []
    assert not trace["response_grounded"]
    assert "Orion" in result
    assert local.calls == [] and cloud.calls == []


@pytest.mark.parametrize("confidence,source", [(40, "user_explicit"), (100, "model_inference")])
def test_hypothesis_is_not_promoted_to_confirmed_project_knowledge(tmp_path, confidence, source):
    engine, local, _ = build(tmp_path)
    save(engine, confidence=confidence, source=source)
    engine.respond("O que já te contei sobre o projeto Atlas?")
    assert not engine.get_last_turn_telemetry()["response_grounded"]
    assert local.calls == []


def test_deleted_project_fact_is_not_resurrected_from_old_save_turn(tmp_path):
    engine, local, _ = build(tmp_path)
    engine.respond("lembra-te que " + FACT)
    engine.personal_model.delete_entry_by_id(engine.personal_model.list_entries()[0].id)
    engine.respond("O que já te contei sobre o projeto Atlas?")
    assert not engine.get_last_turn_telemetry()["response_grounded"]
    assert local.calls == []


def test_public_atlas_question_is_not_a_personal_project_recall(tmp_path):
    engine, _, _ = build(tmp_path)
    save(engine)
    engine.respond("O que é um atlas?")
    assert engine.get_last_turn_telemetry()["selected_path"] == "GENERAL_KNOWLEDGE_QUERY"


def test_history_only_project_name_ignores_sentence_punctuation(tmp_path):
    engine, local, _ = build(tmp_path)
    engine.memory.append_pair("Estou a desenvolver o projeto Atlas.", "Understood.")
    engine.memory.append_pair(UPDATE, "Understood.")
    engine.respond("What did I tell you about Atlas?")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert trace["grounding_sources"] == ["CONVERSATION_HISTORY"]
    assert UPDATE in local.calls[-1]["messages"][-1]["content"]


def test_scoped_long_term_memory_is_not_ignored(tmp_path):
    engine, local, _ = build(tmp_path)
    engine.long_term_memory.context_text = "O projeto Atlas gere regatas.\nO projeto Orion já foi entregue."
    engine.respond("What did I tell you about project Atlas?")
    trace = engine.get_last_turn_telemetry()
    assert trace["grounding_sources"] == ["PERSISTENT_MEMORY"]
    payload = local.calls[-1]["messages"][-1]["content"]
    assert "Atlas gere regatas" in payload
    assert "Orion" not in payload


def test_pronoun_recall_uses_immediately_preceding_user_project(tmp_path):
    engine, local, _ = build(tmp_path)
    save(engine)
    save(engine, "O projeto Orion já foi entregue.")
    engine.memory.append_pair(UPDATE, "Understood.")
    engine.respond("O que já te contei sobre ele?")
    assert engine.get_last_turn_telemetry()["selected_path"] == "MEMORY_RECALL"
    payload = local.calls[-1]["messages"][-1]["content"]
    assert FACT in payload and UPDATE in payload and "Orion" not in payload


def test_pronoun_without_current_project_asks_without_guessing(tmp_path):
    engine, local, _ = build(tmp_path)
    save(engine)
    engine.memory.append_pair("Estou a beber um chá.", "Understood.")
    response = engine.respond("What did I tell you about it?")
    assert engine.get_last_turn_telemetry()["selected_path"] == "MEMORY_RECALL"
    assert "?" in response and "Atlas" not in response
    assert local.calls == []


def test_deleted_project_cannot_be_rehydrated_from_old_paraphrased_summary(tmp_path):
    engine, local, _ = build(tmp_path)
    entry = save(engine)
    engine.personal_model.delete_entry_by_id(entry.id)
    engine.long_term_memory.context_text = "Atlas gere regatas e já tem uma arquitetura."
    engine.respond("What did I tell you about Atlas?")
    assert not engine.get_last_turn_telemetry()["response_grounded"]
    assert local.calls == []


def test_new_confirmed_fact_after_deletion_does_not_revive_old_sources(tmp_path):
    engine, local, _ = build(tmp_path)
    entry = save(engine)
    engine.personal_model.delete_entry_by_id(entry.id)
    new_fact = "O projeto Atlas agora trata de faturação."
    save(engine, new_fact)
    engine.memory.append_pair(UPDATE, "Understood.")
    engine.long_term_memory.context_text = "Atlas era uma aplicação de regatas."
    engine.respond("What did I tell you about Atlas?")
    payload = "\n".join(m["content"] for m in local.calls[-1]["messages"])
    assert new_fact in payload and "regatas" not in payload and UPDATE not in payload
    # Final greeting cleanup may read history for style, but it must not enter
    # the model's factual evidence after a deletion.
    assert '"source": "CONVERSATION_HISTORY"' not in payload
    assert '"source": "PERSISTENT_MEMORY"' not in payload
    assert "PERSONAL_MODEL" in engine.get_last_turn_telemetry()["grounding_sources"]
