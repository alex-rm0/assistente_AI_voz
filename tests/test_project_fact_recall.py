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


@pytest.mark.parametrize("language,bad", [
    ("en-GB", "Atlas is an application for waterway management."),
    ("en-GB", "Atlas manages sailing races; implementation has not started."),
    ("en-GB", "Atlas manages rowing races; implementation has not started."),
    ("en-GB", "Atlas is a water management application for managing regattas. The architecture is designed, but implementation hasn't started."),
    ("en-GB", "Atlas manages regattas and you have finished implementation."),
    ("pt-PT", "O Atlas gere rios e a implementacao ja terminou."),
    ("pt-PT", "Ainda nao comecei a implementar o Atlas, uma aplicacao de regatas."),
])
def test_distorted_project_recall_uses_natural_grounded_fallback(tmp_path, language, bad):
    engine, local, cloud = build(tmp_path, language, [bad])
    save(engine)
    engine.memory.append_pair(UPDATE, "Understood.")
    result = engine.respond("O que ja te contei sobre o Atlas?")
    assert result != bad
    assert "regatta" in result.lower() if language == "en-GB" else "regatas" in result.lower()
    assert "architecture" in result.lower() if language == "en-GB" else "arquitetura" in result.lower()
    assert "?" not in result and "\n" not in result
    assert FACT not in result and UPDATE not in result
    assert not any(word in result for word in ("PERSONAL_MODEL", "confidence", "source=", "retrieved_records"))
    trace = engine.get_last_turn_telemetry()
    assert trace["llm_calls"] == 1 and cloud.calls == [] and len(local.calls) == 1


@pytest.mark.parametrize("fact,update,bad,expected", [
    ("O projeto Ponte e um portal de inscricoes em eventos. A responsavel e Carina, com C, nao Karina.",
     "A validacao do projeto Ponte ainda nao terminou.",
     "Ponte is an events portal run by Karina. Validation is complete.", "Carina"),
    ("O projeto Farol serve para agendar consultas. A fase de testes nao terminou e a entrega foi adiada.",
     "Ainda nao entreguei o Farol ao cliente.", "I have delivered Farol to the client.", "not"),
    ("O projeto Delta e um inventario de equipamento. O orcamento e de 1250 euros e o prazo e 19 de junho.",
     "No Delta, o orcamento ainda nao foi aprovado.",
     "Delta has an approved budget of 1500 euros and a deadline of 20 June.", "1250"),
    ("O projeto Lume comecou como catalogo de fotografias.",
     "Mudei o objetivo do Lume: agora e um diario de viagens, nao um catalogo de fotografias.",
     "Lume is a photographic catalogue.", "travel diary"),
    ("O projeto Brisa e uma aplicacao de notas. Ainda nao defini o orcamento, a data de entrega nem a linguagem de programacao.",
     "No Brisa, ainda estou a decidir por onde comecar.",
     "Brisa has a budget of 500 euros and will be built in Python.", "not"),
])
def test_recall_contract_covers_names_negation_values_updates_and_unknowns(tmp_path, fact, update, bad, expected):
    engine, local, _ = build(tmp_path, replies=[bad])
    save(engine, fact)
    engine.memory.append_pair(update, "Understood.")
    project = fact.split()[2]
    result = engine.respond(f"What did I tell you about project {project}?")
    assert result != bad and expected in result
    assert "?" not in result and "\n" not in result
    assert "protected_facts" in local.calls[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "O Atlas gere regatas; a arquitetura esta desenhada, mas ainda nao comecaste a implementar."),
    ("en-GB", "Atlas manages regattas; the architecture is designed, but implementation hasn't started."),
])
def test_faithful_natural_recall_is_preserved_not_rewritten_as_inventory(tmp_path, language, reply):
    engine, _, _ = build(tmp_path, language, [reply])
    save(engine)
    engine.memory.append_pair(UPDATE, "Understood.")
    assert engine.respond("O que ja te contei sobre o Atlas?") == reply


def test_unrecognised_domain_does_not_get_a_guessed_translation(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Zeta is a regatta management application."])
    save(engine, "O projeto Zeta trabalha com espectroscopia Raman.")
    result = engine.respond("What did I tell you about project Zeta?")
    assert "regatta" not in result.lower()
    assert "Zeta" in result and "reliably" in result


@pytest.mark.parametrize("extra", [
    " The approved budget is 9000 euros.",
    " But implementation is complete now.",
    " You started implementation yesterday.",
])
def test_correct_anchor_cannot_mask_an_added_contradiction(tmp_path, extra):
    good = "Atlas manages regattas; the architecture is designed, but implementation hasn't started."
    engine, _, _ = build(tmp_path, replies=[good + extra])
    save(engine)
    engine.memory.append_pair(UPDATE, "Understood.")
    result = engine.respond("What did I tell you about Atlas?")
    assert result != good + extra and "9000" not in result


@pytest.mark.parametrize("fact", [
    "Talvez o projeto Atlas seja uma aplicacao de gestao de regatas.",
    "O projeto Atlas nao e uma aplicacao de gestao de regatas.",
])
def test_fallback_never_promotes_uncertain_or_negated_purpose(tmp_path, fact):
    engine, _, _ = build(tmp_path, replies=["Atlas is a regatta management application."])
    engine.memory.append_pair(fact, "Understood.")
    result = engine.respond("What did I tell you about Atlas?")
    assert "intended to manage regattas" not in result
    assert "reliably" in result


def test_conflicting_values_do_not_become_a_false_fallback_receipt(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Delta has a budget of 100 euros."])
    save(engine, "O projeto Delta e um inventario de equipamento. O orcamento e de 1250 euros.")
    engine.memory.append_pair("No projeto Delta, o orcamento e de 1500 euros.", "Understood.")
    result = engine.respond("What did I tell you about Delta?")
    assert "planned budget is 1250" not in result


def test_responsible_name_keeps_spelling_and_accents_in_fallback(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Ponte is run by Maria."])
    save(engine, "O projeto Ponte é um portal de inscrições em eventos. A responsável é João.")
    result = engine.respond("What did I tell you about Ponte?")
    assert "João" in result and "Maria" not in result


@pytest.mark.parametrize("fact,reply", [
    ("O projeto Farol serve para agendar consultas.", "Farol is for scheduling appointments."),
    ("O projeto Lume agora e um diario de viagens.", "Lume is now a travel diary, rather than a photo catalogue."),
    ("O projeto Delta e um inventario de equipamento. O prazo e 19 de junho.",
     "Delta is an inventory of equipment, with a deadline of the 19th of June."),
    ("O projeto Brisa e uma aplicacao de notas.", "Brisa is an application for taking notes."),
])
def test_valid_domain_paraphrases_survive_the_guard(tmp_path, fact, reply):
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, fact)
    result = engine.respond(f"What did I tell you about project {fact.split()[2]}?")
    assert result == reply


def test_protected_facts_encode_the_negative_not_just_a_field_label(tmp_path):
    engine, local, _ = build(tmp_path)
    save(engine)
    engine.memory.append_pair(UPDATE, "Understood.")
    engine.respond("What did I tell you about Atlas?")
    payload = local.calls[-1]["messages"][-1]["content"]
    assert "you haven't started implementation yet" in payload


def test_budget_contradiction_cannot_hide_behind_a_correct_negative(tmp_path):
    bad = "Delta is an equipment inventory with an approved budget of 1250 euros. The budget has not been approved."
    engine, _, _ = build(tmp_path, replies=[bad])
    save(engine, "O projeto Delta e um inventario de equipamento. O orcamento e de 1250 euros.")
    engine.memory.append_pair("No Delta, o orcamento ainda nao foi aprovado.", "Understood.")
    assert engine.respond("What did I tell you about Delta?") != bad


def test_literal_record_is_interpreted_not_returned_as_the_answer(tmp_path):
    fact = "O projeto Atlas é uma aplicação de gestão de regatas."
    engine, _, _ = build(tmp_path, "pt-PT", [fact])
    save(engine, fact)
    response = engine.respond("O que ja te contei sobre o Atlas?")
    assert response != fact and "regatas" in response


@pytest.mark.parametrize("update", [
    "Mudei o objetivo do Atlas: agora e uma aplicacao de faturacao.",
    "A arquitetura do Atlas ainda nao esta desenhada.",
])
def test_uncertain_contract_never_reintroduces_an_obsolete_fact(tmp_path, update):
    engine, _, _ = build(tmp_path, replies=["Atlas is for managing regattas; its architecture is designed."])
    save(engine)
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond("What did I tell you about Atlas?")
    assert "architecture is designed" not in result
    if "arquitetura" in update:
        assert "regattas" in result and "reliably" not in result
    else:
        assert "reliably" in result


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("fact,update,model_reply,current,obsolete", [
    ("O projeto Arca e um inventario de equipamento. O orcamento e de 1250 euros.",
     "No projeto Arca, corrigi o orcamento para 1500 euros.",
     "Arca is an equipment inventory. The budget changed to 1500 euros. Want more details?",
     "1500", "1250"),
    ("O projeto Oficina e um inventario de equipamento. O prazo e 19 de junho.",
     "No projeto Oficina, corrigi o prazo: agora e 26 de junho, nao 19 de junho.",
     "Oficina is an equipment inventory, now due on 26 June. Anything else?", "26", "19"),
    ("O projeto Tecido e uma aplicacao de gestao de regatas. Ainda nao comecei a implementar.",
     "No projeto Tecido, ja comecei a implementar e terminei o primeiro modulo.",
     "Tecido manages sailing regattas. You have started implementation. Want more details?",
     None, None),
])
def test_fallback_uses_latest_explicit_update_not_the_obsolete_fact(tmp_path, language, fact, update, model_reply, current, obsolete):
    engine, local, _ = build(tmp_path, language, [model_reply])
    save(engine, fact)
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond(f"What did I tell you about project {fact.split()[2]}?")
    if current:
        assert current in result and obsolete not in result
    else:
        assert "has started" in result if language == "en-GB" else "j\u00e1 come\u00e7ou" in result
        assert "haven't started" not in result and "n\u00e3o come\u00e7aste" not in result
    assert "?" not in result and "reliably" not in result and "seguran\u00e7a" not in result
    assert len(local.calls) == 1


def test_faithful_budget_correction_is_preserved(tmp_path):
    reply = "Arca is an equipment inventory. The budget was 1250 euros; you corrected it to 1500 euros."
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, "O projeto Arca e um inventario de equipamento. O orcamento e de 1250 euros.")
    engine.memory.append_pair("No projeto Arca, corrigi o orcamento para 1500 euros.", "Understood.")
    assert engine.respond("What did I tell you about Arca?") == reply


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_immediate_unambiguous_progress_update_does_not_need_project_name(tmp_path, language):
    engine, local, _ = build(tmp_path, language, ["Trilho is a notes application. Anything else?"])
    fact = "O projeto Trilho e uma aplicacao de notas. Ainda nao comecei a implementar."
    save(engine, fact)
    engine.memory.append_pair("lembra-te que " + fact, "Saved.")
    engine.memory.append_pair("Ja comecei a implementar e terminei o primeiro modulo.", "Understood.")
    result = engine.respond("What did I tell you about Trilho?")
    assert "has started" in result if language == "en-GB" else "j\u00e1 come\u00e7ou" in result
    assert "primeiro modulo" in local.calls[-1]["messages"][-1]["content"]


def test_progress_for_another_project_is_not_attached_to_the_requested_one(tmp_path):
    engine, local, _ = build(tmp_path, replies=["Arca is an equipment inventory. Want more details?"])
    save(engine, "O projeto Arca e um inventario de equipamento. Ainda nao comecei a implementar.")
    engine.memory.append_pair("O projeto Cedro e uma aplicacao de notas.", "Understood.")
    engine.memory.append_pair("Ja comecei a implementar e terminei o primeiro modulo.", "Understood.")
    result = engine.respond("What did I tell you about Arca?")
    assert "haven't started" in result
    assert "primeiro modulo" not in local.calls[-1]["messages"][-1]["content"]


def test_unsupported_budget_revision_drops_only_that_attribute(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Arca is an equipment inventory with a budget of 1250 euros."])
    save(engine, "O projeto Arca e um inventario de equipamento. O orcamento e de 1250 euros.")
    engine.memory.append_pair("No projeto Arca, corrigi o orcamento, mas ainda nao decidi o valor.", "Understood.")
    result = engine.respond("What did I tell you about Arca?")
    assert "inventory" in result and "1250" not in result and "reliably" not in result


def test_later_denial_can_correct_an_earlier_progress_statement(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Tecido manages regattas. Want more details?"])
    save(engine, "O projeto Tecido e uma aplicacao de gestao de regatas.")
    engine.memory.append_pair("No projeto Tecido, ja comecei a implementar.", "Understood.")
    engine.memory.append_pair("Enganei-me no projeto Tecido: ainda nao comecei a implementar.", "Understood.")
    result = engine.respond("What did I tell you about Tecido?")
    assert "haven't started" in result and "implementation has started" not in result


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_successive_budget_corrections_and_stale_summary(tmp_path, language):
    engine, _, _ = build(tmp_path, language, ["Arca is an equipment inventory. Anything else?"])
    save(engine, "O projeto Arca e um inventario de equipamento. O orcamento e de 1250 euros.")
    engine.memory.append_pair("No projeto Arca, corrigi o orcamento para 1500 euros.", "Understood.")
    engine.memory.append_pair("No projeto Arca, ajustei o orcamento para 1700 euros.", "Understood.")
    engine.long_term_memory.context_text = "O projeto Arca e um inventario de equipamento. O orcamento e de 1250 euros."
    result = engine.respond("What did I tell you about Arca?")
    assert "1700" in result and "1250" not in result and "1500" not in result


def test_english_correction_updates_the_same_budget_attribute(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Kite is an equipment inventory. Anything else?"])
    save(engine, "Project Kite is an equipment inventory. The budget is 1250 euros.")
    engine.memory.append_pair("For project Kite, I corrected the budget to 1500 euros.", "Understood.")
    result = engine.respond("What did I tell you about Kite?")
    assert "1500" in result and "1250" not in result


def test_uncertain_progress_does_not_turn_into_a_confirmed_started_state(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Tecido manages regattas. Anything else?"])
    save(engine, "O projeto Tecido e uma aplicacao de gestao de regatas. Ainda nao comecei a implementar.")
    engine.memory.append_pair("Se no projeto Tecido ja comecei a implementar? Ainda nao.", "Understood.")
    result = engine.respond("What did I tell you about Tecido?")
    assert "haven't started" in result


def test_current_started_state_rejects_a_negated_model_paraphrase(tmp_path):
    bad = "You mentioned that the Tecido project is a regatta management application, and you haven't yet started implementing it."
    engine, _, _ = build(tmp_path, replies=[bad])
    save(engine, "O projeto Tecido e uma aplicacao de gestao de regatas. Ainda nao comecei a implementar.")
    engine.memory.append_pair("No projeto Tecido, ja comecei a implementar e terminei o primeiro modulo.", "Understood.")
    result = engine.respond("What did I tell you about Tecido?")
    assert result != bad and "implementation has started" in result.lower()


def test_immediate_denial_can_correct_progress_without_repeating_the_name(tmp_path):
    engine, local, _ = build(tmp_path, replies=["Tecido manages regattas. Anything else?"])
    save(engine, "O projeto Tecido e uma aplicacao de gestao de regatas.")
    engine.memory.append_pair("No projeto Tecido, ja comecei a implementar.", "Understood.")
    engine.memory.append_pair("Enganei-me: ainda nao comecei a implementar.", "Understood.")
    result = engine.respond("What did I tell you about Tecido?")
    assert "haven't started" in result
    assert "Enganei-me: ainda nao comecei" in local.calls[-1]["messages"][-1]["content"]


def test_current_budget_cannot_coexist_with_an_old_composite_unknown_statement(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Brisa is a notes application. Anything else?"])
    save(engine, "O projeto Brisa e uma aplicacao de notas. Ainda nao defini o orcamento, a data de entrega nem a linguagem de programacao.")
    engine.memory.append_pair("No projeto Brisa, corrigi o orcamento para 1500 euros.", "Understood.")
    result = engine.respond("What did I tell you about Brisa?")
    assert "1500" in result and "not decided on a budget" not in result


@pytest.mark.parametrize("language,fact,update,reply", [
    ("pt-PT", "O projeto Vargem serve para desenhar jardins acessiveis a pessoas com mobilidade reduzida.",
     "No Vargem, ja terminei o levantamento do terreno e falta desenhar os percursos.",
     "O Vargem procura tornar os jardins acess\u00edveis. J\u00e1 fizeste o levantamento do terreno; falta desenhar os percursos."),
    ("en-GB", "O projeto Vargem serve para desenhar jardins acessiveis a pessoas com mobilidade reduzida.",
     "No Vargem, ja terminei o levantamento do terreno e falta desenhar os percursos.",
     "Vargem is about designing accessible gardens for people with reduced mobility. You've completed the site survey and still need to draw the pathways."),
    ("pt-PT", "O projeto Saldo e uma aplicacao de faturacao para pequenas associacoes.",
     "No Saldo, ainda nao defini o prazo.",
     "O Saldo ajuda pequenas associa\u00e7\u00f5es com a fatura\u00e7\u00e3o. Ainda n\u00e3o definiste um prazo."),
    ("en-GB", "O projeto Saldo e uma aplicacao de faturacao para pequenas associacoes.",
     "No Saldo, ainda nao defini o prazo.",
     "Saldo is an invoicing application for small associations, with no deadline set yet."),
    ("en-GB", "O projeto Caderno e um bloco digital de apontamentos.",
     "No Caderno, ainda estou a decidir por onde comecar.",
     "Caderno is your digital notebook. You're still deciding where to begin."),
    ("en-GB", "O projeto Caderno e um bloco digital de apontamentos.",
     "No Caderno, ainda estou a decidir por onde comecar.",
     "Caderno is a note-taking application. You're still deciding where to begin."),
    ("en-GB", "O projeto Dobra serve para ensinar dobragens de papel a adultos.",
     "No Dobra, ainda estou a preparar as primeiras atividades.",
     "Dobra is about teaching paper folding to adults. You're still preparing the first activities."),
])
def test_unknown_domain_does_not_erase_a_useful_natural_paraphrase(tmp_path, language, fact, update, reply):
    engine, local, _ = build(tmp_path, language, [reply])
    save(engine, fact)
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond(f"What did I tell you about project {fact.split()[2]}?")
    assert result == reply
    assert len(local.calls) == 1


@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "O Margem serve para organizar notas. O or\u00e7amento ainda est\u00e1 por decidir."),
    ("en-GB", "Margem is a notes application. You haven't decided on its budget yet."),
])
def test_uncertain_budget_does_not_make_the_project_purpose_uncertain(tmp_path, language, reply):
    engine, _, _ = build(tmp_path, language, [reply])
    save(engine, "O projeto Margem e uma aplicacao de notas.")
    engine.memory.append_pair("No projeto Margem, talvez reserve 3000 euros, mas ainda nao decidi.", "Understood.")
    result = engine.respond("What did I tell you about Margem?")
    assert "reliably" not in result and "seguran\u00e7a" not in result
    assert "notas" in result if language == "pt-PT" else "notes" in result
    assert "3000" not in result


def test_tentative_amount_cannot_become_a_confirmed_budget(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Margem is a notes application. Its budget is 3000 euros."])
    save(engine, "O projeto Margem e uma aplicacao de notas.")
    engine.memory.append_pair("No projeto Margem, talvez reserve 3000 euros, mas ainda nao decidi.", "Understood.")
    result = engine.respond("What did I tell you about Margem?")
    assert "notes" in result and "Its budget is 3000" not in result and "reliably" not in result


def test_unknown_domain_retains_good_content_without_followup_or_invented_emotion(tmp_path):
    useful = "O Caderno \u00e9 o teu bloco digital de apontamentos."
    engine, local, _ = build(tmp_path, "pt-PT", [useful + " Est\u00e1s a ter dificuldade em decidir por onde come\u00e7ar. Queres ajuda?"])
    save(engine, "O projeto Caderno e um bloco digital de apontamentos.")
    engine.memory.append_pair("No Caderno, ainda estou a decidir por onde comecar.", "Understood.")
    result = engine.respond("O que ja te contei sobre o Caderno?")
    assert result == useful
    assert len(local.calls) == 1


def test_unknown_domain_still_rejects_an_invented_number_without_erasing_good_sentence(tmp_path):
    useful = "Vargem is about accessible garden design."
    engine, _, _ = build(tmp_path, replies=[useful + " The budget is 9000 euros."])
    save(engine, "O projeto Vargem serve para desenhar jardins acessiveis.")
    assert engine.respond("What did I tell you about Vargem?") == useful


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_unknown_domain_fallback_can_still_use_a_known_unset_deadline(tmp_path, language):
    fact = "O projeto Saldo e uma aplicacao de faturacao para pequenas associacoes."
    engine, _, _ = build(tmp_path, language, [fact])
    save(engine, fact)
    engine.memory.append_pair("No Saldo, ainda nao defini o prazo.", "Understood.")
    result = engine.respond("What did I tell you about Saldo?")
    assert "reliably" not in result and "seguran\u00e7a" not in result
    assert "data de entrega" in result if language == "pt-PT" else "delivery date" in result
    assert fact not in result


@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "Pelo que me contaste, o Zeta envolve espectroscopia Raman."),
    ("en-GB", "Zeta concerns Raman spectroscopy."),
])
def test_unrecognised_domain_keeps_its_named_reference_without_forcing_a_template(tmp_path, language, reply):
    engine, _, _ = build(tmp_path, language, [reply])
    save(engine, "O projeto Zeta trabalha com espectroscopia Raman.")
    assert engine.respond("What did I tell you about Zeta?") == reply


def test_filter_does_not_keep_a_confirmation_of_a_removed_invention(tmp_path):
    useful = "Vargem is about accessible garden design."
    engine, _, _ = build(tmp_path, replies=[useful + " The budget is 9000 euros. It has been confirmed."])
    save(engine, "O projeto Vargem serve para desenhar jardins acessiveis.")
    assert engine.respond("What did I tell you about Vargem?") == useful


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("question", [
    "Lembras-te do que te disse sobre o projeto Pinho?",
    "Ainda te lembras do projeto Pinho?",
    "Recordas-te do que te contei sobre o projeto Pinho?",
    "Do you remember what I told you about project Pinho?",
])
def test_project_recall_variants_do_not_go_to_academic_memory(tmp_path, language, question):
    from assistant.long_term_memory import LongTermMemory

    reply = ("O Pinho \u00e9 uma aplica\u00e7\u00e3o de notas, como me contaste." if language == "pt-PT" else
             "Pinho is a notes application.")
    engine, local, cloud = build(tmp_path, language, [reply])
    engine.long_term_memory = LongTermMemory(tmp_path / "persistent", embeddings_enabled=False)
    academic_queries = []
    search_academic = engine.long_term_memory.search_structured_facts_text
    def record_academic_query(*args, **kwargs):
        academic_queries.append(args)
        return search_academic(*args, **kwargs)
    engine.long_term_memory.search_structured_facts_text = record_academic_query
    save(engine, "O projeto Pinho e uma aplicacao de notas.")
    result = engine.respond(question)
    trace = engine.get_last_turn_telemetry()
    assert academic_queries == []
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert "PERSONAL_MODEL" in trace["grounding_sources"]
    assert trace["llm_calls"] == 1 and cloud.calls == []
    assert "PROJECT_MEMORY_RECALL" in local.calls[-1]["messages"][-1]["content"]
    assert result == reply
    assert len(engine.personal_model.list_entries()) == 1


@pytest.mark.parametrize("question", [
    "Lembras-te do exame que tenho na sexta-feira?",
    "Lembras-te do exame sobre o projeto Pinho?",
])
def test_academic_recall_is_not_reclassified_as_a_project_query(question):
    from assistant.memory_recall import is_memory_recall_question
    assert is_memory_recall_question(question.lower())


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
def test_exam_about_a_project_still_uses_academic_retrieval(tmp_path, language):
    from assistant.long_term_memory import LongTermMemory

    engine, local, cloud = build(tmp_path, language)
    engine.long_term_memory = LongTermMemory(tmp_path / "persistent", embeddings_enabled=False)
    save(engine, "O projeto Pinho e uma aplicacao de notas.")
    engine.respond("Lembras-te do exame sobre o projeto Pinho?")
    trace = engine.get_last_turn_telemetry()
    assert trace["selected_path"] == "MEMORY_RECALL"
    assert "PERSONAL_MODEL" not in trace["grounding_sources"]
    assert trace["llm_calls"] == 0 and not local.calls and not cloud.calls


def test_project_called_exame_is_not_the_academic_topic(tmp_path):
    engine, local, _ = build(tmp_path)
    save(engine, "O projeto Exame e uma aplicacao de notas.")
    engine.respond("Lembras-te do projeto Exame?")
    assert "PERSONAL_MODEL" in engine.get_last_turn_telemetry()["grounding_sources"]
    assert len(local.calls) == 1


@pytest.mark.parametrize("language,fact,reply", [
    ("pt-PT", "O projeto Vela e uma aplicacao de gestao de regatas de vela.",
     "O Vela ajuda a gerir regatas de vela."),
    ("en-GB", "O projeto Vela e uma aplicacao de gestao de regatas de vela.",
     "Vela is an application for managing sailing regattas."),
    ("en-GB", "O projeto Largada e uma aplicacao de gestao de regatas de remo.",
     "Largada is an application for managing rowing races."),
    ("pt-PT", "Project Largada is an application for managing rowing regattas.",
     "O Largada serve para gerir regatas de remo."),
])
def test_supported_regatta_specialisation_is_preserved(tmp_path, language, fact, reply):
    engine, local, cloud = build(tmp_path, language, [reply])
    save(engine, fact)
    project = fact.split()[2] if fact.startswith("O ") else fact.split()[1]
    result = engine.respond(f"What did I tell you about project {project}?")
    assert result == reply
    assert len(local.calls) == 1 and not cloud.calls


@pytest.mark.parametrize("language,expected", [("pt-PT", "regatas de vela"), ("en-GB", "sailing regattas")])
def test_fallback_keeps_the_confirmed_specialisation(tmp_path, language, expected):
    engine, _, _ = build(tmp_path, language, ["Vela is a regatta application. Anything else?"])
    save(engine, "O projeto Vela e uma aplicacao de gestao de regatas de vela.")
    result = engine.respond("What did I tell you about Vela?")
    assert expected in result and "?" not in result


@pytest.mark.parametrize("language,reply", [
    ("pt-PT", "O Vela ajuda a gerir regatas."),
    ("en-GB", "Vela is a regatta management application."),
])
def test_project_name_is_not_itself_a_regatta_specialisation(tmp_path, language, reply):
    engine, _, _ = build(tmp_path, language, [reply])
    save(engine, "O projeto Vela e uma aplicacao de gestao de regatas.")
    assert engine.respond("What did I tell you about Vela?") == reply


@pytest.mark.parametrize("fact,reply", [
    ("O projeto Vela e uma aplicacao de gestao de regatas.", "Vela manages sailing regattas."),
    ("O projeto Vela e uma aplicacao de gestao de regatas de vela.", "Vela manages rowing regattas."),
])
def test_specialisation_still_needs_matching_evidence(tmp_path, fact, reply):
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, fact)
    result = engine.respond("What did I tell you about Vela?")
    assert result != reply and "rowing" not in result
    if "de vela" not in fact:
        assert "sailing" not in result


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("name", ["Maria Joana da Silva", "Ana-Maria d'\u00c1vila", "Jo\u00e3o Lu\u00eds de Sousa e Silva"])
def test_full_responsible_name_survives_fallback(tmp_path, language, name):
    engine, local, _ = build(tmp_path, language, ["Palco is a portal for event registrations."])
    save(engine, f"O projeto Palco e um portal de inscricoes em eventos. A responsavel e {name}.")
    result = engine.respond("What did I tell you about Palco?")
    assert name in result and len(local.calls) == 1
    assert "source=" not in result and "confidence" not in result


def test_english_source_full_name_with_apostrophe_is_not_truncated(tmp_path):
    engine, _, _ = build(tmp_path, replies=["Palco is a portal for event registrations."])
    save(engine, "Project Palco is a portal for event registrations. The person responsible is Mary Jane O'Connor.")
    assert "Mary Jane O'Connor" in engine.respond("What did I tell you about Palco?")


@pytest.mark.parametrize("ending", [
    ". A validacao do projeto Palco ainda nao terminou.",
    " e a validacao do projeto Palco ainda nao terminou.",
    ", com M, nao Mariana.",
])
def test_full_name_extraction_stops_before_other_information(tmp_path, ending):
    name = "Maria Joana da Silva"
    engine, local, _ = build(tmp_path, replies=["I don't recall those details."])
    save(engine, "O projeto Palco e um portal de inscricoes em eventos. A responsavel e " + name + ending)
    result = engine.respond("What did I tell you about Palco?")
    assert name in result and "Mariana" not in result and "com M" not in result
    from assistant.project_recall_fidelity import build_contract
    contract = build_contract("Palco", [{"text": "A responsavel e " + name + ending}])
    assert next(f.value for f in contract.facts if f.kind == "responsible") == name
    assert len(local.calls) == 1


def test_another_full_name_with_the_same_first_name_is_not_accepted(tmp_path):
    bad = "Palco is a portal for event registrations, led by Maria Ana da Silva."
    engine, _, _ = build(tmp_path, replies=[bad])
    save(engine, "O projeto Palco e um portal de inscricoes em eventos. A responsavel e Maria Joana da Silva.")
    result = engine.respond("What did I tell you about Palco?")
    assert "Maria Joana da Silva" in result and "Maria Ana da Silva" not in result


def test_faithful_full_name_response_keeps_its_natural_wording(tmp_path):
    reply = "Palco is a portal for event registrations, led by Maria Joana da Silva."
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, "O projeto Palco e um portal de inscricoes em eventos. A responsavel e Maria Joana da Silva.")
    assert engine.respond("What did I tell you about Palco?") == reply


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("update", [
    "No projeto Pauta, corrige a responsavel: e Ines, nao Ana.",
    "No projeto Pauta, a responsavel era Ana, mas agora e Ines.",
    "For project Pauta, the person responsible was Ana, but now is Ines.",
    "For project Pauta, the person responsible is Ines, not Ana.",
])
def test_responsible_correction_replaces_old_name_before_composition(tmp_path, language, update):
    engine, local, cloud = build(tmp_path, language, ["Pauta is a portal for event registrations, led by Ana."])
    save(engine, "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana.")
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond("What did I tell you about Pauta?")
    assert "Ines" in result and "Ana" not in result
    import json
    content = local.calls[-1]["messages"][-1]["content"]
    payload, _ = json.JSONDecoder().raw_decode(content[content.index('{"project":'):])
    assert next(f["value"] for f in payload["protected_facts"] if f["kind"] == "responsible") == "Ines"
    assert len(local.calls) == 1 and cloud.calls == []


@pytest.mark.parametrize("reply", [
    "Pauta is a portal for event registrations, led by Ines. Ana is also responsible.",
    "Pauta is a portal for event registrations, led by Ana. Ines is involved too.",
])
def test_reply_cannot_satisfy_current_name_while_reviving_previous_one(tmp_path, reply):
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana.")
    engine.memory.append_pair("No Pauta, a responsavel e Ines.", "Understood.")
    result = engine.respond("What did I tell you about Pauta?")
    assert "Ines" in result and "Ana" not in result


def test_responsible_corrections_follow_user_order_not_stale_summary():
    from assistant.project_recall_fidelity import build_contract
    records = [
        {"source": "PERSONAL_MODEL", "text": "A responsavel e Ana."},
        {"source": "CONVERSATION_HISTORY", "turn_id": 8, "text": "A responsavel e Maria Joana da Silva."},
        {"source": "CONVERSATION_HISTORY", "turn_id": 3, "text": "A responsavel e Ines."},
        {"source": "PERSISTENT_MEMORY", "text": "A responsavel e Ana."},
    ]
    contract = build_contract("Pauta", records)
    assert next(f.value for f in contract.facts if f.kind == "responsible") == "Maria Joana da Silva"
    assert "Ana" not in contract.fallback("en-GB") and "Ines" not in contract.fallback("en-GB")


@pytest.mark.parametrize("update", [
    "No Pauta, talvez a responsavel seja Ines.",
    "For Pauta, maybe the person responsible is Ines.",
    "No Pauta, a responsavel e Ines?",
    "If the person responsible is Ines, what changes for Pauta?",
])
def test_tentative_responsible_is_not_promoted_to_current_fact(tmp_path, update):
    reply = "Pauta is a portal for event registrations, led by Ana."
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana.")
    engine.memory.append_pair(update, "Ines is responsible.")
    result = engine.respond("What did I tell you about Pauta?")
    assert "Ana" in result and "Ines" not in result


def test_responsible_correction_without_repeating_project_uses_immediate_context(tmp_path):
    engine, local, _ = build(tmp_path, replies=["Pauta is a portal for event registrations, led by Ana."])
    save(engine, "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana.")
    engine.memory.append_pair("No projeto Pauta, falta terminar a validacao.", "Understood.")
    update = "Corrige a responsavel: e Ines, nao Ana."
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond("What did I tell you about Pauta?")
    assert "Ines" in result and "Ana" not in result
    assert update in local.calls[-1]["messages"][-1]["content"]


def test_correct_current_responsible_reply_keeps_natural_wording(tmp_path):
    reply = "Pauta is a portal for event registrations, led by Ines."
    engine, _, _ = build(tmp_path, replies=[reply])
    save(engine, "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana.")
    engine.memory.append_pair("No Pauta, a responsavel e Ines.", "Understood.")
    assert engine.respond("What did I tell you about Pauta?") == reply


@pytest.mark.parametrize("names", [
    ["Ana", "Ines", "Ana"],
    ["Ana", "Ana Maria"],
    ["Maria Joana da Silva", "Maria Ana da Silva"],
])
def test_responsible_reversion_and_shared_name_parts_are_not_false_contradictions(names):
    from assistant.project_recall_fidelity import build_contract
    records = [{"source": "CONVERSATION_HISTORY", "turn_id": index,
                "text": "A responsavel e " + name + "."} for index, name in enumerate(names)]
    contract = build_contract("Pauta", records)
    reply = "The person responsible is " + names[-1] + "."
    assert contract.check(reply) == ()
    assert contract.resolve(reply, "en-GB") == (reply, "accepted_partial")


@pytest.mark.parametrize("language", ["pt-PT", "en-GB"])
@pytest.mark.parametrize("title", ["Sra.", "Sr.", "Dra.", "Dr.", "Prof.", "Profa.", "Eng.", "Enga.", "Mr.", "Mrs.", "Ms."])
def test_recall_does_not_return_a_prefix_cut_at_a_title(tmp_path, language, title):
    from assistant.project_recall_fidelity import build_contract
    raw = (f"Lembrei-me que o projeto Pauta e um portal de inscricoes em eventos. "
           f"A responsavel e a {title} Ines, nao a {title} Ana. Foi corrigida.")
    engine, local, cloud = build(tmp_path, language, [raw])
    fact = "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana."
    update = "No projeto Pauta, corrige a responsavel: e Ines, nao Ana."
    save(engine, fact)
    engine.memory.append_pair(update, "Understood.")
    result = engine.respond("What did I tell you about Pauta?")
    contract = build_contract("Pauta", [{"source": "PERSONAL_MODEL", "text": fact},
                                        {"source": "CONVERSATION_HISTORY", "text": update}])
    assert result == contract.fallback(language)
    assert "Ines" in result and "Ana" not in result and not result.endswith(title)
    assert len(local.calls) == 1 and cloud.calls == []


@pytest.mark.parametrize("language,raw", [
    ("pt-PT", "Lembrei-me que o projeto Pauta \u00e9 um portal de inscri\u00e7\u00f5es em eventos. A respons\u00e1vel \u00e9 a Sra. In\u00eas, n\u00e3o a Sra. Ana. Foi corrigida."),
    ("en-GB", "Pauta manages event registrations. The person responsible is Ms. Ines, not Ms. Ana. This was corrected."),
])
def test_live_title_cut_uses_complete_grounded_fallback(language, raw):
    from assistant.project_recall_fidelity import build_contract
    contract = build_contract("Pauta", [
        {"source": "PERSONAL_MODEL", "text": "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ana."},
        {"source": "CONVERSATION_HISTORY", "text": "No projeto Pauta, corrige a responsavel: e Ines, nao Ana."},
    ])
    response, status = contract.resolve(raw, language)
    assert (response, status) == (contract.fallback(language), "fallback")
    assert "Ana" not in response


@pytest.mark.parametrize("language,safe", [
    ("pt-PT", "Pauta permite gerir inscri\u00e7\u00f5es em eventos. A respons\u00e1vel \u00e9 a Sra. Ines."),
    ("en-GB", "Pauta manages event registrations. The person responsible is Ms. Ines."),
])
def test_titles_in_complete_safe_sentences_keep_natural_wording(language, safe):
    from assistant.project_recall_fidelity import build_contract
    contract = build_contract("Pauta", [{"text": "O projeto Pauta e um portal de inscricoes em eventos. A responsavel e Ines."}])
    assert contract.resolve(safe, language) == (safe, "accepted")
    assert contract.resolve(safe + " What would you like to do next?", language) == (safe, "filtered")


def test_title_cannot_bridge_safe_fact_to_an_unsupported_number():
    from assistant.project_recall_fidelity import build_contract
    contract = build_contract("Caderno", [{"text": "O projeto Caderno e uma aplicacao de notas."}])
    raw = "Caderno is a notes application. The budget was approved by Dr. 9000 euros. It is confirmed."
    response, status = contract.resolve(raw, "en-GB")
    assert response == contract.fallback("en-GB") and status == "fallback"
    assert "9000" not in response and not response.endswith("Dr.")
