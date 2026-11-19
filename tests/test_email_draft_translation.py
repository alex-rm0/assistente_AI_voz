import json

import pytest

from assistant.conversation import SemanticObject, register_object
from tests.test_automatic_routing_regressions import make_engine


@pytest.mark.parametrize("command,model_output", [
    ("Consegues traduzir para português?", "valid"),
    ("Quero apenas que passes a linguagem do mail de inglês para português.", "valid"),
    ("Consegues traduzir o email para português?", "preamble"),
    ("Consegues traduzir o email para português?", "original"),
    ("Consegues traduzir o email para português?", "wrong_signature"),
    ("Consegues traduzir o email para português?", "singular_for_two"),
])
def test_translation_updates_the_draft_only_after_valid_output(tmp_path, command, model_output):
    original = "Subject: Document\n\nDear Joana,\n\nDid you read the document?\n\nBest regards,\nAlexandre"
    translated = "Assunto: Documento\n\nOlá, Joana,\n\nJá leste o documento?\n\nCumprimentos,\nAlexandre"
    valid = model_output in {"valid", "preamble"}
    recipient = "Joana"
    if model_output == "singular_for_two":
        recipient = "Joana e Catarina"
        original = original.replace("Dear Joana", "Dear Joana and Catarina")
        translated = translated.replace("Olá, Joana", "Olá, Joana e Catarina")
    responses = {"valid": translated, "original": original,
                 "preamble": "Aqui está a tradução:\n\n" + translated,
                 "singular_for_two": translated,
                 "wrong_signature": translated.replace("Alexandre", "Tu")}
    engine, _, local, _ = make_engine(tmp_path, mode="local",
                                      ollama_replies=[responses[model_output]])
    engine._set_response_language("en-GB")
    card = register_object(engine._work_session, SemanticObject(
        id="writing-email-draft", kind="writing_task", title="Email to Joana",
        payload={"task_type": "compose_email", "recipient": recipient, "draft_content": original,
                 "draft_revision": 1, "status": "draft_ready"}, state="active",
    ))
    engine.memory.append_pair("Podes escrever o email?", original)

    response = engine.respond(command)

    assert response == ("I've translated the draft into Portuguese." if valid else
                        "I couldn't reliably translate that draft.")
    assert engine.response_language == "en-GB"
    assert len(local.calls) == 1
    assert card.payload["draft_content"] == (translated if valid else original)
    assert card.payload["draft_revision"] == (2 if valid else 1)
    events = list(map(json.loads, engine.consume_ui_events()))
    if valid:
        assert any(event.get("payload", {}).get("draft_content") == translated for event in events)
        engine.respond("Guarda o rascunho num ficheiro.")
        assert next(engine.workspace_path.glob("*.txt")).read_text(encoding="utf-8").strip() == translated
    else:
        assert not any(event.get("payload", {}).get("draft_revision") == 2 for event in events)


def test_confirmed_first_draft_uses_requested_artifact_language(tmp_path):
    portuguese = "Assunto: Documento\n\nOlá, Joana,\n\nJá leste o documento?\n\nCumprimentos,"
    engine, _, local, _ = make_engine(tmp_path, mode="local", ollama_replies=[portuguese])
    engine._set_response_language("en-GB")
    for message in ("Preciso escrever o mail que vocês me ajudar.", "Joana",
                    "Queria perguntar se já viu o documento que partilhei."):
        engine.respond(message)
    assert not local.calls

    response = engine.respond("Sim, consegues escrever em português, não precisas de ler.")

    assert response == "The draft is ready."
    draft = next(obj for obj in engine._work_session.objects.values() if obj.kind == "writing_task")
    assert draft.payload["draft_content"] == portuguese
    assert "Responde em português de Portugal" in local.calls[-1]["messages"][0]["content"]
    assert engine.response_language == "en-GB"
