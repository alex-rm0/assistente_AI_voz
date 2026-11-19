import json

import pytest

from assistant.conversation import SemanticObject, register_object
from tests.test_automatic_routing_regressions import make_engine


@pytest.mark.parametrize("command", [
    "Agora abre o outro email que escrevemos que está num ficheiro também no workspace.",
    "Agora quero que troques e abras o mail regarding the meeting.",
])
def test_open_other_saved_email_loads_the_requested_file(tmp_path, command):
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine._set_response_language("en-GB")
    current_name = "email_to_joana_query_regarding_document.txt"
    meeting_name = "email_to_joana_re_meeting_today.txt"
    register_object(engine._work_session, SemanticObject(
        id="writing-email-draft", kind="writing_task", title="Email to Joana",
        payload={"task_type": "compose_email", "saved_file": f"workspace/{current_name}"}, state="active",
    ))
    (engine.workspace_path / current_name).write_text("Subject: Document", encoding="utf-8")
    (engine.workspace_path / meeting_name).write_text("Subject: Meeting\n\nThe meeting starts at nine.", encoding="utf-8")

    response = engine.respond(command)

    assert "The meeting starts at nine." in response
    assert engine._active_document_context.resolved_file == meeting_name
    assert not local.calls
    events = map(json.loads, engine.consume_ui_events())
    assert any(event["type"] == "document_loaded" and event["file_name"] == meeting_name for event in events)


def test_open_saved_email_with_ambiguous_subject_asks_which_file(tmp_path):
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine._set_response_language("en-GB")
    for name in ("email_to_joana_re_meeting.txt", "email_to_ana_re_meeting.txt"):
        (engine.workspace_path / name).write_text("Subject: Meeting", encoding="utf-8")

    response = engine.respond("Abre o mail regarding the meeting.")

    assert response.startswith("Which file should I open?")
    assert "email_to_joana_re_meeting.txt" in response
    assert "email_to_ana_re_meeting.txt" in response
    assert engine._active_document_context is None
    assert not local.calls
