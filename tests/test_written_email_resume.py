import json

import pytest

from assistant.attention import MINIMIZED, set_attention
from assistant.conversation import SemanticObject, register_object
from tests.test_automatic_routing_regressions import make_engine


@pytest.mark.parametrize("command,expected_level,expected_reply", [
    ("Quero que voltes à task do email para a Joana.", "focus", "The email draft is still here."),
    ("Quero que voltes à task do email para a Ana.", MINIMIZED, "Which draft would you like to use?"),
    ("Voltou a email.", MINIMIZED, "Did you mean the email draft?"),
])
def test_spoken_resume_uses_the_referenced_draft(tmp_path, command, expected_level, expected_reply):
    engine, _, local, _ = make_engine(tmp_path, mode="local")
    engine._set_response_language("en-GB")
    card = register_object(engine._work_session, SemanticObject(
        id="draft", kind="writing_task", title="Email to Joana",
        payload={"task_type": "compose_email", "recipient": "Joana",
                 "draft_content": "Subject: Thanks\n\nDear Joana,\n\nThank you."}, state="active",
    ))
    set_attention(engine._work_session, card.id, MINIMIZED)

    reply = engine.respond(command)

    assert engine._work_session.attention.object_states[card.id] == expected_level
    assert reply.startswith(expected_reply)
    assert not local.calls
    events = list(map(json.loads, engine.consume_ui_events()))
    if expected_level == "focus":
        assert any(event["type"] == "attention_changed" and event["focus_object_id"] == card.id
                   for event in events)
    else:
        assert not any(event["type"] == "attention_changed" for event in events)
