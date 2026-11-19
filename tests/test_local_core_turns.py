from dataclasses import replace

import pytest

from assistant.conversation import SemanticObject, register_object
from assistant.core.contracts import ContractError, IncomingMessage, PrivacyClass
from assistant.core.contracts.turns import TurnResult
from assistant.core.local_turns import LocalCoreTurns, incoming_echo_os_turn
from assistant.turn_input import TurnInput
from tests.test_automatic_routing_regressions import make_engine


@pytest.mark.parametrize("source", ["typed", "voice"])
@pytest.mark.parametrize("text", ["Olá.", "Ok, minimiza esta tarefa."])
def test_echo_os_turn_contract_preserves_engine_behaviour(tmp_path, monkeypatch, source, text):
    direct, *_ = make_engine(tmp_path / "direct", mode="local")
    bridged, *_ = make_engine(tmp_path / "bridged", mode="local")
    for engine in (direct, bridged):
        engine._set_response_language("en-GB")
        if text.startswith("Ok"):
            register_object(engine._work_session, SemanticObject(
                id="draft", kind="writing_task", title="Email draft", state="active",
            ))
    voice_fields = {
        "capture_id": "capture-1", "capture_mode": "active", "stt_model": "test-stt",
        "avg_logprob": -0.2, "no_speech_probability": 0.03, "compression_ratio": 1.2,
    } if source == "voice" else {}
    turn = TurnInput(text, source=source, session_id="session-1", **voice_fields)
    inputs = []
    respond = bridged.respond

    def record_input(value):
        inputs.append(value)
        return respond(value)

    monkeypatch.setattr(bridged, "respond", record_input)
    message = incoming_echo_os_turn(turn, sender_id="local-user")
    expected = direct.respond(turn)
    result = LocalCoreTurns(bridged).run_turn(IncomingMessage.from_json(message.to_json()))

    assert inputs == [turn]
    assert message.privacy_class is PrivacyClass.PERSONAL
    assert message.metadata == {"modality": source, "session_id": "session-1", **voice_fields}
    assert TurnResult.from_json(result.to_json()) == result
    assert result.message_id == turn.message_id
    assert result.text == expected
    assert result.response_language == "en-GB"
    assert result.selected_path == direct.get_last_turn_telemetry()["selected_path"]
    if text.startswith("Ok"):
        assert result.selected_path == "ATTENTION_COMMAND"
        assert bridged._work_session.attention.object_states == direct._work_session.attention.object_states
        assert bridged._work_session.attention.object_states["draft"] == "minimized"


@pytest.mark.parametrize("changes", [
    {"source_channel": "telegram"},
    {"privacy_class": PrivacyClass.RESTRICTED},
    {"metadata": {"modality": "typed", "avg_logprob": -0.5}},
    {"metadata": {"modality": "voice", "no_speech_probability": "unknown"}},
    {"metadata": {"modality": {"unexpected": "shape"}}},
])
def test_local_core_rejects_inputs_that_cannot_be_dispatched(changes):
    message = incoming_echo_os_turn(TurnInput.typed("Olá"), sender_id="local-user")
    with pytest.raises(ContractError):
        LocalCoreTurns(None).run_turn(replace(message, **changes))


def test_blank_voice_capture_is_not_a_core_message():
    with pytest.raises(ContractError):
        incoming_echo_os_turn(TurnInput("", source="voice"), sender_id="local-user")
