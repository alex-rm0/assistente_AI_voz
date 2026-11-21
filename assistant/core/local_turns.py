"""In-process connection between the Echo OS channel and the current engine."""
import json
from typing import Protocol

from assistant.core.contracts import ContractError, IncomingMessage, PrivacyClass
from assistant.core.contracts.turns import TurnResult
from assistant.turn_input import TurnInput


_STRING_METADATA = ("session_id", "capture_id", "capture_mode", "stt_model")
_ACOUSTIC_METADATA = ("avg_logprob", "no_speech_probability", "compression_ratio")


def incoming_echo_os_turn(turn: TurnInput, *, sender_id: str) -> IncomingMessage:
    if turn.source_channel != "echo_os":
        raise ContractError("source_channel: expected echo_os")
    metadata = {"modality": turn.source}
    for name in (*_STRING_METADATA, *_ACOUSTIC_METADATA):
        value = getattr(turn, name)
        if value is not None:
            metadata[name] = value
    return IncomingMessage(id=turn.message_id, source_channel=turn.source_channel, sender_id=sender_id,
                           text=turn.text, received_at=turn.received_at,
                           privacy_class=PrivacyClass.PERSONAL, metadata=metadata)


class _TurnEngine(Protocol):
    response_language: str

    def respond(self, user_message: TurnInput) -> str: ...

    def get_last_turn_telemetry(self) -> dict: ...

    def consume_ui_events(self) -> list[str]: ...

    def cancel_current_request(self) -> bool: ...

    def clear_conversation(self) -> None: ...


class LocalCoreTurns:
    def __init__(self, engine: _TurnEngine):
        self._engine = engine

    def cancel_turn(self) -> bool:
        return self._engine.cancel_current_request()

    def clear_conversation(self) -> list[str]:
        self._engine.clear_conversation()
        return self._engine.consume_ui_events()

    def run_turn(self, message: IncomingMessage) -> TurnResult:
        metadata = message.metadata
        if message.source_channel != "echo_os" or message.privacy_class is not PrivacyClass.PERSONAL:
            raise ContractError("Only PERSONAL Echo OS messages can use this adapter")
        if message.attachments:
            raise ContractError("This turn adapter accepts text only")
        modality = metadata.get("modality")
        if not isinstance(modality, str) or modality not in {"typed", "voice"}:
            raise ContractError("metadata.modality: expected typed or voice")
        fields = {}
        for name in _STRING_METADATA:
            if name in metadata:
                if not isinstance(metadata[name], str):
                    raise ContractError(f"metadata.{name}: expected text")
                fields[name] = metadata[name]
        for name in _ACOUSTIC_METADATA:
            if name in metadata:
                if type(metadata[name]) not in (int, float):
                    raise ContractError(f"metadata.{name}: expected a number")
                fields[name] = metadata[name]
        try:
            turn = TurnInput(
                text=message.text, source=modality,
                message_id=message.id, source_channel=message.source_channel,
                received_at=message.received_at.isoformat(), **fields,
            )
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
        text = self._engine.respond(turn)
        telemetry = self._engine.get_last_turn_telemetry()
        return TurnResult(message_id=message.id, text=text, response_language=self._engine.response_language,
                          selected_path=telemetry["selected_path"],
                          ui_events=tuple(map(json.loads, self._engine.consume_ui_events())))
