"""In-process connection between the Echo OS channel and the current engine."""
import json
from threading import Lock
from typing import Callable, Protocol

from assistant.core.contracts import ContractError, IncomingMessage, PrivacyClass
from assistant.core.contracts.turns import TurnProgress, TurnResult, WorkspaceCapacityReport
from assistant.model_warmup import ModelWarmup, unload_ollama_in_background
from assistant.turn_input import TurnInput


_STRING_METADATA = ("session_id", "capture_id", "capture_mode", "stt_model")
_ACOUSTIC_METADATA = ("avg_logprob", "no_speech_probability", "compression_ratio")
_UI_TELEMETRY_FIELDS = (
    "selected_path", "response_source", "configured_model_mode", "configured_model_mode_source",
    "execution_path", "execution_provider", "execution_model", "model", "provider",
    "model_routing_mode", "model_routing_mode_source", "model_routing_provider", "model_routing_model",
    "model_routing_reason_code", "model_routing_paid_call", "model_routing_fallback_reason",
    "llm_calls", "input_tokens", "output_tokens", "estimated_cost_usd", "provider_error_type",
    "configuration_error", "semantic_extraction_calls", "semantic_extraction_status",
    "semantic_candidates_before_validation", "semantic_candidates_after_validation",
    "semantic_extraction_failure_reason", "semantic_extraction_batches", "semantic_extraction_latency_ms",
    "semantic_extraction_sources_used", "request_cancelled",
)


def _ui_telemetry(telemetry: dict) -> dict:
    summary = {key: telemetry[key] for key in _UI_TELEMETRY_FIELDS if key in telemetry}
    summary["llm_call_details"] = [
        {"component": call.get("component")} for call in telemetry.get("llm_call_details") or ()
        if isinstance(call, dict)
    ]
    summary["llm_call_sources"] = list(telemetry.get("llm_call_sources") or ())
    summary["llm_call_tokens"] = [
        {"latency_ms": call.get("latency_ms")} for call in telemetry.get("llm_call_tokens") or ()
        if isinstance(call, dict)
    ]
    return summary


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


class CoreTurnClient(Protocol):
    """Operations Echo OS can request from its Core connection."""

    def attach_client(self) -> None: ...

    def detach_client(self) -> bool: ...

    def release_conversation_model(self) -> None: ...

    def run_turn(
        self, message: IncomingMessage, *, on_progress: Callable[[TurnProgress], None] | None = None,
    ) -> TurnResult: ...

    def cancel_turn(self) -> bool: ...

    def get_response_language(self) -> str: ...

    def clear_conversation(self) -> list[str]: ...

    def report_workspace_capacity(self, report: WorkspaceCapacityReport) -> None: ...


class _TurnEngine(Protocol):
    response_language: str
    llm: object

    def respond(self, user_message: TurnInput) -> str: ...

    def get_last_turn_telemetry(self) -> dict: ...

    def consume_ui_events(self) -> list[str]: ...

    def cancel_current_request(self) -> bool: ...

    def clear_conversation(self) -> None: ...

    def close_session(self) -> None: ...

    def set_progress_listener(self, listener: Callable[[str], None] | None) -> None: ...

    def report_workspace_capacity(self, payload: dict) -> None: ...


class LocalCoreTurns:
    def __init__(self, engine: _TurnEngine):
        self._engine = engine
        self._capacity_lock = Lock()
        self._pending_capacity: WorkspaceCapacityReport | None = None
        self._session_closed = False
        self._conversation_warmup: ModelWarmup | None = None

    def attach_client(self) -> None:
        self.warm_conversation_model()

    def detach_client(self) -> bool:
        """Finalize the session owned by this in-process connection."""
        return self.close_session()

    def warm_conversation_model(self) -> None:
        if self._conversation_warmup is None:
            self._conversation_warmup = ModelWarmup(llm=self._engine.llm)
        self._conversation_warmup.start_ollama()

    def release_conversation_model(self) -> None:
        warmup = self._conversation_warmup
        if warmup is not None and not warmup.cancelled:
            warmup.cancel()
            unload_ollama_in_background(warmup.provider)

    def close_session(self) -> bool:
        if not self._session_closed:
            self._engine.close_session()
            self._session_closed = True
        return self._session_closed

    def report_workspace_capacity(self, report: WorkspaceCapacityReport) -> None:
        with self._capacity_lock:
            self._pending_capacity = report

    def _apply_pending_capacity(self) -> None:
        with self._capacity_lock:
            report = self._pending_capacity
            self._pending_capacity = None
        if report is not None:
            self._engine.report_workspace_capacity({
                "pressure": report.pressure,
                "visible_object_count": report.visible_object_count,
                "major_surface_count": report.major_surface_count,
                "overflow_risk": report.overflow_risk,
            })

    def cancel_turn(self) -> bool:
        return self._engine.cancel_current_request()

    def get_response_language(self) -> str:
        return self._engine.response_language

    def clear_conversation(self) -> list[str]:
        self._engine.clear_conversation()
        return self._engine.consume_ui_events()

    def run_turn(self, message: IncomingMessage, *, on_progress: Callable[[TurnProgress], None] | None = None) -> TurnResult:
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
        self._apply_pending_capacity()
        if on_progress is not None:
            self._engine.set_progress_listener(
                lambda event: on_progress(TurnProgress(message_id=message.id, event=event))
            )
        try:
            text = self._engine.respond(turn)
        finally:
            if on_progress is not None:
                self._engine.set_progress_listener(None)
        telemetry = self._engine.get_last_turn_telemetry()
        return TurnResult(message_id=message.id, text=text, response_language=self._engine.response_language,
                          selected_path=telemetry["selected_path"],
                          ui_events=tuple(map(json.loads, self._engine.consume_ui_events())),
                          telemetry=_ui_telemetry(telemetry))
