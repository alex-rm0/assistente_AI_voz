"""Coordinate turn completion, error handling, and trace setup."""

import os
import traceback

from assistant.model_provider import ProviderConfigurationError
from assistant.response_language import localize
from assistant.text_encoding import debug_text_encoding, has_mojibake_markers


def handle_unexpected_error(engine, user_message: str, exc: Exception) -> str:
    if isinstance(exc, ProviderConfigurationError):
        return engine._handle_provider_configuration_error(user_message, exc)
    print("[ECHO ERROR] stage=AssistantEngine.respond")
    print(f"[ECHO ERROR] type={type(exc).__name__}")
    print(f"[ECHO ERROR] message={exc}")
    print(f"[ECHO ERROR] user_message={user_message}")
    if _echo_debug_errors_enabled():
        traceback.print_exc()
    if engine._turn_trace is None:
        # Only reachable if the crash happened before _begin_turn_trace
        # ran this turn (e.g. inside session_manager bookkeeping) — start
        # one now so the eval/telemetry API still reports this turn's
        # exception instead of silently reusing the previous turn's data.
        engine._begin_turn_trace(user_message)
    if engine._turn_trace is not None:
        engine._turn_trace["exception_type"] = type(exc).__name__
        engine._turn_trace["exception_message"] = str(exc)
    fallback = "Desculpa, tive um problema técnico a processar isso. Podes repetir ou reformular a pergunta?"
    return engine._complete_turn(
        user_message,
        fallback,
        "INTERNAL_ERROR",
        remember=False,
        technical=True,
        selected_path="INTERNAL_ERROR",
    )


def handle_provider_configuration_error(engine, user_message: str, exc: ProviderConfigurationError) -> str:
    print("[ECHO PROVIDER ERROR]")
    print(f"provider={exc.provider}")
    print(f"provider_error_type={exc.provider_error_type}")
    print(f"message={exc}")
    if engine._turn_trace is None:
        engine._begin_turn_trace(user_message)
    if engine._turn_trace is not None:
        engine._turn_trace["exception_type"] = type(exc).__name__
        engine._turn_trace["exception_message"] = str(exc)
        engine._turn_trace["provider"] = exc.provider
        engine._turn_trace["provider_error_type"] = exc.provider_error_type
        engine._turn_trace["fallback_used"] = False
    return engine._complete_turn(
        user_message,
        str(exc),
        "PROVIDER_ERROR",
        remember=False,
        technical=True,
        selected_path="PROVIDER_ERROR",
    )


def complete_turn(
    engine,
    user_message: str,
    response: str,
    source: str,
    *,
    remember: bool = True,
    technical: bool = False,
    tool_confirmation: bool = False,
    selected_path: str | None = None,
    tools_used: tuple[str, ...] = (),
) -> str:
    final_response = engine._finalize_response(
        user_message=user_message,
        response=response,
        source=source,
        technical=technical,
        tool_confirmation=tool_confirmation,
        selected_path=selected_path,
        tools_used=tools_used,
    )
    if has_mojibake_markers(final_response):
        debug_text_encoding("assistant_engine_final_response", final_response)
    if not engine._last_response_blocked:
        # Semantic export ownership survives language changes and social turns;
        # an interrupted workflow must not reclaim another activity's output.
        path = selected_path or source
        if path == "DOCUMENT_TASK" and engine._active_document_context is not None:
            engine._work_session.export_focus = ("document", engine._active_document_context.resolved_file)
        elif path.startswith("TASK_") and path != "TASK_INTELLIGENCE" and engine._active_task_context is not None:
            engine._work_session.export_focus = ("task", engine._active_task_context.id)
        elif path == "WRITING_TASK" and engine._pending_writing_task is not None:
            engine._work_session.export_focus = ("writing", engine._pending_writing_task.active_artifact_id)
        elif path == "TEXT_SUMMARIZATION":
            engine._work_session.export_focus = ("summary", "current")
    if selected_path == "TEXT_SUMMARIZATION" and not engine._last_response_blocked:
        engine._work_session.prepared_output = {"content": final_response, "title": localize("artifact.summary", engine.response_language)}
    if remember:
        engine._remember_pair(user_message, final_response)
    engine._last_selected_path = selected_path or source
    engine._end_turn_trace(
        selected_path=selected_path or source,
        response_source=source,
        tools_used=tools_used,
        final_response=final_response,
    )
    return final_response


def begin_turn_trace(engine, user_message: str) -> None:
    engine._canonical_interpretation = None
    engine._routing_decision = None
    engine._turn_trace = {
        "user_message": user_message,
        "llm_start": engine._llm_chat_count(),
        "llm_sources_start": len(getattr(engine.llm, "chat_call_sources", ())),
        # Only flipped to True by _record_document_trace once a turn
        # reaches a normal exit path -- stays False if the turn instead
        # ends via _handle_unexpected_error (an uncaught exception).
        "request_finished_cleanly": False,
    }


def _echo_debug_errors_enabled() -> bool:
    return os.environ.get("ECHO_DEBUG_ERRORS", "").strip().lower() in {"1", "true", "yes", "on"}
