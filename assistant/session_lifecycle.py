"""Coordinate local session boundaries and carry forward meaningful summaries."""
from __future__ import annotations

from collections.abc import Callable

from assistant.personal_memory_commands import MemoryConsent
from assistant.presence_manager import PresenceState
from assistant.response_language import localize
from assistant.session_manager import SessionManager, SessionSummary


SESSION_IDLE_SECONDS = 2 * 60 * 60


def start_session(manager: SessionManager | None, *, active: bool) -> None:
    if manager is not None and active:
        manager.start_session()


def prepare_turn(
    manager: SessionManager | None,
    observer: object,
    *,
    active: bool,
    reset_continuity: Callable[[], None],
    remember_summary: Callable[[SessionSummary], None],
) -> bool:
    if manager is None:
        return False
    summary = manager.end_if_inactive(SESSION_IDLE_SECONDS, observer)
    if summary is not None:
        remember_summary(summary)
        reset_continuity()
    start_session(manager, active=active)
    return summary is not None


def close_session(
    manager: SessionManager | None,
    observer: object,
    reason: str,
    remember_summary: Callable[[SessionSummary], None],
) -> None:
    if manager is not None:
        summary = manager.end_session(observer, reason=reason)
        if summary is not None:
            remember_summary(summary)


def sync_presence(
    manager: SessionManager | None,
    observer: object,
    previous: PresenceState,
    current: PresenceState,
    remember_summary: Callable[[SessionSummary], None],
) -> None:
    if previous == current:
        return
    if current == PresenceState.ACTIVE_CONVERSATION:
        start_session(manager, active=True)
    elif current == PresenceState.OFFLINE:
        close_session(manager, observer, "modo OFFLINE", remember_summary)


def session_summary_has_content(summary) -> bool:
    """Whether a session summary is worth a long-term memory: at least one of
    tasks changed, tools or decisions (scripts/cleanup_session_summaries.py
    applies the same rule to stored memories). files_touched does not count:
    it is the Context Observer's recently modified project files, not what
    the session did."""
    return any(
        str(getattr(summary, name, "") or "").strip()
        for name in ("tasks_changed", "tools_used", "decisions_taken")
    )


def remember_session_summary(memory, summary) -> None:
    # KNOWN_ISSUES §5: sessions without content flooded long-term memory;
    # the summary is still kept in session_manager.sqlite.
    if not session_summary_has_content(summary):
        return
    remember_context_summary = getattr(memory, "remember_context_summary", None)
    if remember_context_summary is not None:
        content = (
            "Resumo de sessao: "
            f"projeto={summary.main_project or 'desconhecido'}; "
            f"atividade={summary.main_activity or 'sem atividade principal'}; "
            f"factos={summary.summary}; "
            f"ficheiros={summary.files_touched or 'sem ficheiros registados'}; "
            f"tarefas={summary.tasks_changed or 'sem tarefas alteradas'}; "
            f"ferramentas={summary.tools_used or 'sem ferramentas registadas'}; "
            f"decisoes={summary.decisions_taken or 'sem decisoes registadas'}; "
            f"proximo_passo={summary.next_suggested_step or 'sem inferencia'}."
        )
        remember_context_summary(content, project=summary.main_project)


def clear_conversation(engine) -> None:
    engine.memory.clear()
    engine._reset_transient_context()
    engine._conversation_segment_start = 0
    engine._queue_ui_event("conversation_cleared", {})


def reset_transient_context(engine, *, preserve_curiosity: bool = False) -> None:
    getattr(engine.memory, "begin_current_conversation", lambda: None)()
    engine._work_session.memory_consent = MemoryConsent()
    engine._work_session.optional_questions_paused = False
    if not preserve_curiosity:
        engine._work_session.curiosity.clear()
    engine._active_operation_type = ""
    engine._active_operation_topic = ""
    engine._active_operation_id = ""
    engine._active_operation_ttl = 0
    engine._active_memory_topic = ""
    engine._active_memory_entity_id = None
    engine._active_memory_recall_ttl = 0
    engine._pending_writing_task = None
    engine._pending_user_intent = None
    engine._pending_document_task = None
    engine._active_document_context = None
    engine._active_task_context = None
    engine._paused_task_stack = []
    engine._work_session.prepared_output.clear()
    engine._work_session.last_export = ""
    engine._work_session.export_focus = None
    engine.active_contexts = []
    engine.last_context_debug = ""
    engine.last_cognitive_reasoning = None
    engine.last_cognitive_strategy = None


def change_topic(engine, debug_print) -> str:
    engine._reset_transient_context(preserve_curiosity=True)
    engine._conversation_segment_start = 0
    debug_print("ECHO_DEBUG_UI", "topic_shift_detected=True")
    engine._queue_ui_event("topic_changed", {})
    return localize("conversation.new_topic", engine.response_language)


def reset_session_continuity(engine) -> None:
    getattr(engine.memory, "begin_current_conversation", lambda: None)()
    engine._conversation_segment_start = 0
    engine._work_session.optional_questions_paused = False
    engine._work_session.curiosity.clear()
