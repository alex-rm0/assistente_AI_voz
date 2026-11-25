"""Coordinate the Presence decisions that shape a conversation turn."""

from assistant.conversation_guidance import question_discipline_guidance
from assistant.presence_decision import (
    REASON_VAGUE_ACTION_REFERENCE,
    PersonalCandidate,
    PreferredAddress,
    vague_action_kind,
)
from assistant.response_language import localize


def record_shadow_decision(engine, user_message: str, decide) -> None:
    """Phase 8.0 (sections 4/18) + Phase 8.0.1 (section 4): SHADOW MODE
    ONLY. Called from _finalize_response strictly after final_response
    is already settled -- this method only reads state and writes
    diagnostic fields onto engine._turn_trace; it must never touch
    final_response, final_response_source, engine._active_task_context,
    or any other response/routing/memory state. Wrapped defensively so
    a bug here can never break a real turn (shadow-safety invariant,
    section 24).

    Phase 8.0.1 section 4 audit: does the task model distinguish
    REQUIRED vs OPTIONAL missing information? No separate distinction
    exists, and none is needed -- `_missing_compose_email_fields`
    (recipient/purpose/topic) and `_missing_generic_activity_fields`
    (travel_style/criteria/materials/scope/artifact_type) both already
    return ONLY fields that block progress; nothing "nice to have" is
    ever added to ctx.missing_information (see e.g. the "course is
    nice-to-have context, not blocking" comment on
    _missing_compose_email_fields, which deliberately never tracks
    that field at all). So `bool(task.missing_information)` below is
    already the conservative, required-only signal section 4 asks for.
    """
    if engine._turn_trace is None:
        return
    try:
        task = engine._active_task_context
        active_task_present = task is not None
        active_task_unresolved = bool(task is not None and task.missing_information)
        active_task_dense = bool(task is not None and task.status in {"working", "reviewing"})
        task_recently_completed = bool(task is not None and task.status == "completed")
        is_restart = bool(engine._turn_trace.get("is_restart"))

        def _record_field(record, name, default):
            value = getattr(record, name, None)
            if value is None and isinstance(record, dict):
                value = record.get(name, default)
            return value if value is not None else default

        personal_candidates: list[PersonalCandidate] = []
        searcher = getattr(engine.long_term_memory, "search", None)
        if callable(searcher):
            for record in searcher(user_message, limit=2) or []:
                personal_candidates.append(
                    PersonalCandidate(
                        id=str(_record_field(record, "id", "")),
                        category=str(_record_field(record, "category", "")),
                        score=float(_record_field(record, "score", 0.0) or 0.0),
                    )
                )

        # Shadow-only placeholder preference (section 11's "name or none
        # only" for pt-PT relies on `name` being set here, or "name"
        # address_mode could never be exercised/observed at all).
        preferred_address = PreferredAddress(name="Alexandre", honorific_by_language={"en-GB": "Sir"})

        decision = decide(
            user_message=user_message,
            response_language=engine.response_language,
            active_task_present=active_task_present,
            active_task_unresolved=active_task_unresolved,
            active_task_dense=active_task_dense,
            is_restart=is_restart,
            personal_candidates=personal_candidates,
            preferred_address=preferred_address,
            turns_since_address=engine._presence_turns_since_address,
            task_recently_completed=task_recently_completed,
        )

        if decision.address_mode != "none":
            engine._presence_turns_since_address = 0
        else:
            engine._presence_turns_since_address += 1

        engine._turn_trace["presence_continuity"] = decision.continuity
        engine._turn_trace["presence_initiative"] = decision.initiative
        engine._turn_trace["presence_question_needed"] = decision.question_needed
        engine._turn_trace["presence_tone"] = decision.tone
        engine._turn_trace["presence_address_mode"] = decision.address_mode
        engine._turn_trace["presence_personal_candidates_count"] = decision.personal_candidates_count
        engine._turn_trace["presence_personal_selected_count"] = decision.personal_selected_count
        engine._turn_trace["presence_confidence"] = decision.confidence
        engine._turn_trace["presence_reason_codes"] = list(decision.reason_codes)
        print(
            "[PRESENCE]\n"
            f"continuity={decision.continuity}\n"
            f"initiative={decision.initiative}\n"
            f"question_needed={'true' if decision.question_needed else 'false'}\n"
            f"tone={decision.tone}\n"
            f"address_mode={decision.address_mode}\n"
            f"personal_candidates={decision.personal_candidates_count}\n"
            f"personal_selected={decision.personal_selected_count}\n"
            f"confidence={decision.confidence:.2f}\n"
            f"reason_codes={','.join(decision.reason_codes)}"
        )
    except Exception as exc:  # pragma: no cover - shadow diagnostics must never break a turn
        engine._turn_trace.setdefault("presence_shadow_error", str(exc))


def clarify_vague_action(engine, user_message: str, decide) -> str | None:
    """A vague action request with nothing to refer to ("Marca isso",
    "Send it") gets a fixed, localized question instead of the composer,
    which asked generic questions or claimed to have done the action.
    Decided by the Presence (VAGUE_ACTION_REFERENCE), which only does
    so when there is no active task to refer to. Fail-closed like the
    rest of the Presence: any error leaves the turn to the usual paths."""
    task = engine._active_task_context
    try:
        decision = decide(
            user_message=user_message,
            response_language=engine.response_language,
            active_task_present=task is not None,
            active_task_unresolved=bool(task is not None and task.missing_information),
            active_task_dense=bool(task is not None and task.status in {"working", "reviewing"}),
            is_restart=False,
        )
    except Exception:
        return None
    if REASON_VAGUE_ACTION_REFERENCE not in decision.reason_codes:
        return None
    kind = vague_action_kind(user_message) or "other"
    return localize(f"clarify.vague_action.{kind}", engine.response_language)


def question_discipline_instruction(engine, user_message: str, source: str, decide, *, enabled: bool) -> str:
    """Phase 8.1 (sections 3/5/10/11): the FIRST activated Presence
    behavior. A bounded PRE-composition PresenceDecision -- reuses the
    exact same pure compute_presence_decision() the post-response
    shadow computation already calls (no duplicated logic, no LLM
    call); the only thing this does with the result is decide whether
    to hand the composer a compact "don't add an optional follow-up"
    instruction. It never touches final_response text directly (section
    2) and never overrides a deterministic/task-required question,
    since it is only ever called from conversational composer paths
    that have already been confirmed to have discretion (section 4).

    Fail-closed (section 10): any error, or the feature flag being
    off, returns "" (no instruction) -- i.e. exactly today's
    pre-Phase-8.1 behavior, never a blocked or altered response."""
    if not enabled:
        _log_presence_active(source, question_needed=None, applied=False, reason="feature_disabled")
        return ""
    try:
        task = engine._active_task_context
        active_task_present = task is not None
        active_task_unresolved = bool(task is not None and task.missing_information)
        active_task_dense = bool(task is not None and task.status in {"working", "reviewing"})
        is_restart = bool(engine._turn_trace.get("is_restart")) if engine._turn_trace is not None else False
        decision = decide(
            user_message=user_message,
            response_language=engine.response_language,
            active_task_present=active_task_present,
            active_task_unresolved=active_task_unresolved,
            active_task_dense=active_task_dense,
            is_restart=is_restart,
        )
    except Exception as exc:
        if engine._turn_trace is not None:
            engine._turn_trace.setdefault("presence_activation_error", str(exc))
        _log_presence_active(source, question_needed=None, applied=False, reason="presence_activation_error")
        return ""

    if engine._turn_trace is not None:
        engine._turn_trace["presence_question_discipline_applied"] = not decision.question_needed
    if decision.question_needed:
        _log_presence_active(source, question_needed=True, applied=False, reason="deterministic_required_question")
        return ""
    instruction, sources, optional_allowed = question_discipline_guidance(engine, user_message)
    if engine._turn_trace is not None:
        engine._turn_trace["presence_question_discipline_applied"] = not optional_allowed
        engine._turn_trace["presence_optional_question_allowed"] = optional_allowed
        engine._turn_trace["conversation_evidence_sources"] = sources
    _log_presence_active(source, question_needed=False, applied=True,
                              reason="contextual_curiosity" if optional_allowed else "")
    return instruction


def _log_presence_active(source: str, *, question_needed: bool | None, applied: bool, reason: str) -> None:
    lines = ["[PRESENCE_ACTIVE]", "feature=question_discipline"]
    if question_needed is not None:
        lines.append(f"question_needed={'true' if question_needed else 'false'}")
    lines.append(f"applied={'true' if applied else 'false'}")
    if not applied and reason:
        lines.append(f"reason={reason}")
    lines.append(f"source={source}")
    print("\n".join(lines))
