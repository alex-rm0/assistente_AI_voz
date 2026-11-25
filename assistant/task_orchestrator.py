"""Coordinate task turns, transitions, continuation, and execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from assistant.response_composer import ComposerRequest
from assistant.response_language import localize
from assistant.task_activity import (
    ActivityInterpretation,
    _TASK_CANCEL_PHRASES,
    _TASK_EXPLICIT_EXIT_PHRASES,
    _TASK_PAUSE_PHRASES,
    _TASK_RESUME_PHRASES,
    _detect_new_task_intent,
    _detect_task_control_action,
    _extract_generic_activity_fields,
    _interpret_activity,
)
from assistant.task_intelligence import (
    needs_task_reference_clarification,
    task_dialogue_response,
    task_option_titles,
    update_task_knowledge,
)
from assistant.task_state import pause_active_task, resume_task
from assistant.text_matching import contains_any_phrase
from assistant.writing_continuity import canonical_email_question as _compose_email_question, canonical_email_turn
from assistant.writing_tasks import (
    _TASK_GENERATION_MAX_ATTEMPTS,
    _compose_email_correction_prompt,
    _compose_email_task_prompt,
    _validate_task_generation,
)

if TYPE_CHECKING:
    from assistant.conversation import ActiveTaskContext


def try_active_task_turn(engine, user_message: str, normalized: str) -> str | None:
    ctx_before = engine._active_task_context
    had_active_task = ctx_before is not None and ctx_before.status not in ("completed", "cancelled", "paused")
    response = canonical_email_turn(ctx_before, user_message, engine.response_language) if had_active_task else None
    if response is not None and engine._turn_trace is not None:
        engine._turn_trace.update(active_task_id=ctx_before.id, task_continuation_detected=True,
                                active_task_continuation_evidence="canonical_email_control_or_query",
                                response_grounded=True, grounding_sources=["TRANSIENT_WORKFLOW"])
    if response is None:
        response = engine._process_task_turn(user_message, normalized)
    if engine._task_execution_requested:
        engine._task_execution_requested = False
        ctx = engine._active_task_context
        if ctx is not None:
            return engine._execute_active_task(ctx)
    # P0 routing authority: a live task no longer owns every
    # unclassified utterance. If no positive evidence was found, record
    # the rejection and let later routes handle the turn.
    if response is None and had_active_task and engine._turn_trace is not None:
        explicit_signal = contains_any_phrase(
            normalized, _TASK_EXPLICIT_EXIT_PHRASES + _TASK_CANCEL_PHRASES + _TASK_PAUSE_PHRASES
        )
        if not explicit_signal:
            engine._turn_trace["task_continuation_rejected"] = True
            engine._turn_trace["active_task_continuation_rejected_reason"] = "no_positive_task_evidence"
    return response


def process_task_turn(engine, raw_message: str, normalized_message: str) -> str | None:
    """Returns a response if this text meaningfully created/updated/
    resolved the active task; None means "not task-related, caller
    should fall back to its own normal handling" (never GENERAL_
    CONVERSATION by force -- an unrelated turn just isn't consumed)."""
    interpretation = _interpret_activity(raw_message, normalized_message, engine._active_task_context, engine._paused_task_stack)
    if interpretation.confidence:
        record_activity_interpretation(engine, interpretation)

    if interpretation.resumes_task:
        resumed = engine._resume_task_from_stack(interpretation)
        if resumed is not None:
            return engine._task_continuation_response(resumed)

    ctx = engine._active_task_context
    if ctx is not None and ctx.status not in ("completed", "cancelled"):
        if contains_any_phrase(normalized_message, _TASK_CANCEL_PHRASES):
            engine._active_task_context = None
            if engine._turn_trace is not None:
                engine._turn_trace["task_continuation_detected"] = True
                engine._turn_trace["active_task_status"] = "cancelled"
            return "Cancelei essa tarefa."
        if contains_any_phrase(normalized_message, _TASK_PAUSE_PHRASES):
            engine._pause_active_task()
            if engine._turn_trace is not None:
                engine._turn_trace["task_continuation_detected"] = True
                engine._turn_trace["active_task_status"] = "paused"
            return "Fica em pausa. Diz para continuarmos quando quiseres."
        if (
            interpretation.starts_task
            and interpretation.task_type
            and interpretation.task_type != ctx.task_type
            and not (ctx.task_type == "compose_email" and interpretation.task_type == "writing")
        ):
            capacity_response = engine._maybe_prepare_task_surface_capacity_action(raw_message)
            if capacity_response:
                return capacity_response
            previous_type = ctx.task_type
            engine._pause_active_task()
            new_ctx = engine._create_task_context(
                interpretation.task_type,
                activity_family=interpretation.activity_family,
                domain=interpretation.domain,
                artifact_type=interpretation.artifact_type,
                goal=interpretation.goal,
            )
            updated_fields = engine._extract_task_fields(new_ctx, raw_message, interpretation.remaining_content or normalized_message)
            materialized_options = engine._materialize_comparison_options_from_context(new_ctx, raw_message)
            if materialized_options and "options" not in updated_fields:
                updated_fields.append("options")
            knowledge_entries = update_task_knowledge(engine._work_session, new_ctx, raw_message, turn_id=engine._current_turn_reference())
            new_ctx.source_turns.append(raw_message)
            engine._active_task_context = new_ctx
            engine._touch_task(new_ctx)
            if engine._turn_trace is not None:
                engine._turn_trace["task_switched"] = True
                engine._turn_trace["task_paused"] = True
                engine._turn_trace["task_started"] = True
                engine._turn_trace["previous_active_task_type"] = previous_type
                engine._turn_trace["new_active_task_type"] = new_ctx.task_type
                engine._turn_trace["active_task_selected_path"] = "TASK_SWITCH"
                engine._turn_trace["task_continuation_detected"] = False
                engine._turn_trace["task_fields_updated"] = updated_fields
                engine._turn_trace["task_knowledge_updated_count"] = len(knowledge_entries)
                engine._turn_trace["task_context_source"] = "deterministic_activity"
                engine._turn_trace["task_turn_intent"] = "switch"
            return engine._task_continuation_response(new_ctx, raw_message, knowledge_entries)
        if contains_any_phrase(normalized_message, _TASK_EXPLICIT_EXIT_PHRASES):
            # Section 13: only an EXPLICIT signal ("já agora explica-me
            # X") lets a mention of the task's own topic fall through to
            # normal conversation/LLM for THIS turn -- the task itself
            # is left as-is (not cancelled), just not consumed here.
            return None
        if ctx.status == "paused":
            if contains_any_phrase(normalized_message, _TASK_RESUME_PHRASES):
                ctx.status = "ready" if not engine._missing_task_fields(ctx) else "collecting"
                engine._touch_task(ctx)
                if engine._turn_trace is not None:
                    engine._turn_trace["task_continuation_detected"] = True
                    engine._turn_trace["active_task_status"] = ctx.status
                return engine._task_continuation_response(ctx, raw_message, [])
            return None  # a paused task never silently swallows unrelated turns
        # Section 1/5: classify TASK_CONTROL ("podes escrever", "escreve",
        # a bare "podes"/"sim" confirming a just-asked pending offer)
        # BEFORE any data extraction runs -- otherwise a control phrase
        # with no other recognizable field falls into the topic
        # catch-all heuristic below and gets stored as if it were the
        # email's subject (the exact real bug: "Assunto: podes escrever").
        control_action = _detect_task_control_action(normalized_message, ctx)
        if control_action:
            if engine._turn_trace is not None:
                engine._turn_trace["task_turn_intent"] = "control"
                engine._turn_trace["task_control_action"] = control_action
                engine._turn_trace["active_task_continuation_evidence"] = "task_control_language"
                engine._turn_trace["task_continuation_rejected"] = False
                engine._turn_trace["active_task_continuation_rejected_reason"] = ""
            if control_action == "execute" and ctx.status in ("ready", "reviewing"):
                ctx.pending_action = ""
                engine._task_execution_requested = True
                return None
            # Not ready yet, or an unrecognized control action -- surface
            # what's still missing instead of silently doing nothing.
            return engine._task_continuation_response(ctx, raw_message, [])
        if interpretation.refines_task and interpretation.task_type and interpretation.task_type != ctx.task_type:
            previous_type = ctx.task_type
            specialize_task(engine, ctx, interpretation)
            if engine._turn_trace is not None:
                engine._turn_trace["task_specialized"] = True
                engine._turn_trace["previous_active_task_type"] = previous_type
                engine._turn_trace["new_active_task_type"] = ctx.task_type
        if ctx.task_type == "compose_email" and interpretation.task_type == "writing":
            if engine._turn_trace is not None:
                engine._turn_trace["task_continuation_detected"] = True
                engine._turn_trace["task_fields_updated"] = []
                engine._turn_trace["task_context_source"] = "deterministic_activity"
                engine._turn_trace["task_turn_intent"] = "continue"
            return engine._task_continuation_response(ctx, raw_message, [])
        if needs_task_reference_clarification(engine._work_session, ctx, raw_message):
            options = task_option_titles(engine._work_session, ctx)
            labels = " ou ".join(options[:3]) if options else "qual opção"
            if engine._turn_trace is not None:
                engine._turn_trace["task_continuation_detected"] = True
                engine._turn_trace["task_turn_intent"] = "clarify_reference"
                engine._turn_trace["active_task_continuation_evidence"] = "ambiguous_task_reference"
                engine._turn_trace["task_continuation_rejected"] = False
            return f"Quando dizes isso, estás a falar de {labels}?"
        same_task_start = bool(interpretation.starts_task and interpretation.task_type == ctx.task_type)
        allow_unclassified_note = bool(interpretation.continues_task or interpretation.refines_task or same_task_start)
        updated_fields = engine._extract_task_fields(
            ctx,
            raw_message,
            normalized_message,
            allow_unclassified_note=allow_unclassified_note,
        )
        if not updated_fields and (interpretation.continues_task or interpretation.refines_task or same_task_start):
            updated_fields = _extract_generic_activity_fields(
                ctx,
                raw_message,
                normalized_message,
                allow_unclassified_note=True,
            )
        if not updated_fields:
            if engine._turn_trace is not None:
                engine._turn_trace["active_task_continuation_evidence"] = ""
                engine._turn_trace["task_continuation_rejected"] = True
                engine._turn_trace["active_task_continuation_rejected_reason"] = "no_positive_task_evidence"
            return None
        knowledge_entries = update_task_knowledge(engine._work_session, ctx, raw_message, turn_id=engine._current_turn_reference())
        ctx.source_turns.append(raw_message)
        engine._touch_task(ctx)
        if engine._turn_trace is not None:
            engine._turn_trace["task_continuation_detected"] = True
            engine._turn_trace["active_task_continuation_evidence"] = (
                "activity_context_match" if allow_unclassified_note else "recognized_task_fields"
            )
            engine._turn_trace["task_continuation_rejected"] = False
            engine._turn_trace["active_task_continuation_rejected_reason"] = ""
            engine._turn_trace["task_fields_updated"] = updated_fields
            engine._turn_trace["task_knowledge_updated_count"] = len(knowledge_entries)
            engine._turn_trace["task_context_source"] = "deterministic"
            engine._turn_trace["task_turn_intent"] = "refine" if interpretation.refines_task else ("continue" if same_task_start else "data")
        return engine._task_continuation_response(ctx, raw_message, knowledge_entries)

    task_type = interpretation.task_type or _detect_new_task_intent(normalized_message)
    if not task_type:
        return None
    capacity_response = engine._maybe_prepare_task_surface_capacity_action(raw_message)
    if capacity_response:
        return capacity_response
    ctx = engine._create_task_context(
        task_type,
        activity_family=interpretation.activity_family,
        domain=interpretation.domain,
        artifact_type=interpretation.artifact_type,
        goal=interpretation.goal,
    )
    updated_fields = engine._extract_task_fields(ctx, raw_message, normalized_message)
    materialized_options = engine._materialize_comparison_options_from_context(ctx, raw_message)
    if materialized_options and "options" not in updated_fields:
        updated_fields.append("options")
    knowledge_entries = update_task_knowledge(engine._work_session, ctx, raw_message, turn_id=engine._current_turn_reference())
    ctx.source_turns.append(raw_message)
    engine._active_task_context = ctx
    if engine._turn_trace is not None:
        engine._turn_trace["task_continuation_detected"] = False
        engine._turn_trace["task_started"] = True
        engine._turn_trace["new_active_task_type"] = ctx.task_type
        if ctx.task_type != "compose_email":
            engine._turn_trace["active_task_selected_path"] = "TASK_START"
        engine._turn_trace["task_fields_updated"] = updated_fields
        engine._turn_trace["task_knowledge_updated_count"] = len(knowledge_entries)
        engine._turn_trace["task_context_source"] = "deterministic_activity" if interpretation.task_type else "deterministic"
        engine._turn_trace["task_turn_intent"] = "data"
    return engine._task_continuation_response(ctx, raw_message, knowledge_entries)


def record_activity_interpretation(engine, interpretation: ActivityInterpretation) -> None:
    if engine._turn_trace is None:
        return
    engine._turn_trace["activity_detected"] = True
    engine._turn_trace["activity_family"] = interpretation.activity_family
    engine._turn_trace["activity_domain"] = interpretation.domain
    engine._turn_trace["activity_artifact_type"] = interpretation.artifact_type
    engine._turn_trace["activity_confidence"] = interpretation.confidence
    engine._turn_trace["activity_reason"] = interpretation.reason
    engine._turn_trace["activity_remaining_content"] = interpretation.remaining_content
    engine._turn_trace["task_stack_depth"] = len(engine._paused_task_stack)


def pause_current_task(engine) -> None:
    if pause_active_task(engine._work_session, engine._touch_task) and engine._turn_trace is not None:
        engine._turn_trace["task_paused"] = True
        engine._turn_trace["task_stack_depth"] = len(engine._paused_task_stack)


def resume_task_from_stack(engine, interpretation: ActivityInterpretation, find_match) -> ActiveTaskContext | None:
    target_index = find_match(engine._paused_task_stack, interpretation)
    if target_index is None:
        return None
    current = engine._active_task_context
    previous_type = current.task_type if current is not None else ""
    resumed = engine._paused_task_stack[target_index]
    resume_task(engine._work_session, resumed, touch=engine._touch_task, missing_fields=engine._missing_task_fields)
    if engine._turn_trace is not None:
        engine._turn_trace["task_resumed"] = True
        engine._turn_trace["task_paused"] = bool(previous_type)
        engine._turn_trace["previous_active_task_type"] = previous_type
        engine._turn_trace["new_active_task_type"] = resumed.task_type
        if resumed.task_type != "compose_email":
            engine._turn_trace["active_task_selected_path"] = "TASK_RESUME"
        engine._turn_trace["task_continuation_detected"] = True
        engine._turn_trace["task_stack_depth"] = len(engine._paused_task_stack)
    return resumed


def specialize_task(engine, ctx: ActiveTaskContext, interpretation: ActivityInterpretation) -> None:
    ctx.task_type = interpretation.task_type or ctx.task_type
    if interpretation.activity_family != "unknown":
        ctx.activity_family = interpretation.activity_family
    if interpretation.domain != "unknown":
        ctx.domain = interpretation.domain
    if interpretation.artifact_type != "unknown":
        ctx.artifact_type = interpretation.artifact_type
    if interpretation.goal:
        ctx.goal = interpretation.goal
    engine._touch_task(ctx)


def task_continuation_response(engine, ctx: ActiveTaskContext, user_message: str = "", knowledge_delta: list | None = None) -> str:
    ctx.missing_information = engine._missing_task_fields(ctx)
    ctx.status = "ready" if not ctx.missing_information else "collecting"
    # _update_task_artifact_ui assigns ctx.active_artifact_id the FIRST
    # time it runs -- must happen before the telemetry read below, or
    # the very first turn that creates the artifact reports an empty
    # task_artifact_id (only "fixing itself" from the second turn on).
    engine._update_task_artifact_ui(ctx)
    if engine._turn_trace is not None:
        engine._turn_trace["active_task_id"] = ctx.id
        engine._turn_trace["active_task_type"] = ctx.task_type
        engine._turn_trace["active_task_status"] = ctx.status
        engine._turn_trace["task_known_fields"] = {**ctx.entities, **ctx.parameters}
        engine._turn_trace["task_missing_fields"] = list(ctx.missing_information)
        engine._turn_trace["task_artifact_id"] = ctx.active_artifact_id
    if ctx.task_type == "compose_email":
        return _compose_email_question(ctx, engine.response_language)
    response = task_dialogue_response(
        engine._work_session,
        ctx,
        user_message,
        knowledge_delta=knowledge_delta or [],
        response_language=engine.response_language,
    )
    return response or _generic_activity_question(ctx, engine.response_language)


def execute_active_task(engine, ctx: ActiveTaskContext) -> str:
    # Section 6: the only place in the ActiveTaskContext flow allowed to
    # call the LLM -- deterministic data/control turns (llm_calls=0)
    # never reach here. Section 11: provider choice stays with the
    # normal router (task_profile, never a hardcoded provider).
    if ctx.task_type != "compose_email":
        return "Ainda não sei executar este tipo de tarefa."
    ctx.status = "working"
    if engine._turn_trace is not None:
        engine._turn_trace["task_execution_started"] = True
        engine._turn_trace["active_task_selected_path"] = "TASK_EXECUTION"

    missing = engine._missing_task_fields(ctx)
    facts, instruction = _compose_email_task_prompt(ctx)
    if engine._turn_trace is not None:
        # Section 13: structural snapshot of what the model is ABOUT TO
        # receive -- never the full generated content.
        engine._turn_trace["model_context_task_type"] = ctx.task_type
        engine._turn_trace["model_context_task_status"] = ctx.status
        engine._turn_trace["model_context_known_fields"] = sorted({**ctx.entities, **ctx.parameters}.keys())
        engine._turn_trace["model_context_missing_fields"] = list(missing)
        engine._turn_trace["model_context_recipient_present"] = bool(ctx.entities.get("recipient") or ctx.entities.get("recipientRole"))
        engine._turn_trace["model_context_topic_present"] = bool(ctx.parameters.get("topic"))
        engine._turn_trace["model_context_key_points_count"] = len(ctx.key_points)
        engine._turn_trace["model_context_instruction_ready_to_execute"] = True

    # Section 12.C: if the constructed context doesn't actually back up
    # what "ready" is supposed to guarantee (recipient-or-role + topic),
    # that is Echo's own fault, not the model's -- never even spend an
    # LLM call on a prompt we already know is incomplete.
    if missing:
        ctx.status = "collecting" if "recipient" in missing else "ready"
        engine._touch_task(ctx)
        if engine._turn_trace is not None:
            engine._turn_trace["task_execution_completed"] = False
            engine._turn_trace["fault_detected"] = True
            engine._turn_trace["fault_stage"] = "prompt_construction"
            engine._turn_trace["fault_owner"] = "echo_mechanism"
            engine._turn_trace["fault_reason"] = "task_marked_executable_with_missing_fields"
            engine._turn_trace["expected_context_present"] = False
            engine._turn_trace["active_task_status"] = ctx.status
        return engine._task_continuation_response(ctx)

    if engine._turn_trace is not None:
        engine._turn_trace["expected_context_present"] = True

    def _generate(current_instruction: str, attempt_number: int) -> tuple[str, str, str]:
        task_profile = {
            "task_type": "compose_email",
            "document_chars": sum(len(fact) for fact in facts),
            "document_requires_fidelity": True,
            "document_requires_full_output": True,
            "document_regeneration_attempt": attempt_number,
            "preferred_provider": "auto",
        }
        generated = engine.response_composer.compose(
            ComposerRequest(
                intent="compose_email_task",
                user_message="Redige o email com base nos dados fornecidos.",
                facts=facts,
                intent_instruction=current_instruction,
                fallback="Não consegui gerar o email agora. Podes pedir para tentar outra vez.",
                response_language=engine.response_language,
                language_instruction=engine._language_instruction(),
                task_profile=task_profile,
            )
        )
        decision = getattr(engine.llm, "last_routing_decision", None)
        return (
            generated,
            str(getattr(decision, "provider", "") or "") if decision else "",
            str(getattr(decision, "model", "") or "") if decision else "",
        )

    max_attempts = _TASK_GENERATION_MAX_ATTEMPTS
    reply, provider, model = _generate(instruction, 1)
    valid, reason = _validate_task_generation(reply, ctx)
    attempt_count = 1
    recovery_attempted = False
    recovery_succeeded = False
    # Section 12.D/E: the model received the RIGHT context and the RIGHT
    # instruction (expected_context_present is True at this point) but
    # still didn't execute -- that failure is the model's, not Echo's.
    model_output_valid = valid
    # The ORIGINAL failure reason -- kept even after a successful
    # recovery, so fault_reason still explains WHAT went wrong on
    # attempt 1 instead of being overwritten by attempt 2's "valid".
    original_failure_reason = reason if not valid else ""

    if not valid and max_attempts > 1:
        recovery_attempted = True
        correction = _compose_email_correction_prompt(reason)
        reply2, provider2, model2 = _generate(correction, 2)
        attempt_count = 2
        valid2, reason2 = _validate_task_generation(reply2, ctx)
        reply, provider, model = reply2, provider2, model2
        if valid2:
            valid = True
            reason = reason2
            recovery_succeeded = True
        else:
            reason = reason2

    if valid:
        ctx.parameters["generated_draft"] = reply.strip()
        ctx.status = "reviewing"
    else:
        ctx.status = "ready"
    engine._touch_task(ctx)
    if engine._turn_trace is not None:
        engine._turn_trace["task_execution_completed"] = True
        engine._turn_trace["task_generation_provider"] = provider
        engine._turn_trace["task_generation_model"] = model
        engine._turn_trace["task_generation_validation_reason"] = reason
        engine._turn_trace["task_output_validation_passed"] = valid
        engine._turn_trace["task_output_validation_reason"] = reason
        engine._turn_trace["task_generation_attempt"] = attempt_count
        engine._turn_trace["task_generation_max_attempts"] = max_attempts
        engine._turn_trace["model_received_expected_context"] = True
        engine._turn_trace["model_output_valid"] = model_output_valid
        engine._turn_trace["recovery_attempted"] = recovery_attempted
        engine._turn_trace["recovery_succeeded"] = recovery_succeeded
        if not model_output_valid:
            # Section 12.D: right context, right "you are ready, do not
            # ask" instruction, and the model STILL asked for more
            # information or produced a non-artifact -- that is on the
            # model, not on Echo's mechanism.
            engine._turn_trace["fault_detected"] = True
            engine._turn_trace["fault_stage"] = "model_generation"
            engine._turn_trace["fault_owner"] = "model"
            engine._turn_trace["fault_reason"] = original_failure_reason or reason
        engine._turn_trace["active_task_status"] = ctx.status
        engine._turn_trace["active_task_id"] = ctx.id
        engine._turn_trace["active_task_type"] = ctx.task_type
        engine._turn_trace["task_known_fields"] = {**ctx.entities, **ctx.parameters}
        engine._turn_trace["task_artifact_id"] = ctx.active_artifact_id
    # Section 8: an invalid model reply must never become the artifact
    # -- _update_task_artifact_ui only ever reads ctx.parameters
    # ["generated_draft"], which is only set in the `valid` branch above.
    engine._update_task_artifact_ui(ctx)
    if not valid:
        return "Tive dificuldade a gerar o email agora. Podes pedir para tentar outra vez."
    return "Escrevi uma primeira versão do email. Dá uma vista de olhos no artefacto."

# --- Phase 3 (Cognitive Workspace Blueprint v2): a NARROW, explicitly
# scoped natural-language bridge for representation commands only
# (section 11). This is deliberately NOT the full Interaction
# Interpreter made authoritative -- it reuses Phase 2's
# RepresentationIntent classifier purely to recognize the small set of
# explicit phrasings this phase supports (cards/list/hide/restore; the
# side_by_side case is handled inside _try_workspace_command above,
# since "lado a lado" is already claimed by the existing spatial
# detector there). Activity/Content/Reasoning intents are still not
# routed through the interpreter anywhere. Phase 4 is expected to
# absorb this bridge into a single authoritative router; until then it
# stays a separate, documented seam that runs after
# _try_workspace_command/_try_active_task_turn so neither existing
# handler's priority changes.


def _generic_activity_question(ctx: "ActiveTaskContext", response_language: str = "pt-PT") -> str:
    # Phase 7.7.1 (section 3/7): the conversational clarifying question
    # around the (already-localized, Phase 7.7) task artifact card must
    # ALSO respect response_language -- ctx.task_type (canonical) is
    # unchanged, only the rendered sentence localizes.
    if ctx.task_type == "plan_trip":
        if ctx.parameters.get("destination"):
            return localize("task.activity_question.plan_trip_with_destination", response_language)
        return localize("task.activity_question.plan_trip_no_destination", response_language)
    if ctx.task_type == "make_decision":
        return localize("task.activity_question.make_decision", response_language)
    if ctx.task_type == "study_topic":
        return localize("task.activity_question.study_topic", response_language)
    if ctx.task_type == "research_topic":
        return localize("task.activity_question.research_topic", response_language)
    if ctx.task_type == "generic_comparison":
        return localize("task.activity_question.generic_comparison", response_language)
    if ctx.task_type == "generic_activity":
        return localize("task.activity_question.generic_activity", response_language)
    if ctx.task_type == "writing":
        return localize("task.activity_question.writing", response_language)
    return localize("task.activity_question.default", response_language)
