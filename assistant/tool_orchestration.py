"""Route direct tool requests through the conversation agent."""

import re
import time
from typing import Any

from assistant.addressable_content import (
    build_addressable_content,
    detect_content_operation,
    present_content,
    resolve_content_target,
    source_url_for_target,
)
from assistant.task_research import (
    build_research_request,
    exclude_research_source,
    is_task_research_intent,
    research_sources_response,
    resolve_research_source,
    run_task_research,
)
from assistant.text_matching import contains_any_phrase
from assistant.agent import system_state_tool_intent
from assistant.fast_router import route_fast_command


def try_fast_route(engine, user_message: str) -> str | None:
    engine._last_fast_tools_used = ()
    if engine.agent.has_pending_confirmation():
        result = engine.agent.run(user_message, engine._fast_agent_context())
        engine._remember_tools_used(result.tools_used)
        engine._last_fast_tools_used = result.tools_used
        engine._record_agent_debug_trace(result.debug_trace)
        return result.response

    route = route_fast_command(user_message, quick_sites=engine.quick_sites)
    if route is None:
        return None

    if route.kind == "clear_conversation":
        engine.clear_conversation()
        return "Conversa limpa."

    if route.kind == "test_microphone":
        return engine._test_microphone_now()

    if route.kind == "tool" and route.tool_name:
        result = engine.agent.ask_tool_confirmation(
            tool_name=route.tool_name,
            arguments=route.arguments or {},
            reason=route.reason,
            context=engine._fast_agent_context(),
        )
        engine._remember_tools_used(result.tools_used)
        engine._last_fast_tools_used = result.tools_used
        engine._record_agent_debug_trace(result.debug_trace)
        return result.response

    return route.response


def try_system_state_tool_query(engine, user_message: str, normalized_message: str) -> str | None:
    """Falha 1 of the ferro/erro follow-up: tool_intent_supported_by_current_message
    was already true in telemetry, but nothing acted on it — the Composer
    shortcut (_should_answer_without_agent) answered first and invented an
    activity summary with tools_used=[]. Routes evidenced messages
    ("O que estive a fazer no computador?") straight to the agent's
    deterministic plan (assistant.agent._system_state_tool_for) instead,
    so the real Context Observer answers, not a guess.
    """
    if not engine.presence.can_use_tools():
        return None
    supported, _evidence_span, _confidence = system_state_tool_intent(normalized_message)
    if not supported:
        return None

    result = engine.agent.run(user_message, engine._fast_agent_context())
    if not result.tools_used:
        # Evidence matched but the tool itself didn't actually run (e.g.
        # not registered in this environment) — fall through rather than
        # force an answer through this path with nothing to show for it.
        return None
    engine._remember_tools_used(result.tools_used)
    engine._last_fast_tools_used = result.tools_used
    engine._record_agent_debug_trace(result.debug_trace)
    if engine._turn_trace is not None:
        engine._turn_trace["response_grounded"] = True
        engine._turn_trace["grounding_sources"] = ["CONTEXT_OBSERVER"]
    return result.response


def try_research_request(engine, user_message: str, extract_query, is_followup, debug_print) -> str | None:
    query = extract_query(user_message)
    followup = False
    if not query and engine._active_operation_type == "research" and engine._active_operation_ttl > 0:
        if is_followup(user_message):
            query = engine._active_operation_topic
            followup = True

    task = engine._active_task_context
    if task is not None and task.status not in ("completed", "cancelled"):
        excluded_sources = exclude_research_source(engine._work_session, task, user_message)
        if excluded_sources:
            engine._update_task_artifact_ui(task)
            if engine._turn_trace is not None:
                engine._turn_trace["research_source_excluded"] = True
                engine._turn_trace["research_task_id"] = task.id
                engine._turn_trace["research_result_count"] = 0
                engine._turn_trace["response_grounded"] = True
                engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE"]
            return "Certo. Vou deixar essa fonte fora do raciocínio atual, sem apagar o histórico."

        source_response = research_sources_response(engine._work_session, task, user_message)
        if source_response:
            if engine._turn_trace is not None:
                engine._turn_trace["research_sources_requested"] = True
                engine._turn_trace["research_task_id"] = task.id
                engine._turn_trace["response_grounded"] = True
                engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE", "WEB_SOURCE"]
            return source_response

        if not query and is_task_research_intent(user_message):
            query = user_message.strip(" .!?")

    if not query:
        return None

    operation_id = engine._active_operation_id if followup and engine._active_operation_id else f"research-{int(time.time() * 1000)}"
    engine._active_operation_type = "research"
    engine._active_operation_topic = query
    engine._active_operation_id = operation_id
    engine._active_operation_ttl = 3
    engine._last_fast_tools_used = ()
    debug_print("ECHO_DEBUG_UI", "research_request_detected=True")
    debug_print("ECHO_DEBUG_UI", f"research_followup_detected={followup}")
    debug_print("ECHO_DEBUG_UI", f"research_topic={query}")
    engine._queue_ui_event("research_started", {"operation_id": operation_id, "topic": query})

    research_tool = engine.tools.get("web_search") or engine.tools.get("research_web")
    if task is not None and task.status not in ("completed", "cancelled"):
        task_research_tool = engine.tools.get("task_web_search") or research_tool
        request = build_research_request(engine._work_session, task, user_message, request_id=operation_id)
        if request.clarification:
            engine._active_operation_type = ""
            engine._active_operation_topic = ""
            engine._active_operation_id = ""
            engine._active_operation_ttl = 0
            if engine._turn_trace is not None:
                engine._turn_trace["research_task_id"] = task.id
                engine._turn_trace["research_needs_clarification"] = True
                engine._turn_trace["research_plan"] = request.plan_text
                engine._turn_trace["research_tool_called"] = False
                engine._turn_trace["response_grounded"] = True
                engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE"]
            engine._queue_ui_event(
                "research_completed",
                {"operation_id": operation_id, "topic": query, "status": "needs_clarification"},
            )
            return request.clarification
        if task_research_tool is None:
            debug_print("ECHO_DEBUG_UI", "research_tool_available=False")
            debug_print("ECHO_DEBUG_UI", "research_tool_called=False")
            engine._active_operation_type = ""
            engine._active_operation_topic = ""
            engine._active_operation_id = ""
            engine._active_operation_ttl = 0
            if engine._turn_trace is not None:
                engine._turn_trace["research_task_id"] = task.id
                engine._turn_trace["research_plan"] = request.plan_text
                engine._turn_trace["research_tool_available"] = False
                engine._turn_trace["research_tool_called"] = False
                engine._turn_trace["response_grounded"] = False
                engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE"]
            engine._queue_ui_event(
                "research_unavailable",
                {
                    "operation_id": operation_id,
                    "topic": query,
                    "status": "unavailable",
                    "message": "Ainda não tenho uma ferramenta de pesquisa ligada.",
                    "summary": request.plan_text,
                    "results": [],
                },
            )
            engine._queue_ui_event(
                "research_completed",
                {"operation_id": operation_id, "topic": query, "status": "unavailable"},
            )
            return request.plan_text + " Ainda não tenho uma ferramenta de pesquisa ligada."

        run = run_task_research(
            engine._work_session,
            task,
            request,
            task_research_tool,
            semantic_extractor=engine.semantic_extractor,
        )
        engine._last_fast_tools_used = (task_research_tool.name,)
        if engine._turn_trace is not None:
            engine._turn_trace["semantic_extraction_calls"] = run.semantic_extraction_calls
            engine._turn_trace["semantic_extraction_status"] = run.semantic_extraction_status
            engine._turn_trace["semantic_candidates_before_validation"] = run.semantic_candidates_before_validation
            engine._turn_trace["semantic_candidates_after_validation"] = run.semantic_candidates_after_validation
            engine._turn_trace["semantic_extraction_failure_reason"] = run.semantic_extraction_failure_reason
            engine._turn_trace["semantic_extraction_batches"] = run.semantic_extraction_batches
            engine._turn_trace["semantic_extraction_latency_ms"] = run.semantic_extraction_latency_ms
            engine._turn_trace["semantic_extraction_input_chars"] = run.semantic_extraction_input_chars
            engine._turn_trace["semantic_extraction_sources_used"] = run.semantic_extraction_sources_used
        engine._update_task_artifact_ui(task)
        debug_print("ECHO_DEBUG_UI", "research_tool_available=True")
        debug_print("ECHO_DEBUG_UI", "research_tool_called=True")
        debug_print("ECHO_DEBUG_UI", f"research_result_count={len(run.ingested_entries)}")
        debug_print("ECHO_DEBUG_UI", f"research_sources={[entry.source.reference for entry in run.ingested_entries]}")
        debug_print("ECHO_DEBUG_UI", f"research_grounded={bool(run.ingested_entries)}")
        engine._queue_ui_event(
            "research_results_ready",
            {
                "operation_id": operation_id,
                "topic": query,
                "task_id": task.id,
                "status": run.request.status,
                "summary": run.summary,
                "plan": run.request.plan_text,
                "results": run.raw_results,
                "sources": [
                    {
                        "title": str(entry.metadata.get("source_title") or entry.source.reference),
                        "url": entry.source.reference,
                        "subject": entry.subject,
                        "predicate": entry.predicate,
                        "value": entry.value,
                    }
                    for entry in run.ingested_entries
                ],
            },
        )
        engine._queue_ui_event(
            "research_completed",
            {"operation_id": operation_id, "topic": query, "task_id": task.id, "status": run.request.status},
        )
        engine._active_operation_type = ""
        engine._active_operation_topic = ""
        engine._active_operation_id = ""
        engine._active_operation_ttl = 0
        if engine._turn_trace is not None:
            providers = _research_providers_from_results(run.raw_results)
            fallback_reasons = _research_fallback_reasons_from_results(run.raw_results)
            engine._turn_trace["research_task_id"] = task.id
            engine._turn_trace["research_request_id"] = request.id
            engine._turn_trace["research_plan"] = request.plan_text
            engine._turn_trace["research_query_plan"] = list(request.query_plan)
            engine._turn_trace["research_provider"] = providers[0] if providers else ""
            engine._turn_trace["research_providers"] = providers
            engine._turn_trace["research_fallback_reason"] = fallback_reasons[0] if fallback_reasons else ""
            engine._turn_trace["research_tool_available"] = True
            engine._turn_trace["research_tool_called"] = True
            engine._turn_trace["research_result_count"] = len(run.ingested_entries)
            engine._turn_trace["research_status"] = run.request.status
            engine._turn_trace["response_grounded"] = bool(run.ingested_entries)
            engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE", "WEB_SOURCE"]
        return run.request.plan_text + " " + run.summary

    if research_tool is None:
        debug_print("ECHO_DEBUG_UI", "research_tool_available=False")
        debug_print("ECHO_DEBUG_UI", "research_tool_called=False")
        debug_print("ECHO_DEBUG_UI", "research_result_count=0")
        debug_print("ECHO_DEBUG_UI", "research_sources=[]")
        debug_print("ECHO_DEBUG_UI", "research_grounded=False")
        debug_print("ECHO_DEBUG_UI", "research_failure_reason=tool_unavailable")
        engine._active_operation_type = ""
        engine._active_operation_topic = ""
        engine._active_operation_id = ""
        engine._active_operation_ttl = 0
        engine._queue_ui_event(
            "research_unavailable",
            {
                "operation_id": operation_id,
                "topic": query,
                "status": "unavailable",
                "message": "Ainda não tenho uma ferramenta de pesquisa ligada.",
                "summary": "Ainda não tenho uma ferramenta de pesquisa ligada.",
                "results": [],
            },
        )
        engine._queue_ui_event(
            "research_completed",
            {"operation_id": operation_id, "topic": query, "status": "unavailable"},
        )
        return "Ainda não tenho uma ferramenta de pesquisa ligada."

    result = research_tool.run({"query": query})
    engine._last_fast_tools_used = (research_tool.name,)
    debug_print("ECHO_DEBUG_UI", "research_tool_available=True")
    debug_print("ECHO_DEBUG_UI", "research_tool_called=True")
    debug_print("ECHO_DEBUG_UI", "research_result_count=1")
    debug_print("ECHO_DEBUG_UI", f"research_sources={[research_tool.name]}")
    debug_print("ECHO_DEBUG_UI", "research_grounded=True")
    engine._queue_ui_event(
        "research_results_ready",
        {
            "operation_id": operation_id,
            "topic": query,
            "status": "completed",
            "summary": result,
            "results": [
                {
                    "title": "Resultado da pesquisa",
                    "snippet": result,
                    "source": research_tool.name,
                    "kind": "web_result",
                }
            ],
        },
    )
    engine._queue_ui_event(
        "research_completed",
        {"operation_id": operation_id, "topic": query, "status": "completed"},
    )
    engine._active_operation_type = ""
    engine._active_operation_topic = ""
    engine._active_operation_id = ""
    engine._active_operation_ttl = 0
    return result


def try_content_operation(engine, user_message: str) -> str | None:
    task = engine._active_task_context
    if task is None or task.status in ("completed", "cancelled"):
        return None
    content_focus = engine._work_session.content_focus
    previous_target_id = str(content_focus.get("target_id") or "")
    operation = detect_content_operation(user_message, has_previous_target=bool(previous_target_id))
    if operation is None:
        return None

    targets = build_addressable_content(engine._work_session, task)
    resolved = resolve_content_target(
        targets,
        operation,
        user_message,
        previous_target_id=previous_target_id,
    )
    if resolved.ambiguous:
        labels = [candidate.title for candidate in resolved.candidates if candidate.title]
        if engine._turn_trace is not None:
            engine._turn_trace["content_operation_detected"] = True
            engine._turn_trace["content_operation"] = operation.kind
            engine._turn_trace["content_target_resolution"] = "ambiguous"
            engine._turn_trace["content_candidate_count"] = len(labels)
            engine._turn_trace["response_grounded"] = True
            engine._turn_trace["grounding_sources"] = ["WORK_SESSION"]
        if labels:
            return "Tenho mais do que uma hipótese. Estás a falar de " + " ou ".join(labels[:3]) + "?"
        return "Tenho mais do que uma hipótese. Diz-me qual queres que use."
    if resolved.target is None:
        if engine._turn_trace is not None:
            engine._turn_trace["content_operation_detected"] = True
            engine._turn_trace["content_operation"] = operation.kind
            engine._turn_trace["content_target_resolution"] = resolved.reason
            engine._turn_trace["content_target_type"] = operation.target_type
            engine._turn_trace["response_grounded"] = True
            engine._turn_trace["grounding_sources"] = ["WORK_SESSION"]
        if operation.target_type == "source" and operation.target_hint:
            display_hint = _display_source_hint(user_message, operation.target_hint)
            return f"Não tenho uma fonte da {display_hint} nesta pesquisa."
        return None

    target = resolved.target
    if operation.kind == "open":
        url = source_url_for_target(target)
        if not url:
            return "Consigo identificar o conteúdo, mas não tenho um URL seguro para abrir."
        if engine.tools.get("open_url") is None:
            return "Tenho a fonte, mas a ferramenta de abrir URL não está disponível."
        result = engine.agent.ask_tool_confirmation(
            tool_name="open_url",
            arguments={"url": url},
            reason="abrir fonte de pesquisa confirmada",
            context=engine._fast_agent_context(),
        )
        engine._remember_tools_used(result.tools_used)
        engine._last_fast_tools_used = result.tools_used
        engine._record_agent_debug_trace(result.debug_trace)
        content_focus.update(
            {
                "target_id": target.id,
                "target_type": target.type,
                "task_id": target.task_id,
                "operation": operation.kind,
            }
        )
        if engine._turn_trace is not None:
            engine._turn_trace["content_operation_detected"] = True
            engine._turn_trace["content_operation"] = operation.kind
            engine._turn_trace["content_target_id"] = target.id
            engine._turn_trace["content_target_type"] = target.type
            engine._turn_trace["content_target_resolution"] = resolved.reason
            engine._turn_trace["research_source_open_requested"] = True
            engine._turn_trace["research_source_id"] = target.id
            engine._turn_trace["research_source_url"] = url
            engine._turn_trace["research_task_id"] = task.id
            engine._turn_trace["response_grounded"] = True
            engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE", "WEB_SOURCE"]
        return result.response

    presented = present_content(engine._work_session, task, target, operation)
    if presented.ui_event:
        event = presented.ui_event
        engine._queue_ui_event(str(event.get("type") or "content_presented"), dict(event.get("payload") or {}))
    content_focus.update(
        {
            "target_id": presented.continuation_token or target.id,
            "target_type": target.type,
            "task_id": target.task_id,
            "operation": operation.kind,
        }
    )
    if engine._turn_trace is not None:
        engine._turn_trace["content_operation_detected"] = True
        engine._turn_trace["content_operation"] = operation.kind
        engine._turn_trace["content_target_id"] = target.id
        engine._turn_trace["content_target_type"] = target.type
        engine._turn_trace["content_target_resolution"] = resolved.reason
        engine._turn_trace["content_presentation_mode"] = presented.presentation_mode
        engine._turn_trace["response_grounded"] = True
        engine._turn_trace["grounding_sources"] = list(presented.provenance or ("TASK_KNOWLEDGE",))
        if target.type in {"source", "source_list", "research_synthesis"}:
            engine._turn_trace["research_sources_requested"] = target.type == "source_list"
            engine._turn_trace["research_task_id"] = task.id
    return presented.text


def try_open_research_source(engine, user_message: str, task, normalized: str) -> str | None:
    if not contains_any_phrase(
        normalized,
        (
            "abre essa fonte",
            "abrir essa fonte",
            "abre esta fonte",
            "abrir esta fonte",
            "abre a fonte",
            "abrir a fonte",
            "abre esse artigo",
            "abrir esse artigo",
            "abre o artigo",
            "abrir o artigo",
            "abre o link",
            "abrir o link",
        ),
    ):
        return None
    source = resolve_research_source(engine._work_session, task, user_message)
    url = str((source or {}).get("url") or "")
    if not url:
        return "Tenho a referência da pesquisa, mas não encontro um URL seguro para abrir."
    if engine.tools.get("open_url") is None:
        return "Tenho a fonte, mas a ferramenta de abrir URL não está disponível."
    result = engine.agent.ask_tool_confirmation(
        tool_name="open_url",
        arguments={"url": url},
        reason="abrir fonte de pesquisa confirmada",
        context=engine._fast_agent_context(),
    )
    engine._remember_tools_used(result.tools_used)
    engine._last_fast_tools_used = result.tools_used
    engine._record_agent_debug_trace(result.debug_trace)
    if engine._turn_trace is not None:
        engine._turn_trace["research_source_open_requested"] = True
        engine._turn_trace["research_source_id"] = str(source.get("id") or "")
        engine._turn_trace["research_source_url"] = url
        engine._turn_trace["research_task_id"] = task.id
        engine._turn_trace["response_grounded"] = True
        engine._turn_trace["grounding_sources"] = ["TASK_KNOWLEDGE", "WEB_SOURCE"]
    return result.response


def _research_providers_from_results(results: list[dict[str, Any]]) -> list[str]:
    providers: list[str] = []
    seen: set[str] = set()
    for result in results:
        provider = str(result.get("provider") or "").strip()
        if provider and provider not in seen:
            providers.append(provider)
            seen.add(provider)
    return providers


def _research_fallback_reasons_from_results(results: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    seen: set[str] = set()
    for result in results:
        reason = str(result.get("fallback_reason") or "").strip()
        if reason and reason not in seen:
            reasons.append(reason)
            seen.add(reason)
    return reasons


def _display_source_hint(message: str, fallback: str) -> str:
    patterns = (
        r"\bfonte\s+d[ao]\s+(.+)$",
        r"\bartigo\s+d[ao]\s+(.+)$",
        r"\blink\s+d[ao]\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, message.strip(), flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip(" .!?")
            if value:
                return value
    return fallback
