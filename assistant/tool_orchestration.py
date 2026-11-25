"""Route direct tool requests through the conversation agent."""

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
