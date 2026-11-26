"""Validate language, grounding, and claims before delivering a response."""

import re
from assistant.action_claims import (
    detect_ungrounded_workspace_operation_claim as _detect_ungrounded_workspace_operation_claim,
    guard_external_access_claim,
    send_not_executed_response,
    unsupported_draft_edit_claim,
    unsupported_send_claim,
)
from assistant.conversation_guidance import is_open_invitation, remove_repeated_service_question, unsupported_plan_claim
from assistant.memory_recall import detect_unsupported_memory_claim, is_memory_recall_question
from assistant.personal_memory_commands import guard_memory_claim
from assistant.response_language import ENGLISH_GB, localize, localize_deterministic_response, looks_mixed_for_language, normalize_response_language
from assistant.text_matching import normalize_for_matching as _normalize_text
from assistant.writing_presentation import remove_unsolicited_greeting


def apply_response_guards(
    engine, user_message: str, final_response: str, final_response_source: str, *,
    source: str, history: list[dict[str, str]], technical: bool,
    tool_confirmation: bool, selected_path: str | None, tools_used: tuple[str, ...],
) -> tuple[str, str, str]:
    send_claim = unsupported_send_claim(final_response, tools_used) if not technical else ""
    if not technical and not tool_confirmation and final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"}:
        guarded = guard_external_access_claim(final_response, engine.response_language, tools_used)
        if guarded != final_response:
            final_response, final_response_source, engine._last_response_blocked = guarded, "EXTERNAL_ACCESS_CLAIM_BLOCKED", True
    if final_response and not technical and not tool_confirmation:
        final_response = remove_unsolicited_greeting(final_response, history, user_message, engine.response_language)
    claim_reason = send_claim or _detect_unsupported_tool_claim(final_response, tools_used)
    if claim_reason:
        final_response = send_not_executed_response(engine.response_language) if send_claim else localize("guard.tool_claim", engine.response_language)
        final_response_source = "TOOL_CLAIM_BLOCKED"
        engine._last_response_blocked = True

    if (selected_path in {"GENERAL_CONVERSATION", "GENERAL_KNOWLEDGE_QUERY"}
            and final_response_source in {"RESPONSE_COMPOSER", "COMPOSER_REGENERATED"}
            and not tools_used and not technical):
        user_evidence = [m["content"] for m in engine._recent_conversation_history(user_message)
                         if m.get("role") == "user"] + [user_message]
        if unsupported_plan_claim(final_response, user_evidence):
            final_response = localize("guard.unverified_plans", engine.response_language)
            final_response_source = "MEMORY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
        elif engine._active_task_context is None:
            final_response = remove_repeated_service_question(final_response, engine._recent_conversation_history(user_message), suppress_generic=is_open_invitation(user_message))

    # Backstop for the normal-conversation path (section 21): if this
    # message was itself memory-flavored (e.g. "lembras-te...?") it should
    # already have been answered by _try_memory_recall_question in
    # respond() and never reach here — but if it did (presence blocked
    # storage this turn, or some other early return), the Composer must
    # not be allowed to claim a memory it never actually retrieved.
    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"} and is_memory_recall_question(
        _normalize_text(user_message)
    ):
        memory_claim_reason = detect_unsupported_memory_claim(final_response, [])
        if memory_claim_reason:
            final_response = localize("guard.memory_recall_claim", engine.response_language)
            final_response_source = "MEMORY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
            engine._record_memory_grounding(False, [], True, memory_claim_reason)

    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"}:
        memory_claim_reason = _detect_ungrounded_memory_claim(final_response)
        if memory_claim_reason:
            final_response = localize("guard.memory_claim", engine.response_language)
            final_response_source = "MEMORY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
            engine._record_memory_grounding(False, [], True, memory_claim_reason)

    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"}:
        sources = list(engine._turn_trace.get("grounding_sources") or []) if engine._turn_trace is not None else []
        history_claim_reason = _detect_ungrounded_historical_duration_claim(final_response, sources)
        if history_claim_reason:
            final_response = localize("guard.historical_duration_claim", engine.response_language)
            final_response_source = "MEMORY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
            engine._record_memory_grounding(False, [], True, history_claim_reason)

    if not technical and final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"}:
        guarded = guard_memory_claim(final_response, engine.response_language, persisted=bool((engine._turn_trace or {}).get("personal_memory_written")))
        if guarded != final_response:
            final_response, final_response_source = guarded, "MEMORY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"} and not tools_used and not technical:
        activity_claim_reason = _detect_ungrounded_activity_claim(final_response)
        if activity_claim_reason:
            final_response = localize("guard.own_activity_claim" if activity_claim_reason.startswith("own:") else "guard.activity_claim", engine.response_language)
            final_response_source = "ACTIVITY_CLAIM_BLOCKED"
            engine._last_response_blocked = True
            if engine._turn_trace is not None:
                engine._turn_trace["response_grounded"] = False
                engine._turn_trace["grounding_sources"] = []

    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"} and not technical and unsupported_draft_edit_claim(final_response):
        final_response = "I haven't changed the draft. What should I correct?" if engine.response_language == "en-GB" else "Não alterei o rascunho. O que devo corrigir?"
        final_response_source = "DRAFT_EDIT_CLAIM_BLOCKED"
        engine._last_response_blocked = True

    if final_response_source in {"RESPONSE_COMPOSER", "AGENT_DIRECT", "COMPOSER_REGENERATED"} and not tools_used and not technical:
        workspace_claim_reason = _detect_ungrounded_workspace_operation_claim(user_message, final_response)
        if workspace_claim_reason:
            final_response = localize("guard.workspace_claim", engine.response_language)
            final_response_source = "WORKSPACE_CLAIM_BLOCKED"
            engine._last_response_blocked = True
            if engine._turn_trace is not None:
                engine._turn_trace["ungrounded_workspace_operation_claim"] = workspace_claim_reason

    if final_response:
        localized = localize_deterministic_response(final_response, engine.response_language)
        if localized != final_response:
            final_response = localized
            if engine._turn_trace is not None:
                engine._turn_trace["response_language_localized"] = True

    # Phase 7.7 (section 20): a DIAGNOSTIC-only check for an obvious
    # Echo-authored language mismatch -- computed once and reused by
    # both the existing guard (which still only replaces the visible
    # text for non-technical/non-tool-confirmation turns) and the log
    # line below, which fires for EVERY source so a tool-result/task
    # leak is visible even in cases the guard itself doesn't touch.
    language_mismatch_detected = looks_mixed_for_language(final_response, engine.response_language)
    if not technical and not tool_confirmation and language_mismatch_detected:
        final_response = (
            "I’ll keep this in English. What would you like to do next?"
            if normalize_response_language(engine.response_language) == ENGLISH_GB
            else "Vou manter a resposta em português. O que queres fazer a seguir?"
        )
        final_response_source = "LANGUAGE_GUARD_FALLBACK"
        if engine._turn_trace is not None:
            engine._turn_trace["language_guard_triggered"] = True
    if language_mismatch_detected:
        _log_language_audit(response_language=engine.response_language, source=source)
    return final_response, final_response_source, claim_reason


def _log_language_audit(*, response_language: str, source: str) -> None:
    # Phase 7.7 (section 20): diagnostic-only -- never mutates the
    # response itself (the existing LANGUAGE_GUARD_FALLBACK guard, run just
    # before this, already owns any actual content change). detected_
    # language is the OPPOSITE of response_language, since looks_mixed_
    # for_language (the caller's mismatch check) only ever fires when the
    # response looks like it drifted into the other supported language.
    detected_language = "pt" if normalize_response_language(response_language) == ENGLISH_GB else "en"
    print(
        "[LANGUAGE_AUDIT] "
        f"response_language={response_language} "
        f"source={source} "
        f"detected_language={detected_language} "
        "mismatch=true"
    )


_FALSE_TOOL_CLAIM_MARKERS = (
    "pesquisei",
    "procurei",
    "ja encontrei",
    "encontrei resultados",
    "encontrei informacao",
    "encontrei algumas informacoes",
    "consultei",
    "confirmei",
    "verifiquei",
    "vi no google",
    "pesquisa inicial",
    "resultados encontrados",
    "terminei a pesquisa",
    "estou a pesquisar",
    "encontrei o ficheiro",
    "li o documento",
    "li o ficheiro",
    "criei o ficheiro",
    "guardei no workspace",
    "guardei na workspace",
    "copiei o conteudo",
    "copiei o conteúdo",
    "calendario esta atualizado",
    "calendário está atualizado",
    "consultei o calendario",
    "consultei o calendário",
    "vi na agenda",
    "estava a verificar as notas",
    "estive a verificar as notas",
    "verifiquei as notas",
    "consultei as notas",
    "estava a verificar os ficheiros",
    "estive a verificar os ficheiros",
    "ja estou a le-lo",
    "ja estou a ler",
    "vou ler agora",
    "ja abri o ficheiro",
    "aqui esta o conteudo",
    "vou comecar a le-lo",
    "vou começar a lê-lo",
    "acho que vou ler outro documento",
    "ja estou a analisa-lo",
    "já estou a analisá-lo",
)

_FUTURE_PROMISE_MARKERS = (
    "vou procurar",
    "quando estiverem prontos",
    "vou pesquisar e depois digo-te",
    "confirmado, vou pesquisar",
    "digo-te quando estiver pronto",
    "aviso-te quando",
)


def _detect_unsupported_tool_claim(response: str, tools_used: tuple[str, ...]) -> str:
    """Flags claims of tool use/results that never happened, or promises of future work.

    This project has no background task worker, so any "I'll search and tell you
    later" phrasing is always false; a claim of having already searched/found
    something is only false when no tool actually ran this turn.
    """
    normalized = _normalize_text(response)
    external_check = re.search(r"\bi(?:'ll| will) check on (?:her|his|their|your) (?:condition|health|status)\b", normalized.replace("’", "'"))
    if external_check:
        return external_check.group(0)
    for marker in _FUTURE_PROMISE_MARKERS:
        if marker in normalized:
            return marker
    if tools_used:
        return ""
    for marker in _FALSE_TOOL_CLAIM_MARKERS:
        if marker in normalized:
            return marker
    return ""


_UNGROUNDED_MEMORY_CLAIM_MARKERS = (
    "i remember",
    "lembro-me",
    "lembro me",
    "tenho guardado",
    "tens guardado",
    "vi na memoria",
    "vi na memória",
    "encontrei na memoria",
    "encontrei na memória",
    "nao encontrei na memoria",
    "não encontrei na memória",
    "guardaste",
    "tenho registado",
)

# Falha 5 (ferro/erro follow-up): a question about real system state
# (activity, programs used, windows, current project, ...) must never be
# answered by the Composer with an invented guess. Falha 1's fix already
# routes evidenced messages straight to the tool before the Composer gets a
# turn — this is the defense-in-depth backstop for phrasings that slip
# through with tools_used=[] anyway.
_UNGROUNDED_ACTIVITY_CLAIM_MARKERS = (
    "se nao me engano",
    "se não me engano",
    "estavas a trabalhar",
    "estava a trabalhar num projeto",
    "deves ter estado",
    "parece que estiveste",
    "acho que estavas",
    "presumo que estavas",
)


def _detect_ungrounded_memory_claim(response: str) -> str:
    normalized = _normalize_text(response)
    for marker in _UNGROUNDED_MEMORY_CLAIM_MARKERS:
        if _normalize_text(marker) in normalized:
            return marker
    return ""


# English: Echo describing activity of its own, which it never has ("I've
# been running some checks", "I was waiting for you"). Short first-person
# past patterns rather than one conversation's exact phrases; "going/
# wondering/hoping" are left out ("I was going to suggest..."). Plus the
# recurring self-state filler "the usual system checks".
_ECHO_OWN_ACTIVITY_PATTERNS = (
    re.compile(r"\bi(?:'ve| have)? been (?:busy\b|\w+ing\b)"),
    re.compile(r"\bi was (?:just )?(?!going\b|wondering\b|hoping\b)\w+ing\b"),
    re.compile(r"\bi(?:'ve| have)? just (?:finished|completed|updated|checked|reviewed|organi[sz]ed|cleaned)\b"),
    re.compile(r"\bi spent (?:the|my|some|all) \w+"),
    re.compile(r"\b(?:usual|routine|regular) (?:system )?checks\b"),
)


def _detect_ungrounded_activity_claim(response: str) -> str:
    normalized = _normalize_text(response)
    for marker in _UNGROUNDED_ACTIVITY_CLAIM_MARKERS:
        if _normalize_text(marker) in normalized:
            return marker
    english = normalized.replace("\u2019", "'")
    for pattern in _ECHO_OWN_ACTIVITY_PATTERNS:
        match = pattern.search(english)
        if match:
            return "own:" + match.group(0)  # Echo's own state, not the user's
    return ""


def _detect_ungrounded_historical_duration_claim(response: str, grounding_sources: list[str]) -> str:
    if grounding_sources:
        return ""
    normalized = _normalize_text(response)
    patterns = (
        r"\bao longo dos ultimos\s+(?:\w+\s+)?(?:dias|semanas|meses|anos)\b",
        r"\bha\s+(?:\w+\s+)?(?:dias|semanas|meses|anos)\b",
        r"\bdesde\s+(?:janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|\d{4})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return match.group(0)
    return ""
