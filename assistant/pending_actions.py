"""Conversation state and interpretation for actions awaiting confirmation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from typing import Any

from assistant.text_matching import normalize_for_matching


CONFIRMATION_YES = {
    "sim",
    "s",
    "ok",
    "okay",
    "claro",
    "confirmo",
    "confirma",
    "pode ser",
    "executa",
    "abre",
    "podes criar",
    "podes abrir",
}
CONFIRMATION_NO = {
    "nao",
    "n",
    "cancelar",
    "cancela",
    "esquece",
    "deixa estar",
}

@dataclass(frozen=True)
class PendingActionInterpretation:
    decision: str
    follow_up_intent: str = ""
    cleaned_user_request: str = ""
    confidence: float = 0.0
    reason: str = ""


class PendingActions:
    """Consume only the proposal that was interpreted, before any execution."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[str, Any] | None = None

    @property
    def pending(self) -> dict[str, Any] | None:
        with self._lock:
            return self._pending

    def register(
        self, tool: str, arguments: dict[str, Any], reason: str, previous_observations: list,
    ) -> None:
        proposal = {
            "tool": tool,
            "arguments": dict(arguments),
            "reason": reason,
            "previous_observations": list(previous_observations),
        }
        with self._lock:
            self._pending = proposal

    def resolve(
        self, message: str, proposal: dict[str, Any],
    ) -> tuple[PendingActionInterpretation, dict[str, Any] | None]:
        interpretation = interpret_pending_action_response(message, proposal)
        with self._lock:
            if self._pending is not proposal:
                return PendingActionInterpretation("stale"), None
            if interpretation.decision in {"confirm", "cancel"}:
                self._pending = None
        return interpretation, proposal


def _normalize_confirmation_response(text: str) -> str:
    normalized = normalize_for_matching(text).strip()
    normalized = re.sub(r"^[\s\"'`]+|[\s\"'`]+$", "", normalized)
    normalized = re.sub(r"[.!?,;:]+$", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def interpret_pending_action_response(
    message: str,
    pending_action: dict[str, Any] | None = None,
) -> PendingActionInterpretation:
    normalized = _normalize_confirmation_response(message)
    pending_action = pending_action or {}
    if not normalized:
        return PendingActionInterpretation("unclear", confidence=0.2, reason="mensagem vazia")

    if normalized in CONFIRMATION_YES:
        return PendingActionInterpretation("confirm", confidence=1.0, reason="confirmação direta")
    if normalized in CONFIRMATION_NO:
        return PendingActionInterpretation("cancel", confidence=1.0, reason="cancelamento direto")

    cancel_patterns = (
        r"\bnao\b.*\b(?:abras|abrir|executes|executar|pesquisar|pesquises|procures|browser|google|url|nada)\b",
        r"\bnao\b.*\b(?:preciso|quero|e preciso|é preciso)\b.*\b(?:abras|abrir|pesquisar|pesquises|browser|google|url|nada)\b",
        r"\b(?:nao abras|não abras|nao executes|não executes|nao pesquises|não pesquises|nao procures|não procures)\b",
        r"\b(?:esquece isso|cancela isso|cancela e volta|deixa estar|prefiro que me ajudes aqui)\b",
        r"\b(?:quero so falar contigo|quero só falar contigo|quero a tua ajuda apenas|ajuda-me aqui|ajuda me aqui)\b",
        r"\b(?:nao e preciso pesquisar|não é preciso pesquisar|nao quero que abras|não quero que abras)\b",
        r"\b(?:isso nao foi o que pedi|isso não foi o que pedi)\b",
    )
    if any(re.search(pattern, normalized) for pattern in cancel_patterns):
        cleaned = _clean_request_after_cancellation(message)
        return PendingActionInterpretation(
            decision="cancel",
            follow_up_intent=_follow_up_intent_for_cancel(cleaned),
            cleaned_user_request=cleaned,
            confidence=0.95,
            reason="frase contém recusa semântica da ação pendente",
        )

    confirm_patterns = (
        r"\b(?:sim|ok|okay|claro|pode ser|confirma|confirmo)\b.*\b(?:abre|executa|avanca|avança|faz)\b",
        r"\b(?:podes|pode)\s+(?:abrir|executar|avancar|avançar|fazer)\b",
    )
    if any(re.search(pattern, normalized) for pattern in confirm_patterns):
        return PendingActionInterpretation("confirm", confidence=0.9, reason="frase contém confirmação semântica")

    if _looks_like_new_conversation_turn(normalized):
        return PendingActionInterpretation(
            decision="cancel",
            follow_up_intent="new_conversation_turn",
            cleaned_user_request=message.strip(),
            confidence=0.75,
            reason="mensagem parece iniciar outro assunto",
        )

    return PendingActionInterpretation("unclear", confidence=0.4, reason="não consegui confirmar nem cancelar")


def _clean_request_after_cancellation(message: str) -> str:
    cleaned = message.strip()
    cleaned = re.sub(
        r"(?i)\b(n[aã]o preciso que abras nada(?: no google)?|n[aã]o abras nada|n[aã]o quero que abras o browser|n[aã]o [ée] preciso pesquisar|cancela(?: isso)?|esquece isso)\b",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\b(quero|prefiro)\s+(?:s[oó]\s+)?", "", cleaned, count=1)
    cleaned = cleaned.replace(",", " ").replace(";", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" .")


def _follow_up_intent_for_cancel(cleaned_request: str) -> str:
    text = normalize_for_matching(cleaned_request)
    if any(phrase in text for phrase in ("ajuda", "a tua ajuda", "aqui", "falar contigo")):
        return "continue_conversation_without_tool"
    if cleaned_request:
        return "continue_with_cleaned_request"
    return "cancel_only"


def _looks_like_new_conversation_turn(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "preciso de ajuda",
            "quero falar",
            "vamos voltar",
            "podemos voltar",
            "outra coisa",
            "muda de assunto",
        )
    )


def cancelled_pending_response(
    pending_action: dict[str, Any],
    interpretation: PendingActionInterpretation,
) -> str:
    tool_name = str(pending_action.get("tool") or "")
    if interpretation.follow_up_intent == "continue_conversation_without_tool":
        return "Claro. Não abro nada. Continuamos por aqui."
    if interpretation.follow_up_intent == "new_conversation_turn":
        return "Claro. Cancelo isso. Diz-me."
    if tool_name == "create_workspace_file":
        return "Ação cancelada. Não criei nenhum ficheiro."
    return "Ação cancelada. Não executei nada."
