from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum


class DelegationTarget(str, Enum):
    LOCAL = "local"
    CHATGPT = "chatgpt"
    CODEX = "codex"
    EXTERNAL_TOOL = "external_tool"


@dataclass(frozen=True)
class DelegationDecision:
    target: DelegationTarget
    reason: str
    prepared_prompt: str = ""


class DelegationManager:
    """Decides whether a request should be handled locally or delegated."""

    def decide(
        self,
        user_message: str,
        profile_name: str = "AUTO_CONTEXT",
        context: str = "",
    ) -> DelegationDecision:
        text = _normalize_text(user_message)

        if _explicitly_requests_codex(text) or _looks_like_codebase_work(text):
            return DelegationDecision(
                target=DelegationTarget.CODEX,
                reason="O pedido envolve trabalho de codigo/projeto que e melhor tratado pelo Codex.",
                prepared_prompt=_build_prompt("Codex", user_message, profile_name, context),
            )

        if _explicitly_requests_chatgpt(text) or _looks_like_broad_reasoning(text):
            return DelegationDecision(
                target=DelegationTarget.CHATGPT,
                reason="O pedido pede raciocinio, escrita ou exploracao ampla; o ChatGPT e uma boa opcao.",
                prepared_prompt=_build_prompt("ChatGPT", user_message, profile_name, context),
            )

        if _looks_like_external_tool_request(text):
            return DelegationDecision(
                target=DelegationTarget.EXTERNAL_TOOL,
                reason="O pedido depende de uma ferramenta externa especifica.",
                prepared_prompt=_build_prompt("ferramenta externa", user_message, profile_name, context),
            )

        return DelegationDecision(
            target=DelegationTarget.LOCAL,
            reason="O pedido pode ser resolvido localmente pelo AssistenteIA.",
        )

    def format_response(self, decision: DelegationDecision) -> str:
        if decision.target == DelegationTarget.LOCAL:
            return ""

        labels = {
            DelegationTarget.CHATGPT: "ChatGPT",
            DelegationTarget.CODEX: "Codex",
            DelegationTarget.EXTERNAL_TOOL: "uma ferramenta externa",
        }
        label = labels[decision.target]
        return (
            f"Este pedido e melhor resolvido pelo {label}.\n"
            f"Estrategia: {decision.reason}\n\n"
            "Vou preparar o contexto:\n\n"
            f"```text\n{decision.prepared_prompt}\n```"
        )


def _build_prompt(target: str, user_message: str, profile_name: str, context: str) -> str:
    parts = [
        f"Destino sugerido: {target}",
        f"Contextos ativos no AssistenteIA: {profile_name}",
        "",
        "Pedido original:",
        user_message.strip(),
    ]
    if context.strip():
        parts.extend(("", "Contexto relevante do AssistenteIA:", context.strip()))
    parts.extend(
        (
            "",
            "Objetivo:",
            "Ajuda a resolver este pedido com clareza, em portugues de Portugal, mantendo seguranca e privacidade.",
        )
    )
    return "\n".join(parts)


def _explicitly_requests_codex(text: str) -> bool:
    return any(
        re.match(r"(?:manda|prepara) para o codex\b|(?:(?:quero|vamos|preciso de) )?usar codex\b", clause)
        or (requested and re.match(r"(?:mandar|preparar) para o codex\b", clause))
        for clause, requested in _code_request_clauses(text)
    )


def _explicitly_requests_chatgpt(text: str) -> bool:
    return any(phrase in text for phrase in ("manda para o chatgpt", "prepara para o chatgpt", "usar chatgpt"))


def _looks_like_codebase_work(text: str) -> bool:
    direct = (r"implementa|corrige|refatora|(?:cria|faz) testes|(?:altera|atualiza) o projeto|"
              r"(?:faz|cria|prepara|make|create) (?:um |o |a )?commit|"
              r"(?:reve|review) (?:uma |a |esta |this |the )?pull request|mostra (?:o )?git diff")
    infinitive = (r"implementar|corrigir|refatorar|(?:criar|fazer) testes|(?:alterar|atualizar) o projeto|"
                  r"(?:fazer|criar|preparar) (?:um |o )?commit|rever (?:uma |a |esta )?pull request|mostrar (?:o )?git diff")
    for clause, requested in _code_request_clauses(text):
        if re.match(r"(?:" + direct + r")\b", clause):
            return True
        if requested and re.match(r"(?:" + infinitive + r")\b", clause):
            return True
    return False


def _code_request_clauses(text: str):
    # Quoted commands are evidence, not requests. Keep positive instructions
    # after a separate status/negative clause, without a global 'not' veto.
    text = re.sub(r'"[^"\n]*"|\u201c[^\u201d]*\u201d|\u00ab[^\u00bb]*\u00bb|`[^`]*`', " ", text)
    for clause in re.split(r"[.!?;\n]+|\b(?:mas|but)\b", text):
        clause = clause.strip(" ,")
        clause = re.sub(r"^(?:(?:ola|boa|ok|por favor|please)[,! ]+)+", "", clause)
        prefix = re.match(r"^(?:podes|consegues|podias|poderias|quero que|preciso que|ajuda-me a|"
                          r"can you|could you|would you)\s+", clause)
        yield (clause[prefix.end():] if prefix else clause), bool(prefix)


def is_code_progress_update(message: str) -> bool:
    """A technical topic does not turn a first-person status update into work."""
    text = _normalize_text(message)
    if ("?" in text or _looks_like_codebase_work(text) or _explicitly_requests_codex(text)
            or re.search(r"\b(?:podes|consegues|ajuda-me|help me|can you|could you)\b", text)):
        return False
    return bool(re.match(
        r"^(?:(?:ainda|so|ja|hoje|ontem|apenas|nao)\s+)*"
        r"(?:desenhei|comecei|terminei|implementei|estou a (?:implementar|trabalhar|desenvolver|refatorar)|"
        r"i (?:designed|started|finished|worked|made|haven't started|have not started)|i'm (?:working|implementing))\b", text))


def _looks_like_broad_reasoning(text: str) -> bool:
    broad_words = (
        "escreve um ensaio",
        "faz uma estrategia",
        "brainstorm",
        "ideias para",
        "argumenta",
        "explica profundamente",
        "plano de negocio",
    )
    return any(word in text for word in broad_words)


def _looks_like_external_tool_request(text: str) -> bool:
    external_words = (
        "abre o browser",
        "abre no browser",
        "abre o excel",
        "abre o word",
        "abre ferramenta",
        "usa uma ferramenta externa",
    )
    return any(word in text for word in external_words)


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in normalized if not unicodedata.combining(char))
