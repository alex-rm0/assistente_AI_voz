"""Bounded current-event grounding, independent of stable personal background.

This is a backstop for observed conversational assumptions, not a general
semantic fact checker. No persistence, model calls or conversation state.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def _normal(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower())
                   if not unicodedata.combining(c)).replace("\u2019", "'")


_KINDS = {
    "training": r"\b(?:treino|treinar|training|workout)\b",
    "work": r"\b(?:trabalho|trabalhei|trabalhar|work|worked|working)\b",
    "meeting": r"\b(?:reuniao|meeting)\b",
    "project": r"\b(?:projeto|project)\b",
}
_SELF_EVENT = re.compile(
    r"\b(?:voltei|regressei|cheguei|acabei|terminei|trabalhei|fui|estive|"
    r"i (?:have |just |have just )?(?:got|returned|finished|worked|went|had)|"
    r"i'm back|i am back|i've (?:just )?(?:got|finished|returned))\b")
_FOLLOWUP = re.compile(
    r"^(?:(?:sim|yes|bem|well)[,. ]+)?(?:correu|foi|fiquei|estou cansad|"
    r"it (?:went|was)|i (?:was|am|feel|felt)|i'm (?:tired|exhausted))\b")
_NEGATIVE = re.compile(r"\b(?:nao|nunca|sem|not|never|no|don't|didn't|wasn't|wasnt|isn't)\b")

# Attributes are checked by meaning groups, so PT evidence can ground an EN reply.
_ATTRIBUTES = {
    "training": [
        r"\b(?:voleibol|volleyball)\b", r"\b(?:remo|rowing)\b",
        r"\b(?:futebol|football|soccer)\b", r"\b(?:tenis|tennis)\b",
        r"\b(?:intens\w*|exigent\w*|puxad\w*|demanding|tough|hard|drains? you|lot of effort)\b",
        r"\b(?:fome|famint\w*|apetite|hungry|hunger|appetite)\b",
        r"\b(?:cansad\w*|exaust\w*|tired|fatigued|exhausted)\b",
    ],
    "work": [r"\b(?:em casa|from home|remotely|remoto)\b",
             r"\b(?:escritorio|office)\b"],
    "meeting": [r"\b(?:professor\w*|lecturer|teacher)\b",
                r"\b(?:chefe|boss|manager)\b", r"\b(?:cliente\w*|client\w*)\b"],
    "project": [r"\b(?:termin\w*|conclu\w*|entreg\w*|finished|completed|shipped)\b"],
}
_OUTCOME = r"\b(?:correu bem|went well)\b"
_CONVERSATION = {"conversation", "general_conversation", "conversa_normal", "social"}

_GRANDPARENT = r"\b(?:av[o\u00f3\u00f4]|grandmother|grandfather|grandma|grandpa)\b"
_UNCERTAIN_RELATION = re.compile(r"\b(?:talvez|perhaps|maybe|if|se|might|could|would|may)\b")
_RELATION_NEGATIVE = re.compile(_NEGATIVE.pattern + r"|\b(?:can't|cannot|haven't|hasn't|hadn't|weren't|aren't|won't)\b")


def _relation_text(text: str) -> str:
    # Keep accents: avo's two accented forms name different relatives.
    text = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`|\u00ab[^\u00bb\n]*\u00bb', "", text)
    return " ".join(unicodedata.normalize("NFC", text.casefold()).replace("\u2019", "'").split())


def _single_grandparent_role(text: str, *, first_person: bool) -> str:
    if len(re.findall(_GRANDPARENT, text)) != 1 or re.search(_GRANDPARENT + r"'s\b", text):
        return ""
    if re.search(r"\b(?:mae|pai|mother|father) (?:d[oa]|of) (?:minha|meu|tua|teu|my|your)\b", _normal(text)):
        return ""
    feminine, masculine, english = ("minha", "meu", "my") if first_person else ("tua", "teu", "your")
    if re.search(rf"\b(?:{feminine} av[o\u00f3]|{english} (?:grandmother|grandma))\b", text):
        return "grandmother"
    if re.search(rf"\b(?:{masculine} av[o\u00f4]|{english} (?:grandfather|grandpa))\b", text):
        return "grandfather"
    return ""


def guard_explicit_grandparent(message: str, reply: str, language: str) -> str:
    """Reject a clear current-user role swap, not every ungrounded family claim."""
    evidence = _relation_text(message)
    if "?" in evidence or _RELATION_NEGATIVE.search(_normal(evidence)) or _UNCERTAIN_RELATION.search(_normal(evidence)):
        return reply
    expected = _single_grandparent_role(evidence, first_person=True)
    text = _relation_text(reply)
    actual = _single_grandparent_role(text, first_person=False)
    if not expected or not actual or actual == expected:
        return reply
    for clause in re.findall(r"[^.!?;]+[.!?;]?", text):
        if not _single_grandparent_role(clause, first_person=False):
            continue
        normalized = _normal(clause.strip())
        # A negative tag does not negate the affirmative statement before it.
        assertion = re.sub(r",\s*(?:didn't you|wasn't it|isn't it|right|nao foi|nao era|nao e|certo|verdade)\s*\?$", "", normalized)
        if normalized.endswith("?") and assertion == normalized:
            continue  # Do not guess whether other questions imply a role swap.
        if _RELATION_NEGATIVE.search(assertion) or _UNCERTAIN_RELATION.search(assertion):
            continue
        return "I see." if language == "en-GB" else "Percebo."
    return reply


def _event_kind(text: str) -> str:
    if "?" in text or not _SELF_EVENT.search(text):
        return ""
    # A report about someone else is not a report about Alexandre.
    if not re.match(r"^(?:hoje |ontem |today |yesterday )?" + _SELF_EVENT.pattern, text):
        return ""
    # Project work is more specific than the verb 'worked'.
    for kind in ("project", "training", "meeting", "work"):
        if re.search(_KINDS[kind], text):
            return kind
    return ""


@dataclass(frozen=True)
class CurrentEvent:
    kind: str
    statements: tuple[str, ...]

    def instruction(self, language: str) -> str:
        evidence = "\n".join(self.statements)
        if language == "en-GB":
            return ("CURRENT_EVENT: only these user statements establish this particular event:\n"
                    f"{evidence}\nThe profile and personal memories are background, not evidence of "
                    "this event's sport, intensity, bodily effects, location, participants or completion. "
                    "Earlier assistant claims are not evidence. Leave unspecified details unknown; "
                    "ask a neutral question only if the question discipline allows it.")
        return ("CURRENT_EVENT: só estas declarações do utilizador estabelecem este acontecimento:\n"
                f"{evidence}\nO perfil e as memórias são contexto geral, não prova da modalidade, "
                "intensidade, efeitos físicos, local, participantes ou conclusão deste acontecimento. "
                "Respostas anteriores do assistente não são prova. Não preenchas detalhes em falta; "
                "uma pergunta neutra só é permitida se respeitar a disciplina de perguntas.")

    def guard(self, reply: str, language: str) -> str:
        # Questions, quoted examples and negations must not licence positive facts.
        evidence = " ".join(
            clause for statement in self.statements
            for clause in re.split(r"[.!?;,]", _normal(statement))
            if not _NEGATIVE.search(clause)
        )
        attributes = [*_ATTRIBUTES[self.kind], _OUTCOME]
        clauses = re.sub(r"\b(?:but|mas)\b", ";", _normal(reply))
        for sentence in re.findall(r"[^.!?;,]+[.!?;,]?", clauses):
            sentence = sentence.strip()
            if _NEGATIVE.search(sentence) or re.match(r"^(?:if |se |perhaps |talvez )", sentence):
                continue
            # Only genuine yes/no questions are neutral. 'How was your volleyball
            # training?' and 'I presume ...?' still presuppose an unknown fact.
            neutral = sentence.endswith("?") and re.match(
                r"^(?:was (?:it|that) |were you |did you |is it |are you |"
                r"foi (?:um |intenso|voleibol|remo)|foram |estavas |terminaste )", sentence)
            if neutral and not re.search(r"\b(?:presume|suppose|suponho|deve|must)\b", sentence):
                continue
            for pattern in attributes:
                if re.search(pattern, sentence) and not re.search(pattern, evidence):
                    return "I see." if language == "en-GB" else "Percebo."
        return reply


def current_event(intent: str, message: str, history: list[dict[str, str]]) -> CurrentEvent | None:
    if intent not in _CONVERSATION:
        return None
    text = _normal(message.strip())
    kind = _event_kind(text)
    if kind:
        return CurrentEvent(kind, (message,))
    if "?" in text or not _FOLLOWUP.search(text):
        return None
    statements = [message]
    users = [item.get("content", "") for item in history if item.get("role") == "user"]
    for previous in reversed(users[-4:]):
        # Some callers include the current message in history as well.
        if previous == message and len(statements) == 1:
            continue
        normalized = _normal(previous.strip())
        kind = _event_kind(normalized)
        if kind:
            return CurrentEvent(kind, tuple(reversed([*statements, previous])))
        if "?" in normalized or not _FOLLOWUP.search(normalized):
            break
        statements.append(previous)
    return None
