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
_DAY_REPORT = re.compile(r"^(?:foi um dia|o meu dia|it was a (?:\w+ )?day|my day)\b")
_DAY_SELF_ACTION = re.compile(
    r"^(?:hoje |today )?(?:eu )?(?:joguei|treinei|trabalhei|toquei|"
    r"i (?:played|trained|worked))\b")
_DAY_ASSERTION = re.compile(
    r"\b(?:you (?:played|trained|worked|went|were)|jogaste|treinaste|trabalhaste|"
    r"foste|estiveste|your .*(?:training|session)|teu treino|"
    r"day for|dia para|working from home made)\b")
_DAY_SESSION = re.compile(r"\b(?:your (?:\w+ ){0,5}(?:session|training)|tua sessao|teu treino)\b")


def _day_evidence(statement: str) -> str:
    text = _normal(_relation_text(statement))
    if "?" in statement or re.search(r"\b(?:if|se|maybe|talvez)\b", text):
        return ""
    return " ".join(
        clause.strip() for clause in re.split(r"[.!?;,]", text)
        if _DAY_SELF_ACTION.search(clause.strip())
        and not _NEGATIVE.search(clause)
        and not re.search(r"\b(?:ontem|yesterday|if|se|maybe|talvez)\b", clause)
    )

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


def _project_labels(text: str) -> set[str]:
    word = r"(?!(?:the|my|your|that|for|of|on|in|with|about)\b)[\w-]+"
    before = list(re.finditer(rf"\b(?:my|your|the|that) ({word}(?: {word}){{0,3}}) project\b", text))
    labels = [match[1] for match in before]
    # In 'the Atlas project also ...', 'also' is a predicate, not a second name.
    labels += [match[1] for match in re.finditer(r"\b(?:projeto|projecto|project)\s*(?::\s*|\s+(?:(?:de|do|da|called|named) )?)([\w-]+)", text)
               if not any(prefix.start() <= match.start() < prefix.end() for prefix in before)]
    return {label for label in labels if label not in {
        "is", "was", "e", "era", "de", "of", "for", "para", "a", "the", "my", "your", "meu", "teu",
        "going", "coming", "progressing", "doing", "on", "in", "with", "about", "to", "at",
    }}


def guard_project_question(reply: str, evidence: list[str], language: str) -> str:
    """Reject bounded named-project presuppositions, not open discovery questions."""
    sentences = re.findall(r"[^.!?]+[.!?]?", reply)
    if not any(part.endswith("?") and _project_labels(_normal(part)) for part in sentences):
        return reply
    known = set()
    for item in evidence:
        for clause in re.findall(r"[^.!?;\n]+[.!?;\n]?", _normal(_relation_text(item))):
            if clause.endswith("?") or re.search(
                r"\b(?:talvez|perhaps|maybe|if|se|nao tenho|nao existe|nao e (?:o )?meu|"
                r"don't have|do not have|i have no|not my|doesn't exist|does not exist)\b", clause
            ):
                continue
            # An owned project or an explicit project description, not a degree,
            # a proposed question or a third party's project.
            if re.search(r"\b(?:meu projeto|meu projecto|my (?:\w+ ){0,4}project|tenho|i have|"
                         r"estou a (?:desenvolver|trabalhar)|i(?: am|'m) (?:developing|working))\b", clause) or re.match(
                r"^[\s*-]*(?:(?:o|the) )?(?:projeto|projecto|project)\b", clause
            ):
                known.update(_project_labels(clause))
    kept = []
    changed = False
    for sentence in sentences:
        text = _normal(sentence.strip())
        labels = _project_labels(text)
        discovery = re.match(
            r"^(?:do you have |are you working on (?:any |an? )|tens |estas a trabalhar num |"
            r"would you |gostavas |if |se |perhaps |talvez )", text)
        generic = (re.search(r"\b(?:um|uma|num|numa) (?:projeto|projecto)\b", text)
                   and not re.search(r"\b(?:continuas|avancaste|teu|tua|your|still)\b", text))
        if sentence.endswith("?") and labels and not discovery and not generic and not labels.issubset(known):
            changed = True
            continue
        kept.append(sentence.strip())
    return (" ".join(kept) or ("I see." if language == "en-GB" else "Percebo.")) if changed else reply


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
        sentences = re.findall(r"[^.!?]+[.!?]?", reply)
        if len(sentences) > 1:
            prefix = []
            for sentence in sentences:
                if self.guard(sentence, language) != sentence:
                    safe = " ".join(prefix)
                    wrong_language = (language == "en-GB" and re.search(r"\b(?:que bom|percebo|bem-vindo)\b", _normal(safe))) or (
                        language != "en-GB" and re.search(r"\b(?:welcome back|glad it|i see)\b", _normal(safe)))
                    return safe if safe and not wrong_language else ("I see." if language == "en-GB" else "Percebo.")
                prefix.append(sentence.strip())
            return reply
        # Questions, quoted examples and negations must not licence positive facts.
        evidence = " ".join(
            clause for statement in self.statements
            for clause in re.split(r"[.!?;,]", _normal(statement))
            if not _NEGATIVE.search(clause)
        )
        if self.kind == "day":
            evidence = " ".join(_day_evidence(statement) for statement in self.statements)
            attributes = [*_ATTRIBUTES["training"][:4], *_ATTRIBUTES["work"]]
        else:
            attributes = [*_ATTRIBUTES[self.kind], _OUTCOME]
        clauses = re.sub(r"\b(?:but|mas)\b", ";", _normal(reply))
        for sentence in re.findall(r"[^.!?;,]+[.!?;,]?", clauses):
            sentence = sentence.strip()
            if _NEGATIVE.search(sentence) or re.match(r"^(?:if |se |perhaps |talvez )", sentence):
                continue
            if self.kind == "day":
                # Habits, invitations and genuine questions are not event assertions.
                neutral_day_question = sentence.endswith("?") and re.match(
                    r"^(?:did |was |were |jogaste |treinaste |trabalhaste |tiveste )", sentence)
                if (not (_DAY_ASSERTION.search(sentence) or _DAY_SESSION.search(sentence)) or neutral_day_question
                        or sentence.startswith("maybe ")):
                    continue
                if _DAY_SESSION.search(sentence) and not evidence:
                    return "I see." if language == "en-GB" else "Percebo."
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
    if "?" not in text and _DAY_REPORT.search(text):
        statements = [message]
        for item in reversed(history[-8:]):
            if item.get("role") != "user" or item.get("content") == message:
                continue
            previous = item.get("content", "")
            # Only explicit same-day reports can bridge a daily check-in; never habits.
            if not re.search(r"\b(?:hoje|today)\b", _normal(previous)) or not _day_evidence(previous):
                break
            statements.insert(0, previous)
        return CurrentEvent("day", tuple(statements))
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
