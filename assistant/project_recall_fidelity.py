"""Bounded factual checks for project recall, not a general semantic verifier.

Only explicitly recognised predicates become protected facts. Unknown domains
are not translated by guessing. Original records remain evidence, never receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


def _normal(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c)).replace("’", "'")


@dataclass(frozen=True)
class ProtectedFact:
    kind: str
    value: str
    pattern: str
    pt: str
    en: str
    contradiction: str = "(?!)"


# Closed bilingual vocabulary: no open-ended translation of personal evidence.
_PURPOSES = (
    (r"\b(?:regatas|regattas?)\b", "regattas", "gerir regatas", "manage regattas"),
    (r"inscricoes em eventos|event registrations?", "registrations", "gerir inscri\u00e7\u00f5es em eventos", "manage event registrations"),
    (r"agendar consultas|schedul\w* (?:appointments|consultations)", "appointments", "agendar consultas", "schedule appointments"),
    (r"inventario de equipamento|equipment inventory|inventory of equipment", "inventory", "organizar o invent\u00e1rio de equipamento", "keep an equipment inventory"),
    (r"catalogo de fotografias|photograph\w* catalog(?:ue)?|catalog(?:ue)? of photo\w*", "photographs", "catalogar fotografias", "catalogue photographs"),
    (r"diario de viagens|travel diary", "travel_diary", "manter um di\u00e1rio de viagens", "keep a travel diary"),
    (r"aplicacao de notas|note(?:s|-taking)? (?:app|application)|application for (?:taking )?notes", "notes", "organizar notas", "organise notes"),
)

_STATES = (
    (r"arquitetura.*(?:desenh|designed)|desenhei a arquitetura", "architecture", r"(?:arquitetura|architecture).*(?:desenh|designed)",
     "a arquitetura j\u00e1 est\u00e1 desenhada", "the architecture is already designed", "(?!)"),
    (r"nao (?:comecei|comecaste|iniciei).*implement|implementation (?:has not|hasn't) (?:started|begun)", "implementation",
     r"(?:nao .*?(?:comec|inici).*?implement|implement\w*.*?(?:nao|not|hasn't|haven't).*?(?:comec|inici|start|beg)|haven't .*?(?:start|beg).*?implement)",
     "ainda n\u00e3o come\u00e7aste a implementar", "you haven't started implementation yet",
     r"(?:finished|completed) (?:the )?implementation|implement\w* (?:ja )?(?:terminou|acabou|is complete)"),
    (r"validacao.*nao terminou|validation.*(?:not|hasn't).*complet", "validation",
     r"(?:validacao|validation).*(?:nao|not|hasn't|pending|pendente|ongoing|incomplete)|nao terminou a validacao",
     "a valida\u00e7\u00e3o continua por concluir", "validation is still unfinished", r"validation is complete\b"),
    (r"testes.*nao terminou|testing.*(?:not|hasn't).*(?:conclud|complet)", "testing",
     r"(?:testes|testing).*(?:nao|not|hasn't|unfinished|pending)",
     "os testes ainda est\u00e3o por concluir", "testing is still unfinished", r"testing is complete\b"),
    (r"entrega foi adiada|delivery.*postponed", "delivery_postponed", r"(?:entrega.*adiad|delivery.*postponed)",
     "a entrega ficou adiada", "delivery has been postponed", "(?!)"),
    (r"nao entreguei|(?:haven't|have not) (?:yet )?(?:delivered|handed)", "not_delivered",
     r"(?:nao.*entreg|(?:not|haven't|hasn't).*?(?:deliver|hand)|ainda.*por entregar)",
     "ainda n\u00e3o o entregaste ao cliente", "you have not delivered it to the client yet", "(?!)"),
    (r"orcamento.*nao foi aprovado|budget.*(?:not|hasn't).*approved", "budget_approval",
     r"(?:orcamento|budget).*(?:nao|not|hasn't).*aprov|budget.*(?:not|hasn't).*approved",
     "o or\u00e7amento ainda espera aprova\u00e7\u00e3o", "the budget has not been approved yet", r"\bapproved budget\b|\borcamento aprovado\b"),
    (r"(?:decidir|deciding) (?:por onde|where to) (?:comecar|begin|start)", "next_step",
     r"(?:decid|ponder|unsure).*(?:comecar|begin|start)",
     "ainda est\u00e1s a decidir por onde come\u00e7ar", "you are still deciding where to begin", "(?!)"),
)


@dataclass(frozen=True)
class ProjectRecallContract:
    project: str
    facts: tuple[ProtectedFact, ...]
    numbers: frozenset[str] = frozenset()
    unresolved: bool = False
    original_records: tuple[str, ...] = ()

    def context(self) -> list[dict[str, str]]:
        return [dict(kind=f.kind, value=f.value) for f in self.facts]

    def check(self, reply: str) -> tuple[str, ...]:
        text = _normal(reply)
        reasons = []
        if self.unresolved or not any(f.kind == "purpose" for f in self.facts):
            return ("unsupported_domain",)
        if set(re.findall(r"\b\d+\b", text)) - self.numbers:
            reasons.append("unsupported_number")
        if re.search(r"\b(?:alterei|mudei|entreguei|comecei|i (?:have |had )?(?:changed|delivered|started)|i've (?:changed|delivered|started))\b", text):
            reasons.append("speaker_attribution")
        if re.search(r"[{}\n]|\b(?:confidence|retrieved_records|personal_model|source=)\b", text):
            reasons.append("technical_inventory")
        if "?" in text:
            reasons.append("unrequested_question")
        if any(len(record) > 32 and _normal(record) in text for record in self.original_records):
            reasons.append("literal_record")
        for fact in self.facts:
            if not re.search(fact.pattern, text) or re.search(fact.contradiction, text):
                reasons.append(fact.kind)
        purpose = next(f for f in self.facts if f.kind == "purpose")
        if re.search(r"(?:not|nao) (?:an? |uma? |para |for |manage\w* |gerir )+[^.;]*(?:" + purpose.pattern + ")", text):
            reasons.append("negated_purpose")
        if any(f.kind == "implementation" for f in self.facts) and re.search(
                r"(?:you (?:have )?(?:started|begun)|ja comecaste).*implement", text):
            reasons.append("implementation_contradiction")
        if purpose.value == "regattas" and re.search(r"waterway|water management|sailing|rowing|vias navegaveis|\b(?:rios|vela|remo)\b", text):
            reasons.append("unsupported_domain_detail")
        if any(f.kind == "next_step" for f in self.facts) and re.search(r"dificuldade|difficulty|struggling", text):
            reasons.append("unsupported_personal_inference")
        return tuple(dict.fromkeys(reasons))

    def fallback(self, language: str) -> str:
        english = language == "en-GB"
        purpose = next((f for f in self.facts if f.kind == "purpose"), None)
        if purpose is None or self.unresolved:
            return (f"I remember discussing {self.project}, but I can't reliably summarise those details just now."
                    if english else f"Lembro-me de falarmos do {self.project}, mas neste momento n\u00e3o consigo resumir esses detalhes com seguran\u00e7a.")
        opening = (f"From what you've told me, {self.project} is intended to {purpose.en}." if english else
                   f"Pelo que me contaste, o {self.project} foi pensado para {purpose.pt}.")
        clauses = [(f.en if english else f.pt) for f in self.facts if f.kind != "purpose"]
        if not clauses:
            return opening
        # Join interpreted predicates, not the source records or their metadata.
        continuation = "; ".join(clauses)
        return opening + " " + continuation[0].upper() + continuation[1:] + "."


def build_contract(project: str, records: list[dict]) -> ProjectRecallContract:
    originals = [str(record["text"]) for record in records]
    texts = [_normal(text) for text in originals]
    joined = "\n".join(texts)
    unresolved = bool(re.search(r"\b(?:talvez|maybe|perhaps|possivelmente)\b|\bnao (?:e|gere)\b[^.;\n]*(?:aplicacao|portal|regatas)|\bnot an? (?:app|portal)"
                                r"|arquitetura[^.;\n]*nao[^.;\n]*desenh", joined))
    purpose = None
    for text in texts:
        # A rejected former purpose must not replace the new positive one.
        positive = re.split(r",?\s+(?:nao|not|rather than) (?:um |uma |a )", text)[0]
        matches = [(m.start(), item) for item in _PURPOSES for m in re.finditer(item[0], positive)]
        if matches:
            _, (pattern, value, pt, en) = max(matches, key=lambda match: match[0])
            purpose = ProtectedFact("purpose", value, pattern, pt, en)
        elif re.search(r"mudei o objetivo|changed (?:its|the) (?:purpose|objective)|agora (?:e|trata)|now (?:is|handles)", positive):
            purpose = None  # A new unknown domain must not revive the old one.
    facts = [purpose] if purpose else []
    for source, kind, pattern, pt, en, contradiction in _STATES:
        if re.search(source, joined):
            facts.append(ProtectedFact(kind, en, pattern, pt, en, contradiction))
    name_pattern = r"(?:respons[a\u00e1]vel (?:[e\u00e9]|is)|person responsible is) (?:a |o )?([\w-]+)"
    name = re.search(name_pattern, "\n".join(originals), re.I)
    if name:
        value = name.group(1)
        facts.append(ProtectedFact("responsible", value, r"\b" + re.escape(_normal(value)) + r"\b",
                                   f"a pessoa respons\u00e1vel \u00e9 {value}", f"the person responsible is {value}"))
    budgets = list(re.finditer(r"(?:orcamento|budget)(?: e| is)?(?: de| of)? (\d+) (?:euros|eur)\b", joined))
    unresolved |= len({m.group(1) for m in budgets}) > 1
    budget = budgets[-1] if budgets else None
    if budget:
        value = budget.group(1)
        facts.append(ProtectedFact("budget", value + " EUR", rf"\b{value}\s*(?:euros|eur)\b",
                                   f"o or\u00e7amento previsto \u00e9 de {value} euros", f"the planned budget is {value} euros"))
    months = "janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro".split()
    english_months = "January February March April May June July August September October November December".split()
    date = re.search(r"(?:prazo|deadline).*?\b(\d{1,2}) de (" + "|".join(months) + r")\b", joined)
    if date:
        day, month = date.groups()
        en_month = english_months[months.index(month)]
        pattern = rf"\b(?:{day}(?:st|nd|rd|th)? (?:(?:de|of) )?(?:{month}|{en_month.lower()})|{en_month.lower()} {day}(?:st|nd|rd|th)?)\b"
        facts.append(ProtectedFact("deadline", f"{day} {en_month}", pattern,
                                   f"o prazo \u00e9 {day} de {month}", f"the deadline is {day} {en_month}"))
    if re.search(r"nao defini.*orcamento.*(?:data de entrega|prazo).*linguagem", joined):
        facts.append(ProtectedFact("unknowns", "budget, deadline, programming language unspecified",
            r"(?:nao|not|haven't|yet to).*(?:defin|decid|finalis).*(?:orcamento|budget).*(?:entrega|prazo|date|deadline).*(?:linguagem|language)",
            "ainda n\u00e3o definiste or\u00e7amento, data de entrega nem linguagem de programa\u00e7\u00e3o",
            "you have not decided on a budget, delivery date or programming language"))
    return ProjectRecallContract(project, tuple(facts), frozenset(re.findall(r"\b\d+\b", joined)), unresolved, tuple(originals))
