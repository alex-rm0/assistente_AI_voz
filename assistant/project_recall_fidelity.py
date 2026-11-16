"""Bounded factual checks for project recall, not a general semantic verifier.

Only explicitly recognised predicates become protected facts. Unknown domains
are not translated by guessing. Original records remain evidence, never receipts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    detail: str = ""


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

# These are the two specialisations already checked by the guard, not new domains.
_REGATTA_DETAILS = (
    (r"\b(?:regatas? de vela|sailing (?:regattas?|races?)|sailboat races?)\b", "sailing", "gerir regatas de vela", "manage sailing regattas"),
    (r"\b(?:regatas? de remo|rowing (?:regattas?|races?))\b", "rowing", "gerir regatas de remo", "manage rowing regattas"),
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

_MONTHS = "janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro".split()
_EN_MONTHS = "January February March April May June July August September October November December".split()
_REVISION = r"\b(?:corrig\w*|alter\w*|ajust\w*|revis\w*|correct\w*|chang\w*|updat\w*|agora|now)\b"
_STARTED = r"(?:ja (?:comecei|comecaste)|(?:i|you|we|it) (?:have |has |already )?(?:started|begun)|(?:i've|you've) (?:already )?(?:started|begun)).*implement"
_ATTRIBUTE_LABELS = {"budget": r"orcamento|budget|\beuros\b|\beur\b",
                     "deadline": r"prazo|deadline|data de entrega|delivery date",
                     "architecture": r"arquitetura|architecture"}
_HEDGED = r"talvez|maybe|perhaps|tentative|unconfirm|uncertain|por (?:confirmar|decidir)|nao (?:esta |foi |esta ainda )?(?:confirm|decid|defin|desenh)|(?:not|haven't|hasn't).*(?:decid|confirm|defin|design)|yet to (?:decid|confirm|defin)|still (?:undecided|uncertain)|no (?:budget|deadline|delivery date) (?:is |has been )?(?:set|defined)"


def _uncertainty_scope(texts: list[str]) -> tuple[bool, set[str]]:
    purpose_uncertain, attributes = False, set()
    for text in texts:
        for clause in re.split(r"[.;!?\n]", text):
            if re.search(r"arquitetura.*nao.*desenh|architecture.*not.*designed", clause):
                attributes.add("architecture")
            if not re.search(_HEDGED, clause) and not re.search(r"\b(?:possivelmente|might|could)\b", clause):
                continue
            fields = {kind for kind, pattern in _ATTRIBUTE_LABELS.items() if re.search(pattern, clause)}
            attributes.update(fields)
            if not fields and (any(re.search(item[0], clause) for item in _PURPOSES)
                               or re.search(r"seja|sirva|might be|could be", clause)):
                purpose_uncertain = True
    return purpose_uncertain, attributes


def _named_references(records: tuple[str, ...], project: str) -> set[str]:
    excluded = {_normal(project), "project", "projeto", "projecto", "eur", *_MONTHS,
                *(month.lower() for month in _EN_MONTHS)}
    names = set()
    for record in records:
        for sentence in re.split(r"[.!?\n]", record):
            words = re.findall(r"\b[^\W\d_][\w-]{2,}\b", sentence)
            names.update(_normal(word) for word in words[1:]
                         if word[0].isupper() and _normal(word) not in excluded)
    return names


def is_project_update(text: str) -> bool:
    text = _normal(text)
    return bool(re.search(_STARTED, text) or re.search(_STATES[1][0], text) or
                (re.search(_REVISION, text) and re.search(r"orcamento|budget|prazo|deadline|responsavel|person responsible", text)))


def _responsible_fact(text: str) -> ProtectedFact | None:
    if re.search(r"\b(?:talvez|maybe|perhaps|se|if)\b|\?", _normal(text)):
        return None
    role = r"(?:respons[a\u00e1]vel|person responsible)"
    present = r"(?:[e\u00e9]|is)"
    pattern = (
        role + r"(?:\s+" + present + r"|\s*:\s*" + present
        + r"|\s+(?:era|was)\s+[^.;!?\n]+?\s+(?:mas agora|but now)\s+" + present + r")\s+"
        r"(?:a |o )?([^\n.,;:!?()]+?)"
        r"(?=\s+(?:e|and)\s+(?:a|o|the)\b|\s+(?:com|with)\s+(?:an? )?[^\W\d_]\b"
        r"|\s+(?:n[a\u00e3]o|not)\b|[\n.,;:!?()]|$)"
    )
    matches = list(re.finditer(pattern, text, re.I))
    if not matches:
        return None
    value = " ".join(matches[-1].group(1).strip(' \t"\u00ab\u00bb\u201c\u201d').split())
    if not value:
        return None
    name_pattern = r"\b" + r"\s+".join(re.escape(_normal(word)) for word in value.split()) + r"\b"
    return ProtectedFact("responsible", value, name_pattern,
                         f"a pessoa respons\u00e1vel \u00e9 {value}", f"the person responsible is {value}")


def _budget_fact(value: str) -> ProtectedFact:
    return ProtectedFact("budget", value + " EUR", rf"\b{value}\s*(?:euros|eur)\b",
                         f"o or\u00e7amento previsto \u00e9 de {value} euros", f"the planned budget is {value} euros")


def _deadline_fact(day: str, month: str) -> ProtectedFact:
    en_month = _EN_MONTHS[_MONTHS.index(month)]
    pattern = rf"\b(?:{day}(?:st|nd|rd|th)? (?:(?:de|of) )?(?:{month}|{en_month.lower()})|{en_month.lower()} {day}(?:st|nd|rd|th)?)\b"
    return ProtectedFact("deadline", f"{day} {en_month}", pattern,
                         f"o prazo \u00e9 {day} de {month}", f"the deadline is {day} {en_month}")


def _uncertain_attribute(kind: str) -> ProtectedFact:
    pt, en = {"budget": ("o valor atual do or\u00e7amento est\u00e1 por confirmar", "the current budget is unconfirmed"),
              "deadline": ("a data de entrega atual est\u00e1 por confirmar", "the current delivery date is unconfirmed"),
              "architecture": ("o estado da arquitetura est\u00e1 por confirmar", "the architecture's status is unconfirmed")}[kind]
    return ProtectedFact(kind, "unconfirmed", _HEDGED, pt, en)


def _apply_user_updates(facts: list[ProtectedFact], records: list[dict]) -> list[ProtectedFact]:
    current = {fact.kind: fact for fact in facts}
    retired_names = set()
    # Only ordered user turns may override the snapshot. Untimestamped generated
    # summaries appearing after the history are not newer user corrections.
    users = [(index, r) for index, r in enumerate(records)
             if r.get("source", "CONVERSATION_HISTORY") == "CONVERSATION_HISTORY"]
    users.sort(key=lambda item: item[1].get("turn_id", item[0]))
    for _, record in users:
        text = _normal(record["text"])
        if re.search(r"\b(?:talvez|maybe|perhaps)\b|\?|\b(?:se|if)\b", text):
            continue
        responsible = _responsible_fact(record["text"])
        if responsible:
            previous = current.get("responsible")
            if previous and previous.pattern != responsible.pattern:
                retired_names.add(previous.pattern)
            current["responsible"] = responsible
        started = list(re.finditer(_STARTED, text))
        not_started = list(re.finditer(_STATES[1][0], text))
        if not_started and (not started or not_started[-1].start() > started[-1].start()):
            _, kind, pattern, pt, en, contradiction = _STATES[1]
            current[kind] = ProtectedFact(kind, en, pattern, pt, en, contradiction)
        elif started:
            current["implementation"] = ProtectedFact("implementation", "implementation has started",
                r"implementation (?:has |already )?started|implementacao (?:ja )?comecou|you(?:'ve| have)? (?:already )?(?:started|begun) implement|ja comecaste a implement",
                "a implementa\u00e7\u00e3o j\u00e1 come\u00e7ou", "implementation has started",
                r"you (?:haven't|have not) (?:yet )?(?:started|begun).*implement|nao comecaste.*implement|implementation (?:has not|hasn't) (?:yet )?(?:started|begun)")
        for kind, label in (("budget", r"orcamento|budget"), ("deadline", r"prazo|deadline")):
            if not re.search(label, text) or not re.search(_REVISION, text):
                continue
            # Discard the old attribute even when the new value cannot be parsed.
            current.pop("unknowns", None)  # The old compound denial is no longer true as a whole.
            current[kind] = _uncertain_attribute(kind)
            positive = re.split(r"\b(?:nao|not)\b", text)[0]
            target = re.search(r"(?:para|\bto|agora (?:e|sao)|now (?:is|at))\s+(.*)", positive)
            if target is None:
                continue
            if kind == "budget":
                amount = re.match(r"(\d+)\s+(?:euros|eur)\b", target[1])
                if amount:
                    current[kind] = _budget_fact(amount[1])
            else:
                date = re.match(r"(\d{1,2}) (?:de )?(" + "|".join(_MONTHS + [m.lower() for m in _EN_MONTHS]) + r")\b", target[1])
                if date:
                    day, month = date.groups()
                    month = _MONTHS[([m.lower() for m in _EN_MONTHS].index(month))] if month not in _MONTHS else month
                    if 1 <= int(day) <= 31:
                        current[kind] = _deadline_fact(day, month)
    if "responsible" in current and retired_names:
        responsible = current["responsible"]
        # Do not reject a legitimate current full name containing a former short name.
        stale = [pattern for pattern in sorted(retired_names) if not re.search(pattern, _normal(responsible.value))]
        current["responsible"] = replace(responsible, contradiction="|".join(stale) or "(?!)")
    return list(current.values())


@dataclass(frozen=True)
class ProjectRecallContract:
    project: str
    facts: tuple[ProtectedFact, ...]
    numbers: frozenset[str] = frozenset()
    unresolved: bool = False
    original_records: tuple[str, ...] = ()
    retired_purposes: frozenset[str] = frozenset()

    def context(self) -> list[dict[str, str]]:
        return [dict(kind=f.kind, value=f.value, **({"detail": f.detail} if f.detail else {})) for f in self.facts]

    def check(self, reply: str, *, require_all: bool = True) -> tuple[str, ...]:
        text = _normal(reply)
        reasons = []
        if self.unresolved:
            return ("unconfirmed_purpose",)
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
            if fact.value == "unconfirmed":
                clauses = [clause for clause in re.split(r"[.;!?\n]", text)
                           if re.search(_ATTRIBUTE_LABELS[fact.kind], clause)]
                if any(not re.search(_HEDGED, clause) for clause in clauses):
                    reasons.append(fact.kind)
            elif (require_all and not re.search(fact.pattern, text)) or re.search(fact.contradiction, text):
                reasons.append(fact.kind)
        purpose = next((f for f in self.facts if f.kind == "purpose"), None)
        if purpose is None:
            if any(re.search(pattern, text) and value in self.retired_purposes
                   for pattern, value, _, _ in _PURPOSES):
                reasons.append("unsupported_domain")
            names = _named_references(self.original_records, self.project)
            responsible = next((f for f in self.facts if f.kind == "responsible"), None)
            if responsible:
                for record in self.original_records:
                    old = _responsible_fact(record)
                    if old and old.value != responsible.value:
                        names.difference_update(_normal(word) for word in old.value.split())
            if any(not re.search(r"\b" + re.escape(name) + r"\b", text) for name in names):
                reasons.append("named_reference")
        if purpose and re.search(r"(?:not|nao) (?:an? |uma? |para |for |manage\w* |gerir )+[^.;]*(?:" + purpose.pattern + ")", text):
            reasons.append("negated_purpose")
        if any(f.kind == "implementation" and "haven't" in f.value for f in self.facts) and re.search(
                r"(?:you (?:have )?(?:started|begun)|ja comecaste).*implement", text):
            reasons.append("implementation_contradiction")
        if purpose and purpose.value == "regattas":
            if (re.search(r"waterway|water management|river management|vias navegaveis|\brios\b", text)
                    or any(re.search(pattern, text) and detail != purpose.detail
                           for pattern, detail, _, _ in _REGATTA_DETAILS)):
                reasons.append("unsupported_domain_detail")
        if any(f.kind == "next_step" for f in self.facts) and re.search(r"dificuldade|difficulty|struggling", text):
            reasons.append("unsupported_personal_inference")
        return tuple(dict.fromkeys(reasons))

    def resolve(self, reply: str, language: str) -> tuple[str, str]:
        reasons = self.check(reply)
        if not reasons:
            return reply, "accepted" if any(f.kind == "purpose" for f in self.facts) else "accepted_partial"
        if "unsupported_domain" in reasons or "named_reference" in reasons:
            return self.fallback(language), "fallback"
        # Keep a safe prefix; later sentences may refer back to a removed claim.
        # An unrecognised purpose is a coverage limit, not a contradiction.
        sentences = re.split(r"(?<=[.!?])\s+|\n+", reply.strip(' "\u201c\u201d'))
        prefix = []
        for sentence in sentences:
            if not sentence.strip():
                continue
            if self.check(sentence, require_all=False):
                break
            prefix.append(sentence)
        candidate = " ".join(prefix)
        require_all = any(f.kind == "purpose" for f in self.facts)
        # A split at a title may leave a valid fact followed by "not Ms.".
        # Do not return that fragment: the grounded fallback is already complete.
        cut_at_title = re.search(r"\b(?:sr|sra|dr|dra|prof|profa|eng|enga|mr|mrs|ms)\.$", candidate, re.I)
        if candidate and not cut_at_title and not self.check(candidate, require_all=require_all):
            return candidate, "filtered"
        return self.fallback(language), "fallback"

    def fallback(self, language: str) -> str:
        english = language == "en-GB"
        purpose = next((f for f in self.facts if f.kind == "purpose"), None)
        clauses = [(f.en if english else f.pt) for f in self.facts if f.kind != "purpose"]
        if (purpose is None or self.unresolved) and not clauses:
            return (f"I remember discussing {self.project}, but I can't reliably summarise those details just now."
                    if english else f"Lembro-me de falarmos do {self.project}, mas neste momento n\u00e3o consigo resumir esses detalhes com seguran\u00e7a.")
        if purpose is None or self.unresolved:
            opening = (f"From what you've told me about {self.project}, " if english else
                       f"Pelo que me contaste sobre o {self.project}, ")
            return opening + "; ".join(clauses) + "."
        opening = (f"From what you've told me, {self.project} is intended to {purpose.en}." if english else
                   f"Pelo que me contaste, o {self.project} foi pensado para {purpose.pt}.")
        if not clauses:
            return opening
        # Join interpreted predicates, not the source records or their metadata.
        continuation = "; ".join(clauses)
        return opening + " " + continuation[0].upper() + continuation[1:] + "."


def build_contract(project: str, records: list[dict]) -> ProjectRecallContract:
    originals = [str(record["text"]) for record in records]
    texts = [_normal(text) for text in originals]
    joined = "\n".join(texts)
    unresolved, uncertain_attributes = _uncertainty_scope(texts)
    unresolved |= bool(re.search(r"\bnao (?:e|gere)\b[^.;\n]*(?:aplicacao|portal|regatas)|\bnot an? (?:app|portal)", joined))
    purpose = None
    retired_purposes = set()
    for text in texts:
        # A rejected former purpose must not replace the new positive one.
        positive = re.split(r",?\s+(?:nao|not|rather than) (?:um |uma |a )", text)[0]
        matches = [(m.start(), item) for item in _PURPOSES for m in re.finditer(item[0], positive)]
        if matches:
            _, (pattern, value, pt, en) = max(matches, key=lambda match: match[0])
            detail = ""
            if value == "regattas":
                for detail_pattern, detail_value, detail_pt, detail_en in _REGATTA_DETAILS:
                    if re.search(detail_pattern, positive):
                        pattern, detail, pt, en = detail_pattern, detail_value, detail_pt, detail_en
                        break
            purpose = ProtectedFact("purpose", value, pattern, pt, en, detail=detail)
        elif re.search(r"mudei o objetivo|changed (?:its|the) (?:purpose|objective)|agora trata|now handles", positive):
            if purpose:
                retired_purposes.add(purpose.value)
            purpose = None  # A new unknown domain must not revive the old one.
    facts = [purpose] if purpose else []
    for source, kind, pattern, pt, en, contradiction in _STATES:
        if re.search(source, joined):
            facts.append(ProtectedFact(kind, en, pattern, pt, en, contradiction))
    responsible = next((fact for text in originals if (fact := _responsible_fact(text))), None)
    if responsible:
        facts.append(responsible)
    budgets = list(re.finditer(r"(?:orcamento|budget)(?: e| is)?(?: de| of)? (\d+) (?:euros|eur)\b", joined))
    budget = budgets[-1] if budgets else None
    if budget:
        facts.append(_uncertain_attribute("budget") if len({m.group(1) for m in budgets}) > 1 else _budget_fact(budget[1]))
    date = re.search(r"(?:prazo|deadline).*?\b(\d{1,2}) de (" + "|".join(_MONTHS) + r")\b", joined)
    if date:
        facts.append(_deadline_fact(*date.groups()))
    if re.search(r"nao defini.*orcamento.*(?:data de entrega|prazo).*linguagem", joined):
        facts.append(ProtectedFact("unknowns", "budget, deadline, programming language unspecified",
            r"(?:nao|not|haven't|yet to).*(?:defin|decid|finalis).*(?:orcamento|budget).*(?:entrega|prazo|date|deadline).*(?:linguagem|language)",
            "ainda n\u00e3o definiste or\u00e7amento, data de entrega nem linguagem de programa\u00e7\u00e3o",
            "you have not decided on a budget, delivery date or programming language"))
        uncertain_attributes -= {"budget", "deadline"}  # Already covered by the compound fact.
    facts = [f for f in facts if f.kind not in uncertain_attributes]
    facts.extend(_uncertain_attribute(kind) for kind in sorted(uncertain_attributes))
    return ProjectRecallContract(project, tuple(_apply_user_updates(facts, records)), frozenset(re.findall(r"\b\d+\b", joined)),
                                 unresolved, tuple(originals), frozenset(retired_purposes))
