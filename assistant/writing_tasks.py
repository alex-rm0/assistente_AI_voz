"""Extract email details and prepare and validate writing tasks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from assistant.task_activity import _LEADING_ARTICLE_RE, _normalize_extracted_name
from assistant.text_matching import contains_any_phrase, normalize_for_matching as _normalize_text
from assistant.writing_continuity import email_content_fragment
from assistant.writing_corrections import extract_contextual_writing_recipient as _extract_contextual_writing_recipient

if TYPE_CHECKING:
    from assistant.conversation import ActiveTaskContext, PendingWritingTask


_WRITING_CLOCK = re.compile(r"\b(\d{1,2})[:h](\d{2})(?:[ \t]*(am|pm))?\b", re.I)


def _writing_clock_value(hour: str, minute: str, period: str = "") -> int | None:
    h, m = int(hour), int(minute)
    if m > 59 or h > 23 or (period and not 1 <= h <= 12):
        return None
    if period:
        h = h % 12 + (12 if period.lower() == "pm" else 0)
    return h * 60 + m


def _requested_writing_clock(instruction: str) -> int | None:
    text = _normalize_text(instruction)
    period_override = re.search(r"\b(?:escrevas|escreve|quero|use|change to|write)\s+(?:para\s+)?(am|pm)\b", text)
    values = set()
    for match in _WRITING_CLOCK.finditer(text):
        if re.search(r"\b(?:nao|not|em vez de|instead of)\s*$", text[:match.start()]):
            continue
        period = period_override[1] if period_override else match[3] or ""
        if not period and 1 <= int(match[1]) <= 12:
            suffix = text[match.end():]
            if re.match(r"\s*(?:da (?:noite|tarde)|at night|in the (?:evening|afternoon))\b", suffix):
                period = "pm"
            elif re.match(r"\s*(?:da manha|in the morning)\b", suffix):
                period = "am"
        value = _writing_clock_value(match[1], match[2], period)
        if value is not None:
            values.add(value)
    return next(iter(values)) if len(values) == 1 else None


_PT_NUMBER_WORDS = {
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "três": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
    "dez": 10,
}


def _extract_writing_batch_count(normalized_message: str) -> int:
    text = normalized_message.replace("-", " ").strip(" .,!?:;")
    match = re.search(r"\b(?:mais\s+)?(\d+|um|uma|dois|duas|tres|três|quatro|cinco|seis|sete|oito|nove|dez)\s+(?:emails?|e mails?|mails?|mensagens?)\b", text)
    if not match:
        return 1
    token = match.group(1)
    if token.isdigit():
        return max(1, int(token))
    return _PT_NUMBER_WORDS.get(token, 1)


def _is_writing_execute_confirmation(normalized_message: str) -> bool:
    text = normalized_message.strip(" .,!?:;")
    return contains_any_phrase(
        text,
        ("podes escrever", "podes redigir", "escreve", "redige", "podes", "sim", "avanca", "avança"),
    )


_RECIPIENT_ROLE_MARKERS = {
    "professor": "professor",
    "professora": "professor",
    "colega": "colleague",
    "cliente": "client",
    "patrocinador": "sponsor",
    "chefe": "manager",
    "orientador": "advisor",
}
_PURPOSE_MARKERS = {
    "data do exame": "ask_exam_date",
    "data de exame": "ask_exam_date",
    "qual sera a data do exame": "ask_exam_date",
    "qual será a data do exame": "ask_exam_date",
    "esclarecimentos": "request_clarification",
    "esclarecimento": "request_clarification",
    "duvidas": "request_clarification",
    "duvida": "request_clarification",
    "ajuda": "request_help",
    "reuniao": "schedule_meeting",
    "agradecer": "thanks",
}
# Bounded heuristic, not real NER (explicitly out of scope -- section 19/24):
# 1-4 consecutive capitalized words in the RAW (properly-cased) message --
# a bare single name ("é para a Maria") must match too, not just multi-word
# ones ("João Cardoso"), so a stopword filter (below) guards the
# single-word case instead of requiring 2+ words outright.
_NAME_RUN_RE = re.compile(r"\b([A-ZÀ-Ý][\wà-ÿ]*(?:\s+[A-ZÀ-Ý][\wà-ÿ]*){0,3})\b")
_NAME_STOPWORDS = {
    "e", "ok", "sim", "nao", "claro", "bom", "boa", "entao", "ja", "so", "ah", "bem", "ola", "obrigado", "obrigada",
    "vamos", "quero", "preciso", "ajuda", "escrever", "redigir", "preparar",
    # Section 1 (comma-less recipient parsing): "para o meu professor de X"
    # has no name at all -- without this, the relaxed name-before-role
    # pattern (_NAME_ROLE_COURSE_RE) would misread the possessive filler
    # "meu" itself as the recipient's name.
    "meu", "minha", "nosso", "nossa", "teu", "tua", "vosso", "vossa",
}


def _looks_like_name_candidate(candidate: str) -> bool:
    words = candidate.split()
    if len(words) >= 2:
        return True
    if not words:
        return False
    return _normalize_text(words[0]) not in _NAME_STOPWORDS


def _clean_course_text(course_text: str) -> str:
    return re.split(
        r"\s+e\s+(?:quero|preciso|gostava|vou|para|pedir|perguntar)\b",
        course_text.strip(" .,!?;:"),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" .,!?;:")


_COURSE_TEXT_RE = re.compile(
    r"(?:cadeira|disciplina|unidade curricular|curso)\s+(?:de\s+)?([A-ZÀ-Ýa-zà-ÿ0-9][\wà-ÿ ]*?)(?=[.,;]|$)",
    re.IGNORECASE,
)

# Section 2: real-world messages are often all-lowercase (voice-to-text),
# so the capitalized-word-run heuristic above (_NAME_RUN_RE) never fires --
# these three patterns recognize a name by POSITION relative to a role+
# "de <curso>" construct instead of by casing. Bounded, not real NER (the
# user explicitly asked for exactly these three phrasings, nothing heavier).
_ROLE_WORDS_ALT = "|".join(_RECIPIENT_ROLE_MARKERS.keys())
# Voice-to-text frequently drops commas entirely -- ", " and a plain space
# must both count as the same separator wherever a hard word ("de", the
# role word itself) already marks the real boundary unambiguously.
_SEP = r"(?:,\s*|\s+)"
_ROLE_COURSE_NAME_RE = re.compile(
    rf"\b(?:{_ROLE_WORDS_ALT})\s+de\s+([\wà-ÿ]+(?:\s+[\wà-ÿ]+)*?)\s*,\s*([\wà-ÿ]+(?:\s+[\wà-ÿ]+){{0,3}})(?=[.,;]|$)",
    re.IGNORECASE,
)
# No comma AND no "de"/role word between course and name to anchor the
# split -- the only structurally safe reading is "the last two words are
# the name" (a plain first+last name), so this variant is deliberately
# narrower than the comma form: it does NOT fire for a one-word trailing
# name (genuinely ambiguous whether that word is part of the course or the
# name -- "não inventar", left unresolved instead).
_ROLE_COURSE_NAME_NOCOMMA_RE = re.compile(
    rf"\b(?:{_ROLE_WORDS_ALT})\s+de\s+([\wà-ÿ]+(?:\s+[\wà-ÿ]+)*?)\s+([\wà-ÿ]+\s+[\wà-ÿ]+)(?=[.,;]|$)",
    re.IGNORECASE,
)
_ROLE_NAME_COURSE_RE = re.compile(
    rf"\b(?:{_ROLE_WORDS_ALT})\s+([\wà-ÿ]+(?:\s+[\wà-ÿ]+){{0,3}}?){_SEP}de\s+([\wà-ÿ]+(?:\s+[\wà-ÿ]+)*?)(?=[.,;]|$)",
    re.IGNORECASE,
)
_NAME_ROLE_COURSE_RE = re.compile(
    rf"\bpara\s+(?:o\s+|a\s+)?([\wà-ÿ]+(?:\s+[\wà-ÿ]+){{0,3}}?){_SEP}(?:{_ROLE_WORDS_ALT})\s+de\s+([\wà-ÿ]+(?:\s+[\wà-ÿ]+)*?)(?=[.,;]|$)",
    re.IGNORECASE,
)
# "sobre X" / "acerca de X" / "relativamente a X" / "em relação a X" --
# section 3: an explicit topic marker, extracted unconditionally (not just
# as a last-resort catch-all), so it fills the SAME turn a purpose marker
# ("esclarecimentos") is also found in.
_TOPIC_ABOUT_RE = re.compile(
    r"\b(?:sobre|acerca\s+de|relativamente\s+a|em\s+rela[cç][aã]o\s+a)\s+(.+)$",
    re.IGNORECASE,
)
# "esclarecimentos sobre uma matéria" -- "uma matéria" is a placeholder, not
# a real topic; a vague noun alone must NOT get locked in as the final
# topic, or a genuinely specific follow-up ("o pipeline gráfico, a fase de
# geometry processing") would never get a chance to fill the field (section
# 13's existing behavior, must keep working unchanged).
_VAGUE_TOPIC_WORDS = {"assunto", "coisa", "materia", "duvida", "duvidas", "questao", "tema", "topico", "ajuda", "esclarecimento", "esclarecimentos"}


def _extract_role_course_name(raw_text: str) -> dict[str, str]:
    for pattern, groups in (
        (_ROLE_COURSE_NAME_RE, ("course", "name")),
        (_ROLE_NAME_COURSE_RE, ("name", "course")),
        (_NAME_ROLE_COURSE_RE, ("name", "course")),
        (_ROLE_COURSE_NAME_NOCOMMA_RE, ("course", "name")),
    ):
        match = pattern.search(raw_text)
        if not match:
            continue
        captured = dict(zip(groups, (g.strip(" .,!?;:") for g in match.groups())))
        # "para o meu professor de X" -- the possessive filler "meu" would
        # otherwise get misread as the recipient's name by the relaxed
        # name-before-role pattern, which ALSO drags the real course words
        # into its own course capture. Reject this match entirely (not
        # just the bad name field) so a later, more specific pattern in
        # this same list (_ROLE_COURSE_NAME_NOCOMMA_RE) gets a chance to
        # parse the sentence correctly instead of locking in a half-wrong
        # course value.
        if captured.get("name") and not _looks_like_name_candidate(captured["name"]):
            continue
        role_match = re.search(rf"\b({_ROLE_WORDS_ALT})\b", raw_text, re.IGNORECASE)
        result: dict[str, str] = {}
        if role_match:
            result["role"] = _RECIPIENT_ROLE_MARKERS.get(role_match.group(1).lower(), "")
        for key, cleaned in captured.items():
            if cleaned:
                result[key] = _normalize_extracted_name(_clean_course_text(cleaned)) if key == "course" else _normalize_extracted_name(cleaned)
        return result
    return {}


def _extract_compose_email_fields(ctx: "ActiveTaskContext", raw_text: str, normalized_text: str, *, allow_unclassified_note: bool = True) -> list[str]:
    """Section 6/9: order-independent -- every detector below runs
    unconditionally against whatever text it's given, so one turn filling
    several fields at once ("é para o João Cardoso, professor de CGI...")
    works the same as info trickling in one fact per turn."""
    updated: list[str] = []
    allow_unclassified_note = email_content_fragment(ctx, raw_text, related=allow_unclassified_note)

    pattern_match = _extract_role_course_name(raw_text)
    if pattern_match.get("role") and not ctx.entities.get("recipientRole"):
        ctx.entities["recipientRole"] = pattern_match["role"]
        updated.append("recipientRole")
    if pattern_match.get("course") and not ctx.parameters.get("course"):
        ctx.parameters["course"] = pattern_match["course"]
        updated.append("course")
    if pattern_match.get("name") and not ctx.entities.get("recipient"):
        ctx.entities["recipient"] = pattern_match["name"]
        updated.append("recipient")

    course_span = None
    if not ctx.parameters.get("course"):
        course_match = _COURSE_TEXT_RE.search(raw_text)
        if course_match:
            course_text = course_match.group(1).strip()
            if course_text:
                ctx.parameters["course"] = _normalize_extracted_name(_clean_course_text(course_text))
                course_span = course_match.span(1)
                updated.append("course")
        else:
            relation_course_match = re.search(
                r"\b(?:professor|professora)\s+de\s+(.+?)(?=\s+e\s+(?:quero|preciso|gostava|vou|para|pedir|perguntar)\b|[,.;]|$)",
                raw_text,
                flags=re.IGNORECASE,
            )
            if relation_course_match:
                course_text = _normalize_extracted_name(_clean_course_text(relation_course_match.group(1)))
                if course_text:
                    ctx.parameters["course"] = course_text
                    updated.append("course")

    if not ctx.entities.get("recipientRole"):
        for marker, role in _RECIPIENT_ROLE_MARKERS.items():
            if marker in normalized_text:
                ctx.entities["recipientRole"] = role
                updated.append("recipientRole")
                break

    if not ctx.entities.get("recipient"):
        for match in _NAME_RUN_RE.finditer(raw_text):
            if course_span and match.start() >= course_span[0] and match.end() <= course_span[1]:
                continue  # the course name itself is also capitalized -- not a person
            candidate = match.group(1).strip()
            if not _looks_like_name_candidate(candidate):
                continue  # a lone sentence-starter capital ("É", "Ok") isn't a name
            ctx.entities["recipient"] = _normalize_extracted_name(candidate)
            updated.append("recipient")
            break

    if not ctx.parameters.get("purpose"):
        for marker, purpose in _PURPOSE_MARKERS.items():
            if marker in normalized_text:
                ctx.parameters["purpose"] = purpose
                updated.append("purpose")
                break
        if not ctx.parameters.get("purpose") and contains_any_phrase(normalized_text, ("perguntar", "pedir")):
            ctx.parameters["purpose"] = "request_clarification"
            updated.append("purpose")
    elif ctx.parameters.get("purpose") == "request_help" and contains_any_phrase(normalized_text, ("data do exame", "data de exame", "qual sera a data do exame")):
        ctx.parameters["purpose"] = "ask_exam_date"
        updated.append("purpose")
    if ctx.parameters.get("purpose") == "ask_exam_date" and not ctx.parameters.get("topic"):
        ctx.parameters["topic"] = "data do exame"
        updated.append("topic")

    # Section 3: an explicit "sobre X" (etc.) marker fills topic in the SAME
    # turn a purpose marker was also found in -- must not wait for "nothing
    # else matched this turn" the way the catch-all below does.
    if not ctx.parameters.get("topic"):
        topic_match = _TOPIC_ABOUT_RE.search(raw_text.strip(" .,!?;:"))
        if topic_match:
            topic_text = topic_match.group(1).strip(" .,!?;:")
            topic_text = _LEADING_ARTICLE_RE.sub("", topic_text).strip()
            if topic_text and _normalize_text(topic_text) not in _VAGUE_TOPIC_WORDS:
                ctx.parameters["topic"] = topic_text
                updated.append("topic")
        else:
            request_match = re.search(r"\b(?:perguntar|pedir)\s+(.+)$", raw_text.strip(" .,!?;:"), flags=re.IGNORECASE)
            if request_match:
                topic_text = request_match.group(1).strip(" .,!?;:")
                if topic_text and _normalize_text(topic_text) not in _VAGUE_TOPIC_WORDS:
                    ctx.parameters["topic"] = topic_text
                    updated.append("topic")

    # Slot answers and content fragments require positive evidence, not just brevity.
    if allow_unclassified_note and ctx.parameters.get("purpose") and not ctx.parameters.get("topic") and not updated:
        cleaned = raw_text.strip(" .,!?;:")
        if cleaned and len(cleaned.split()) <= 24:
            ctx.parameters["topic"] = cleaned
            updated.append("topic")

    if allow_unclassified_note and ctx.parameters.get("topic") and not updated:
        cleaned = raw_text.strip(" .,!?;:")
        if cleaned and len(cleaned.split()) <= 24 and cleaned not in ctx.key_points:
            ctx.key_points.append(cleaned)
            updated.append("key_points")

    if updated:
        ctx.collected_facts.append(raw_text.strip())
    return updated


def _missing_compose_email_fields(ctx: "ActiveTaskContext") -> list[str]:
    # Section 8's minimum sufficient set: destinatário/contexto, objetivo,
    # conteúdo principal -- course is nice-to-have context, not blocking.
    missing: list[str] = []
    if not ctx.entities.get("recipient") and not ctx.entities.get("recipientRole"):
        missing.append("recipient")
        return missing
    if not ctx.parameters.get("purpose"):
        missing.append("purpose")
    elif not ctx.parameters.get("topic"):
        missing.append("topic")
    return missing


_ROLE_LABELS = {
    "professor": "professor",
    "colleague": "colega",
    "client": "cliente",
    "sponsor": "patrocinador",
    "manager": "chefe",
    "advisor": "orientador",
}
_PURPOSE_LABELS = {
    "request_clarification": "pedir esclarecimentos",
    "request_help": "pedir ajuda",
    "schedule_meeting": "marcar uma reunião",
    "thanks": "agradecer",
    "ask_exam_date": "perguntar a data do exame",
}


_TASK_GENERATION_MAX_ATTEMPTS = 2


def _compose_email_task_prompt(ctx: "ActiveTaskContext") -> tuple[list[str], str]:
    """Section 5/7: structured facts + an explicit no-fabrication rule --
    the model gets exactly what the user stated, nothing implied. In the
    real failure the model invented "especialmente com as passagens
    negativas" for a Bellman-Ford question nobody asked in those terms.
    Section 5's other real failure: the model asked "qual é a dúvida
    específica?" despite the task already being marked ready -- the
    explicit "não peças mais informação" instruction below addresses that
    directly, since the earlier prompt never said it outright."""
    recipient = ctx.entities.get("recipient") or ""
    role_label = _ROLE_LABELS.get(ctx.entities.get("recipientRole") or "", ctx.entities.get("recipientRole") or "")
    course = ctx.parameters.get("course") or ""
    purpose_label = _PURPOSE_LABELS.get(ctx.parameters.get("purpose") or "", ctx.parameters.get("purpose") or "")
    topic = ctx.parameters.get("topic") or ""

    facts = ["Tarefa: escrever um email."]
    if recipient:
        facts.append(f"Destinatário: {recipient}")
    if role_label:
        facts.append(f"Papel do destinatário: {role_label}")
    if course:
        facts.append(f"Curso/contexto: {course}")
    if purpose_label:
        facts.append(f"Objetivo do email: {purpose_label}")
    if topic:
        facts.append(f"Assunto/tema: {topic}")
    for point in ctx.key_points:
        facts.append(f"Ponto a incluir: {point}")

    instruction = (
        "A task foi classificada como READY pelo sistema: os factos abaixo já são "
        "considerados suficientes.\n"
        "Redige o email agora com os factos disponíveis. Não peças mais informação. Não "
        "faças perguntas ao Alexandre.\n"
        "Vais redigir um email profissional e natural em português de Portugal, com base "
        "exclusivamente nos factos fornecidos.\n"
        "Regra obrigatória: não inventes a natureza específica da dúvida, exemplos, detalhes "
        "técnicos ou motivos que não tenham sido fornecidos como factos.\n"
        "Se um detalhe não foi especificado, usa uma formulação neutra e não o inventes -- "
        "por exemplo: \"Gostaria de pedir alguns esclarecimentos sobre <assunto>.\"\n"
        "Inclui uma saudação adequada ao papel do destinatário, o corpo do email e uma "
        "despedida. Não incluas uma linha \"Assunto:\" no corpo -- isso é tratado à parte."
    )
    return facts, instruction


def _compose_email_correction_prompt(previous_reason: str) -> str:
    # Section 7: the corrective prompt for a first attempt that didn't
    # execute the task at all (asked for more information instead of
    # writing) -- reusing the normal router, never a hardcoded provider.
    return (
        "A resposta anterior não executou a tarefa: pediu informação adicional em vez de "
        "redigir o email.\n"
        "A task já foi marcada READY.\n"
        "Produz agora o email completo apenas com os factos fornecidos. Não faças "
        "perguntas. Não inventes detalhes."
    )


# Section 6/14: structural signals that the model responded WITH A
# META-QUESTION instead of producing the email itself -- the exact real
# failure ("Para redigir o email, preciso saber mais... Qual é a dúvida
# específica?"). Deliberately literal/structural, not semantic judgment.
_ASK_FOR_MORE_INFO_MARKERS = (
    "preciso saber mais", "precisamos de saber mais", "podes especificar", "podes dizer-me mais",
    "podes dizer me mais", "qual e a duvida especifica", "qual e a tua duvida",
    "que informacao", "mais informacao sobre", "podes clarificar", "preciso de mais detalhes",
    "poderias especificar", "podes ser mais especifico", "preciso que me digas",
)


def _validate_task_generation(reply: str, ctx: "ActiveTaskContext") -> tuple[bool, str]:
    # Deliberately structural, not semantic -- verifying "did it invent
    # facts" mechanically isn't feasible without a second LLM judge (out of
    # scope here); the no-fabrication guarantee comes from the prompt
    # instruction above. This catches: an empty/degenerate reply, the model
    # asking for more information instead of writing (section 6's real
    # failure), and -- when known -- a reply that never mentions the
    # recipient or topic it was explicitly given.
    cleaned = (reply or "").strip()
    if not cleaned:
        return False, "empty_output"
    if len(cleaned) < 20:
        return False, "not_artifact"
    normalized = _normalize_text(cleaned)
    if contains_any_phrase(normalized, _ASK_FOR_MORE_INFO_MARKERS):
        return False, "asked_for_more_information"
    # A short reply that ENDS in a question mark is itself a meta-response
    # (asking the user something) rather than the artifact -- a real email
    # may legitimately contain a rhetorical "?" mid-body, but ending on one
    # in a short reply is the same "asked instead of executed" pattern.
    if cleaned.rstrip().endswith("?") and len(cleaned.split()) <= 60:
        return False, "asked_for_more_information"
    recipient = ctx.entities.get("recipient") or ""
    if recipient:
        first_name = _normalize_text(recipient.split()[0])
        if first_name and first_name not in normalized:
            return False, "missing_recipient"
    topic = ctx.parameters.get("topic") or ""
    if topic:
        topic_terms = [term for term in _normalize_text(topic).split() if len(term) >= 4]
        if topic_terms and not any(term in normalized for term in topic_terms):
            return False, "missing_topic"
    return True, "valid"


def _update_pending_writing_task(task: PendingWritingTask, message: str, *, awaiting_field: str = "") -> None:
    text = _normalize_text(message)
    raw = str(message or "").strip()
    if "email" in text or "e-mail" in text or "mail" in text:
        task.task_type = "compose_email"
    batch_count = _extract_writing_batch_count(text)
    if batch_count > 1:
        task.batch_total = max(task.batch_total, batch_count)
        task.batch_remaining_after_current = max(task.batch_remaining_after_current, task.batch_total - 1)
    details = _extract_pending_writing_recipient_details(raw)
    if details.get("recipient") and not task.recipient:
        task.recipient = details["recipient"]
    if details.get("recipient_type") and not task.recipient_type:
        task.recipient_type = details["recipient_type"]
    if details.get("recipient_context") and not task.recipient_context:
        task.recipient_context = details["recipient_context"]
    request = _extract_pending_writing_request(raw)
    if request and not task.subject:
        task.subject = request
    if "professor" in text:
        task.recipient_type = "professor"
    elif "patrocinador" in text:
        task.recipient_type = "potential_sponsor"
    elif "cliente" in text:
        task.recipient_type = "client"
    elif "colega" in text:
        task.recipient_type = "colleague"
    if "potencial patrocinador" in text:
        task.recipient_type = "potential_sponsor"
    if "projeto" in text or "projecto" in text:
        explicit = _extract_explicit_project_reference(raw)
        task.project = explicit or "unknown"
    if any(marker in text for marker in ("apoio", "financiamento", "patrocinio", "patrocínio")):
        task.purpose = "pedir apoio"
    elif re.search(r"\b(?:rever|revisao|revisão)\b", text):
        task.purpose = "pedir revisão"
    elif "projeto" in text or "projecto" in text:
        task.subject = raw
    if awaiting_field == "recipient" and not task.recipient and not task.recipient_type:
        recipient = _extract_contextual_writing_recipient(raw)
        if recipient:
            task.recipient = recipient
    if awaiting_field == "purpose" and not task.purpose and not task.subject:
        purpose_or_subject = _extract_contextual_writing_purpose(raw)
        if purpose_or_subject:
            task.subject = purpose_or_subject
    if awaiting_field and raw and raw not in task.known_facts and not _is_writing_execute_confirmation(text):
        task.known_facts.append(raw)


def _extract_pending_writing_recipient_details(message: str) -> dict[str, str]:
    raw = str(message or "").strip(" \t\r\n.,!?;:")
    if not raw:
        return {}
    patterns = (
        re.compile(
            rf"\b(?:o|a)\s+([A-ZÀ-Ý][\wÀ-ÿ-]+)\s+(?:é|e)\s+(?:o\s+|a\s+)?(?:meu\s+|minha\s+)?({_ROLE_WORDS_ALT})\s+de\s+([^,.;]+)",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\bpara\s+(?:o\s+|a\s+)?([A-ZÀ-Ý][\wÀ-ÿ-]+)\s*,?\s+(?:meu\s+|minha\s+)?({_ROLE_WORDS_ALT})\s+de\s+([^,.;]+)",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        match = pattern.search(raw)
        if not match:
            continue
        name, role, context = (part.strip(" \t\r\n.,!?;:") for part in match.groups())
        role_key = _RECIPIENT_ROLE_MARKERS.get(_normalize_text(role), _normalize_text(role))
        return {
            "recipient": _normalize_extracted_name(name),
            "recipient_type": role_key,
            "recipient_context": f"{role.lower()} de {context.strip()}",
        }
    return {}


def _extract_pending_writing_request(message: str) -> str:
    raw = str(message or "").strip(" \t\r\n.,!?;:")
    if not raw:
        return ""
    patterns = (
        r"\b(?:quero|preciso de|gostava de)\s+(?:enviar|escrever|mandar)\s+(?:um\s+|uma\s+)?(?:mail|email|mensagem)\s+a\s+(.+)$",
        r"\bpara\s+(perguntar|pedir|dizer|transmitir|explicar)\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if not match:
            continue
        if len(match.groups()) == 1:
            candidate = match.group(1).strip(" \t\r\n.,!?;:")
        else:
            candidate = " ".join(part.strip(" \t\r\n.,!?;:") for part in match.groups() if part).strip()
        if candidate:
            return candidate
    return ""


def _extract_contextual_writing_purpose(message: str) -> str:
    raw = str(message or "").strip(" \t\r\n.,!?;:")
    if not raw:
        return ""
    match = re.search(
        r"^(?:é\s+|e\s+)?(?:sobre|acerca\s+de|relativamente\s+a|em\s+relação\s+a)\s+(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    candidate = match.group(1).strip(" \t\r\n.,!?;:") if match else raw
    if not candidate or len(candidate.split()) > 18:
        return ""
    return candidate


def _extract_explicit_project_reference(message: str) -> str:
    match = re.search(r"\bprojeto\s+([A-Za-z0-9_.-]+)\b", message, flags=re.IGNORECASE)
    if match:
        name = match.group(1).strip(" .,!?:;")
        if _normalize_text(name) not in {"que", "em", "um", "uma", "este", "esse"}:
            return name
    normalized = _normalize_text(message)
    if "assistenteia" in normalized:
        return "AssistenteIA"
    if "echo" in normalized:
        return "Echo"
    return ""


def _missing_writing_fields(task: PendingWritingTask) -> list[str]:
    missing: list[str] = []
    if not task.recipient_type and not task.recipient:
        missing.append("recipient")
    if not task.purpose and not task.subject:
        missing.append("purpose")
    if task.project == "unknown" and task.recipient_type == "potential_sponsor":
        missing.append("project")
    return missing[:2]


def _refresh_pending_writing_task_state(task: PendingWritingTask) -> None:
    task.missing_fields = _missing_writing_fields(task)
    task.awaiting_field = task.missing_fields[0] if task.missing_fields else ""
    task.current_step = f"awaiting_{task.awaiting_field}" if task.awaiting_field else "ready_to_draft"


def _writing_task_prompt(task: PendingWritingTask) -> str:
    clock = _requested_writing_clock(task.purpose or task.subject)
    time_constraint = f"Exact time supplied by the user (24-hour): {clock // 60:02d}:{clock % 60:02d}. Preserve it.\n" if clock is not None else ""
    return (
        "Escreve um email com estes dados recolhidos:\n"
        f"tipo={task.task_type}\n"
        f"destinatario={task.recipient or 'unknown'}\n"
        f"destinatario_tipo={task.recipient_type or 'unknown'}\n"
        f"contexto_destinatario={task.recipient_context or 'unknown'}\n"
        f"projeto={task.project}\n"
        f"objetivo={task.purpose or task.subject or 'unknown'}\n"
        + time_constraint +
        "Usa apenas estes campos. Não incluas pedidos de ajuda, instruções para escrever, confirmações ou conversa lateral no corpo do email. Não inventes nomes nem AM/PM se não estiver indicado."
    )


def _writing_task_local_fallback(task: PendingWritingTask) -> str:
    recipient = "Olá," if not task.recipient else f"Olá {task.recipient},"
    subject = task.subject or task.purpose or "Pedido"
    return f"Assunto: {subject}\n\n{recipient}\n\nEscrevo-te sobre este tema para percebermos a melhor forma de avançar.\n\nAlexandre"
