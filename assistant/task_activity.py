"""Interpret active task requests and identify task control commands."""

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from assistant.representation import extract_comparison_criteria, extract_explicit_alternatives, message_implies_comparison
from assistant.text_matching import contains_any_phrase

if TYPE_CHECKING:
    from assistant.conversation import ActiveTaskContext


@dataclass
class ActivityInterpretation:
    """Deterministic activity signal used before the LLM/tool router.

    The interpretation is intentionally structural rather than domain-heavy:
    it answers "is Alexandre starting, continuing, refining, pausing or
    resuming work?" and keeps any remaining content for the task layer.
    """

    starts_task: bool = False
    continues_task: bool = False
    refines_task: bool = False
    pauses_task: bool = False
    resumes_task: bool = False
    activity_family: str = "unknown"
    domain: str = "unknown"
    artifact_type: str = "unknown"
    task_type: str = ""
    goal: str = ""
    confidence: float = 0.0
    reason: str = ""
    remaining_content: str = ""


# --- ActiveTaskContext helpers (Passo 3.4) ----------------------------------
# Deterministic, regex/keyword-based -- no LLM call anywhere in this block.
# The task layer is generic: activity interpretation decides the family/domain
# first, and only then can a task specialize into compose_email or another
# concrete workflow.

_ACTIVITY_SWITCH_PHRASES = (
    "enquanto isso",
    "primeiro preciso de",
    "antes disso",
    "para alem disso",
    "para além disso",
    "deixa isso por agora",
    "vamos fazer outra coisa",
    "vamos tambem comparar",
    "vamos também comparar",
    "tambem vamos comparar",
    "também vamos comparar",
    "lembrei me que",
    "lembrei-me que",
    "voltamos a isto depois",
    "agora precisamos de",
)

_ACTIVITY_RESUME_PHRASES = (
    "voltar a",
    "volta a",
    "voltar ao",
    "volta ao",
    "voltar aos",
    "volta aos",
    "voltar as",
    "volta as",
    "voltar às",
    "volta às",
    "retoma",
    "continuar",
    "continuamos",
    "podemos voltar",
)

_TASK_METADATA = {
    "compose_email": {
        "activity_family": "communication",
        "domain": "email",
        "artifact_type": "email",
        "goal": "escrever um email",
    },
    "writing": {
        "activity_family": "writing",
        "domain": "unknown",
        "artifact_type": "unknown",
        "goal": "escrever em conjunto",
    },
    "plan_trip": {
        "activity_family": "planning",
        "domain": "travel",
        "artifact_type": "itinerary",
        "goal": "planear ferias",
    },
    "make_decision": {
        "activity_family": "decision",
        "domain": "unknown",
        "artifact_type": "decision_matrix",
        "goal": "tomar uma decisao",
    },
    "study_topic": {
        "activity_family": "study",
        "domain": "university",
        "artifact_type": "plan",
        "goal": "estudar",
    },
    "research_topic": {
        "activity_family": "research",
        "domain": "unknown",
        "artifact_type": "note",
        "goal": "investigar opcoes",
    },
    "generic_comparison": {
        "activity_family": "comparison",
        "domain": "generic",
        "artifact_type": "comparison",
        "goal": "comparar opcoes",
    },
    "generic_activity": {
        "activity_family": "activity",
        "domain": "generic",
        "artifact_type": "workspace",
        "goal": "trabalhar num objetivo",
    },
}


def _task_metadata(task_type: str, activity_family: str = "unknown", domain: str = "unknown", artifact_type: str = "unknown", goal: str = "") -> dict[str, str]:
    defaults = dict(_TASK_METADATA.get(task_type, {}))
    return {
        "activity_family": activity_family if activity_family != "unknown" else defaults.get("activity_family", "unknown"),
        "domain": domain if domain != "unknown" else defaults.get("domain", "unknown"),
        "artifact_type": artifact_type if artifact_type != "unknown" else defaults.get("artifact_type", "unknown"),
        "goal": goal or defaults.get("goal", task_type),
    }


def _activity_start_from_message(raw_text: str, normalized_text: str) -> tuple[str, str]:
    if contains_any_phrase(normalized_text, _TASK_TRIGGER_PHRASES["compose_email"]):
        return "compose_email", "compose_email_trigger"
    if contains_any_phrase(
        normalized_text,
        (
            "compara",
            "comparar",
            "vamos comparar",
            "vamos tambem comparar",
            "vamos também comparar",
            "tambem vamos comparar",
            "também vamos comparar",
            "quero comparar",
            "preciso de comparar",
            "ajuda me a comparar",
            "estou a pensar",
            "vamos avaliar",
            "quero avaliar",
            "preciso de avaliar",
            "quero escolher entre",
            "escolher entre",
        ),
    ) and (
        contains_any_phrase(normalized_text, ("comparar", "avaliar", "com", "entre"))
        or len(extract_explicit_alternatives(raw_text)) >= 2
    ):
        return "generic_comparison", "generic_comparison_trigger"
    if contains_any_phrase(normalized_text, ("planear umas ferias", "planear ferias", "planear uma viagem", "planear viagem", "road trip")):
        return "plan_trip", "travel_planning_trigger"
    if ("ferias" in normalized_text or "viagem" in normalized_text) and contains_any_phrase(
        normalized_text,
        ("quero ferias", "queria ferias", "gostava de ferias", "preciso de ferias"),
    ):
        return "plan_trip", "travel_planning_trigger"
    if ("ferias" in normalized_text or "viagem" in normalized_text) and contains_any_phrase(
        normalized_text,
        (
            "vamos planear",
            "quero planear",
            "gostava de planear",
            "ajuda me a planear",
            "ajuda-me a planear",
            "ajuda a planear",
            "preciso da tua ajuda a planear",
            "preciso de ajuda a planear",
            "vamos tambem preparar",
            "vamos também preparar",
            "preparar umas",
            "preparar ferias",
            "preparar férias",
            "prepara te",
        ),
    ):
        return "plan_trip", "travel_planning_trigger"
    if contains_any_phrase(normalized_text, ("quero ajuda a planear", "ajuda a planear", "ajuda me a planear")) and re.search(
        r"\b(vou|vamos|iremos)\s+(?:a|para)\s+\w+",
        normalized_text,
    ):
        return "plan_trip", "travel_planning_trigger"
    if re.search(r"\b(vou|vamos|iremos)\s+(?:a|para)\s+\w+", normalized_text) and re.search(
        r"\b\d{1,2}\s+a\s+\d{1,2}\s+de\s+\w+",
        normalized_text,
    ):
        return "plan_trip", "travel_planning_trigger"
    if contains_any_phrase(normalized_text, ("vamos estudar",)):
        return "study_topic", "study_trigger"
    if contains_any_phrase(normalized_text, ("vamos decidir", "preciso de decidir", "ajuda me a decidir", "decidir entre")):
        return "make_decision", "decision_trigger"
    if contains_any_phrase(normalized_text, ("quero investigar", "vamos investigar", "preciso de investigar", "investigar opcoes", "investigar opções")):
        return "research_topic", "research_trigger"
    if contains_any_phrase(normalized_text, ("prepara uma apresentacao", "prepara uma apresentação", "preparar uma apresentacao", "preparar uma apresentação")):
        return "generic_activity", "generic_activity_trigger"
    if contains_any_phrase(normalized_text, ("vamos organizar", "vamos preparar")):
        return "generic_activity", "generic_activity_trigger"
    if contains_any_phrase(normalized_text, ("vamos escrever juntos", "vamos escrever")):
        return "writing", "writing_trigger"
    return "", ""


def _interpret_activity(
    raw_message: str,
    normalized_text: str,
    active_task: "ActiveTaskContext | None",
    paused_tasks: list["ActiveTaskContext"],
) -> ActivityInterpretation:
    task_type, reason = _activity_start_from_message(raw_message, normalized_text)
    metadata = _task_metadata(task_type) if task_type else _task_metadata("")
    has_switch = contains_any_phrase(normalized_text, _ACTIVITY_SWITCH_PHRASES)
    has_resume = contains_any_phrase(normalized_text, _ACTIVITY_RESUME_PHRASES)
    resume_target = _resume_target_from_message(normalized_text)
    if has_resume and resume_target and paused_tasks:
        meta = _task_metadata(resume_target)
        return ActivityInterpretation(
            resumes_task=True,
            task_type=resume_target,
            activity_family=meta["activity_family"],
            domain=meta["domain"],
            artifact_type=meta["artifact_type"],
            goal=meta["goal"],
            confidence=0.92,
            reason="resume_previous_activity",
            remaining_content=normalized_text,
        )
    if has_resume and paused_tasks:
        return ActivityInterpretation(
            resumes_task=True,
            confidence=0.68,
            reason="resume_semantic_reference",
            remaining_content=normalized_text,
        )
    if task_type:
        refines = bool(active_task and active_task.task_type in ("writing", "unknown") and task_type != active_task.task_type)
        return ActivityInterpretation(
            starts_task=not refines,
            refines_task=refines,
            activity_family=metadata["activity_family"],
            domain=metadata["domain"],
            artifact_type=metadata["artifact_type"],
            task_type=task_type,
            goal=metadata["goal"],
            confidence=0.95 if has_switch or reason else 0.75,
            reason=("switch:" if has_switch else "") + reason,
            remaining_content=_strip_activity_switch_prefix(normalized_text),
        )
    if active_task is not None and active_task.status not in ("completed", "cancelled", "paused"):
        if _message_mentions_active_task(normalized_text, active_task):
            return ActivityInterpretation(
                continues_task=True,
                activity_family=active_task.activity_family,
                domain=active_task.domain,
                artifact_type=active_task.artifact_type,
                task_type=active_task.task_type,
                goal=active_task.goal,
                confidence=0.72,
                reason="active_task_context_match",
                remaining_content=normalized_text,
            )
    return ActivityInterpretation()


def _strip_activity_switch_prefix(normalized_text: str) -> str:
    result = normalized_text
    for phrase in _ACTIVITY_SWITCH_PHRASES:
        if phrase in result:
            result = result.split(phrase, 1)[1].strip(" ,.!?")
            break
    return result or normalized_text


def _resume_target_from_message(normalized_text: str) -> str:
    if contains_any_phrase(normalized_text, ("ferias", "viagem", "road trip")):
        return "plan_trip"
    if contains_any_phrase(normalized_text, ("email", "mail", "mensagem")):
        return "compose_email"
    if "estudo" in normalized_text or "estudar" in normalized_text:
        return "study_topic"
    if "decisao" in normalized_text or "decidir" in normalized_text:
        return "make_decision"
    if "investigacao" in normalized_text or "investigar" in normalized_text:
        return "research_topic"
    return ""


def _message_mentions_active_task(normalized_text: str, ctx: "ActiveTaskContext") -> bool:
    if ctx.task_type == "compose_email":
        return contains_any_phrase(
            normalized_text,
            (
                "email", "mail", "mensagem", "professor", "professora", "cadeira", "disciplina",
                "exame", "data do exame", "para o meu", "para a minha", "para o", "para a",
                "perguntar", "pedir", "esclarecimentos",
            ),
        )
    if ctx.task_type == "plan_trip":
        return contains_any_phrase(normalized_text, ("ferias", "viagem", "norte", "portugal", "destino", "alojamento", "descansar", "aventura", "orcamento", "orçamento", "gastar", "euros", "datas", "semana", "voos", "voo", "itinerario", "itinerário", "visitar", "coisas para ver"))
    if ctx.task_type == "study_topic":
        return contains_any_phrase(normalized_text, ("exame", "teste", "slides", "apontamentos", "materia", "algoritmos", "grafos", "estudar"))
    if ctx.task_type == "make_decision":
        return contains_any_phrase(normalized_text, ("opcao", "opcoes", "escolher", "decidir", "comparar", "criterios", "contratar"))
    if ctx.task_type == "research_topic":
        return contains_any_phrase(normalized_text, ("investigar", "pesquisar", "opcoes", "opcao", "fontes", "alternativas"))
    if ctx.task_type == "generic_comparison":
        return contains_any_phrase(normalized_text, ("compara", "comparar", "comparacao", "comparação", "bateria", "camara", "câmara", "autonomia", "criterios", "critérios", "opcao", "opcoes", "adiciona", "acrescenta", "orcamento", "orçamento", "gastar", "euros", "custa", "esta a", "está a", "preco", "preço", "mais importante", "prioridade", "melhor", "pior", "vantagem", "desvantagem", "escolher", "decidir", "suporte"))
    if ctx.task_type == "generic_activity":
        return contains_any_phrase(normalized_text, ("organizar", "preparar", "plano", "passo", "proximo", "próximo", "tarefa", "ideia"))
    if ctx.task_type == "writing":
        return contains_any_phrase(normalized_text, ("escrever", "texto", "documento", "nota", "email", "mail"))
    return False

# Deliberately DISJOINT from PendingWritingTask's own trigger phrases
# (_looks_like_incomplete_writing_request requires a preciso/quero/ajuda/
# podes/consegues verb + "escrever um email"-style marker) -- that pre-
# existing, narrower email-only slot-filler must keep working exactly as
# before. "vamos ..." matches NEITHER of its predicates today, which is
# exactly why the real reported phrase ("vamos escrever um mail") fell
# through everything; scoping this trigger to "vamos" keeps the two
# mechanisms from ever firing on the same utterance.
_TASK_TRIGGER_PHRASES = {
    "compose_email": (
        "vamos escrever um mail",
        "vamos escrever um email",
        "vamos escrever uma mensagem",
        "preciso de escrever um mail",
        "preciso de escrever um email",
        "preciso de escrever mais",
        "preciso de escrever dois mails",
        "preciso de escrever duas mensagens",
        "quero escrever mais",
        "ajuda me a escrever mais",
        # 1st-person-plural infinitive form ("...para escrevermos um
        # email") -- distinct wording from "vamos escrever", found in a
        # real mixed workspace+task utterance ("chega para a esquerda
        # para escrevermos um email").
        "escrevermos um mail",
        "escrevermos um email",
        "escrevermos uma mensagem",
    ),
}


def _detect_new_task_intent(normalized_text: str) -> str:
    for task_type, phrases in _TASK_TRIGGER_PHRASES.items():
        if contains_any_phrase(normalized_text, phrases):
            return task_type
    return ""


_TASK_CANCEL_PHRASES = ("cancela o email", "ja nao preciso do email", "esquece o email de vez")
_TASK_PAUSE_PHRASES = ("esquece o email por agora", "deixa o email ai", "deixa isso para depois", "espera, deixa o email ai")
_TASK_RESUME_PHRASES = ("volta ao email", "vamos voltar ao email", "continua o email", "continua com o email")
# Section 13: an EXPLICIT teach-me/switch-topic signal is the only thing
# that lets the task's own subject matter fall through to normal
# conversation for a single turn -- a bare mention of the topic itself
# ("o pipeline gráfico, a fase de geometry processing") must NOT trigger
# this, or turn 4 of the real scenario would misfire straight back into
# GENERAL_CONVERSATION explaining Geometry Processing.
_TASK_EXPLICIT_EXIT_PHRASES = (
    "ja agora explica", "agora explica-me", "agora explica me", "muda de assunto",
    # Section 3/4 (fault-attribution phase): a genuine QUESTION about the
    # task's own topic ("o que é Bellman-Ford?") still gets to use normal
    # conversation/tutoring for that one turn -- only these explicit
    # question/teach-me signals count; a bare nominal fragment ("as
    # vantagens e desvantagens em relação ao Dijkstra") is NOT a question
    # and must instead enrich the task (see key_points accumulation below).
    "explica-me", "explica me", "ensina-me", "ensina me", "o que e", "quais sao",
)

# Section 5/8: TASK_CONTROL -- an action ON the task itself, never data
# ABOUT the task's artefact. An explicit phrase from this list always
# attempts execution (subject to ctx.status in ("ready", "reviewing"));
# the bare confirmation words only count as execute when a pending offer
# (ctx.pending_action=="create_draft") is actually outstanding, so a random
# "podes" mid-conversation with no active task doesn't misfire.
_TASK_CONTROL_EXECUTE_PHRASES = (
    "podes escrever", "ja podes escrever", "podes redigir", "ja podes redigir",
    "escreve o email", "escreve a mensagem", "escreve",
    "redige o email", "redige a mensagem", "redige",
    "cria o email", "cria a mensagem",
    "faz uma primeira versao", "faz o rascunho", "faz uma versao",
    "podes avancar", "podes criar",
    # Section 10: an explicit request to regenerate with newly-added
    # key_points -- content additions ALONE never trigger a fresh LLM call
    # (see key_points accumulation below), only an explicit word like these.
    "atualiza o email", "atualiza a mensagem", "reescreve com isso", "reescreve o email",
)
_TASK_CONTROL_BARE_CONFIRM_PHRASES = ("podes", "sim", "forca", "avanca", "continua")


def _detect_task_control_action(normalized_message: str, ctx: "ActiveTaskContext") -> str:
    if contains_any_phrase(normalized_message, _TASK_CONTROL_EXECUTE_PHRASES):
        return "execute"
    if ctx.pending_action == "create_draft" and contains_any_phrase(normalized_message, _TASK_CONTROL_BARE_CONFIRM_PHRASES):
        return "execute"
    return ""


_LEADING_ARTICLE_RE = re.compile(r"^(?:o|a|os|as|um|uma)\s+", re.IGNORECASE)


def _normalize_extracted_name(text: str) -> str:
    # "Preservar capitalização normalizada" -- always Title Case each word,
    # regardless of how the source text was cased (voice-to-text input is
    # typically all-lowercase). No diacritic restoration attempted (e.g.
    # "luis" stays "Luis", not "Luís") -- that would require a name
    # dictionary, explicitly out of scope ("não implementar NER pesado").
    cleaned = _LEADING_ARTICLE_RE.sub("", text.strip())
    return " ".join(word.capitalize() for word in cleaned.split())


_CONTENT_REQUEST_VERBS = ("mostra", "sugere", "da me", "dá-me", "quero ver", "apresenta")


def _looks_like_content_request(cleaned: str, normalized_text: str) -> bool:
    """Section 8: a GENERIC "produce N things matching X" content request
    ("mostra-me 10 destinos em Portugal") -- deliberately just a number plus
    a request verb, never a travel/study/decision-specific pattern. Content
    generation itself is out of scope here (see ActiveTaskContext.
    requested_outputs' own docstring); this only decides whether the
    utterance should be preserved structurally instead of falling into the
    plain collected_facts note dump below."""
    if not re.search(r"\d", cleaned):
        return False
    return contains_any_phrase(normalized_text, _CONTENT_REQUEST_VERBS)


def _extract_comparison_options_from_text(raw_text: str) -> list[str]:
    options = extract_explicit_alternatives(raw_text)
    if options:
        return options
    # Direct imperatives ("compara Samsung com Apple") are routed by the
    # activity layer as comparison starts, but they do not use the broader
    # "vamos comparar ..." alternatives trigger. For a new comparison, those
    # operands are still the semantic options; criteria remain follow-up
    # requests once the comparison already has options.
    direct_options = extract_comparison_criteria(raw_text)
    if len(direct_options) >= 2 and message_implies_comparison(raw_text):
        return [_capitalize_initial_word(option) for option in direct_options]
    return []


def _capitalize_initial_word(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    return cleaned[:1].upper() + cleaned[1:]


def _extract_generic_activity_fields(
    ctx: "ActiveTaskContext",
    raw_text: str,
    normalized_text: str,
    *,
    allow_unclassified_note: bool = True,
) -> list[str]:
    updated: list[str] = []
    cleaned = raw_text.strip(" .,!?;:")
    if not cleaned:
        return updated
    if _looks_like_content_request(cleaned, normalized_text):
        if cleaned not in ctx.requested_outputs:
            ctx.requested_outputs.append(cleaned)
        updated.append("requested_output")
    if ctx.task_type == "plan_trip":
        if contains_any_phrase(normalized_text, ("a partir de", "a partir do", "a partir da", "partir de", "desde ")) and not ctx.parameters.get("origin"):
            origin_match = re.search(r"\b(?:a partir d[eo]s?|partir d[eo]s?|desde)\s+([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ' -]{1,40})", raw_text, flags=re.IGNORECASE)
            if origin_match:
                ctx.parameters["origin"] = _normalize_extracted_name(origin_match.group(1).strip(" .,!?;:"))
                updated.append("origin")
        if re.search(r"\b\d+\s*(?:euros|eur|€)\b", normalized_text) and not ctx.parameters.get("budget_max"):
            budget_match = re.search(r"\b(\d+)\s*(?:euros|eur|€)\b", raw_text, flags=re.IGNORECASE)
            if budget_match:
                ctx.parameters["budget_max"] = f"{budget_match.group(1)} euros"
                updated.append("budget_max")
        if re.search(r"\b\d+\s+dias\b", normalized_text) and not ctx.parameters.get("duration"):
            duration_match = re.search(r"\b(\d+\s+dias)\b", raw_text, flags=re.IGNORECASE)
            if duration_match:
                ctx.parameters["duration"] = duration_match.group(1)
                updated.append("duration")
        if contains_any_phrase(normalized_text, ("voos curtos", "voo curto", "sem voos muito longos")) and not ctx.parameters.get("flight_constraint"):
            ctx.parameters["flight_constraint"] = "voos curtos"
            updated.append("flight_constraint")
        if "norte de portugal" in normalized_text and not ctx.parameters.get("destination"):
            ctx.parameters["destination"] = "Norte de Portugal"
            updated.append("destination")
        elif "portugal" in normalized_text and not ctx.parameters.get("destination"):
            ctx.parameters["destination"] = "Portugal"
            updated.append("destination")
        if contains_any_phrase(normalized_text, ("descansar", "descanso", "calmo", "tranquilo")) and not ctx.parameters.get("travel_style"):
            ctx.parameters["travel_style"] = "descanso"
            updated.append("travel_style")
        elif contains_any_phrase(normalized_text, ("aventura", "road trip", "ir mudando")) and not ctx.parameters.get("travel_style"):
            ctx.parameters["travel_style"] = "aventura"
            updated.append("travel_style")
        elif contains_any_phrase(normalized_text, ("conhecer sitios", "conhecer sítios", "cidades", "natureza")) and not ctx.parameters.get("travel_style"):
            ctx.parameters["travel_style"] = "exploracao"
            updated.append("travel_style")
    elif ctx.task_type == "study_topic":
        if not ctx.parameters.get("topic"):
            ctx.parameters["topic"] = cleaned
            updated.append("topic")
    elif ctx.task_type == "make_decision":
        if contains_any_phrase(normalized_text, ("entre", "duas", "opcoes", "opções")) and not ctx.parameters.get("options"):
            ctx.parameters["options"] = cleaned
            updated.append("options")
    elif ctx.task_type == "research_topic":
        if not ctx.parameters.get("topic"):
            ctx.parameters["topic"] = cleaned
            updated.append("topic")
    elif ctx.task_type == "generic_comparison":
        if not ctx.parameters.get("category"):
            category = _infer_generic_comparison_category(normalized_text)
            if category:
                ctx.parameters["category"] = category
                updated.append("category")
        if not ctx.parameters.get("options"):
            options = _extract_comparison_options_from_text(raw_text)
            if options:
                ctx.parameters["options"] = " e ".join(options)
                updated.append("options")
        if _looks_like_comparison_priority_statement(normalized_text):
            updated.append("preference")
        if contains_any_phrase(normalized_text, ("compara", "comparar", "criterios", "critérios", "bateria", "camara", "câmara", "autonomia", "custa", "esta a", "está a", "preco", "preço", "suporte")):
            if "preference" not in updated and cleaned not in ctx.requested_outputs:
                ctx.requested_outputs.append(cleaned)
                updated.append("requested_output")
    elif ctx.task_type == "generic_activity":
        if not ctx.parameters.get("topic"):
            ctx.parameters["topic"] = cleaned
            updated.append("topic")
    elif ctx.task_type == "writing":
        if not ctx.parameters.get("subject"):
            ctx.parameters["subject"] = cleaned
            updated.append("subject")
    if allow_unclassified_note and not updated and cleaned not in ctx.collected_facts and len(cleaned.split()) <= 40:
        ctx.collected_facts.append(cleaned)
        updated.append("note")
    elif _should_preserve_raw_activity_note(updated) and cleaned not in ctx.collected_facts:
        ctx.collected_facts.append(cleaned)
    return updated


def _infer_generic_comparison_category(normalized_text: str) -> str:
    if contains_any_phrase(normalized_text, ("telemovel", "telemoveis", "telefone", "telefones", "iphone", "smartphone", "smartphones")):
        return "telemóveis"
    if contains_any_phrase(normalized_text, ("proposta", "propostas", "fornecedor", "fornecedores")):
        return "propostas"
    return ""


def _should_preserve_raw_activity_note(updated_fields: list[str]) -> bool:
    if not updated_fields or "preference" in updated_fields:
        return False
    semantic_fields = {
        "origin",
        "destination",
        "date_range",
        "duration",
        "budget",
        "budget_max",
        "travel_style",
        "flight_constraint",
        "options",
        "category",
        "subject",
        "topic",
    }
    return bool(set(updated_fields).isdisjoint(semantic_fields))


def _looks_like_comparison_priority_statement(normalized_text: str) -> bool:
    if not contains_any_phrase(
        normalized_text,
        ("mais importante", "valorizo mais", "pesa mais", "importa menos", "menos do que", "dou mais importancia", "dou mais importância"),
    ):
        return False
    return contains_any_phrase(
        normalized_text,
        (
            "camara",
            "camera",
            "câmara",
            "fotografia",
            "video",
            "vídeo",
            "bateria",
            "autonomia",
            "suporte",
            "apoio",
            "preco",
            "preço",
            "custo",
            "localizacao",
            "localização",
            "zona",
        ),
    )


def _missing_generic_activity_fields(ctx: "ActiveTaskContext") -> list[str]:
    if ctx.task_type == "plan_trip":
        if not ctx.parameters.get("travel_style"):
            return ["travel_style"]
        return []
    if ctx.task_type == "make_decision":
        if not ctx.parameters.get("criteria"):
            return ["criteria"]
        return []
    if ctx.task_type == "study_topic":
        if not ctx.parameters.get("materials"):
            return ["materials"]
        return []
    if ctx.task_type == "research_topic":
        if not ctx.parameters.get("scope"):
            return ["scope"]
        return []
    if ctx.task_type in ("generic_comparison", "generic_activity"):
        return []
    if ctx.task_type == "writing":
        if ctx.artifact_type == "unknown":
            return ["artifact_type"]
        return []
    return []
