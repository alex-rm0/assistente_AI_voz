"""Resume email work from WorkSession, never from an absence assumption."""
import re
from pathlib import Path

from assistant.attention import FOCUS, set_attention
from assistant.response_language import localize, looks_mixed_for_language, translation_instruction
from assistant.text_matching import normalize_for_matching
from assistant.writing_corrections import current_email_object, email_objects


def saved_email_open_candidates(engine, message):
    """Resolve saved email exports by a distinct relative reference or subject."""
    text = normalize_for_matching(message).strip(" .!?")
    request = re.fullmatch(
        r"(?:agora )?(?:quero que troques e )?(?:abre|abras|open) "
        r"(?:o |the )?(?:(outro|other) )?(?:e-?mail|mail)(.*)", text,
    )
    if request is None:
        return None
    other, tail = request.groups()
    subject = re.fullmatch(r" (?:regarding|sobre|about) (?:the |o |a )?(.+)", tail)
    if subject is None and not (other and re.search(r"\b(?:workspace|ficheiro|file)\b", tail)):
        return None
    current = current_email_object(engine._work_session)
    saved = str(current.payload.get("saved_file") or "") if current is not None else ""
    if other and not saved:
        return []
    words = " ".join(re.findall(r"[^\W_]+", subject[1])) if subject else ""
    names = []
    for path in engine.workspace_path.glob("email_*.txt"):
        stem = " ".join(re.findall(r"[^\W_]+", normalize_for_matching(path.stem)))
        if path.is_file() and (not other or path.name != Path(saved).name) and (
                not subject or bool(words and f" {words} " in f" {stem} ")):
            names.append(path.name)
    return sorted(names)


def requested_email_draft_language(message):
    match = re.search(r"\bescrev(?:e|er|as)(?: (?:o |um )?(?:email|mail|rascunho))? em (portugues|ingles)\b",
                      normalize_for_matching(message))
    return ("pt-PT" if match[1] == "portugues" else "en-GB") if match else ""


def draft_matches_language(draft, language):
    header = "assunto" if language == "pt-PT" else "subject"
    return bool(re.match(rf"^{header}: *[^\s\r\n][^\r\n]*\r?\n", draft, re.I)
                and not looks_mixed_for_language(draft, language))


_EMAIL_SIGNOFF = re.compile(
    r"^(?:best regards|kind regards|regards|sincerely|yours sincerely|"
    r"(?:com os melhores |melhores )?cumprimentos|atentamente|atenciosamente)[,.]? *\r?$",
    re.I | re.M,
)


def try_translate_email_draft(engine, message):
    text = normalize_for_matching(message).strip(" .!?")
    request = re.fullmatch(
        r"(?:(?:consegues|podes) )?traduz(?:ir)?( (?:o )?(?:e-?mail|mail|rascunho))? para (portugues|ingles)"
        r"|(?:quero (?:apenas )?que passes|passa|muda) (?:a (?:lingua|linguagem) d[oe] |o )"
        r"(?:e-?mail|mail|rascunho)(?: de (?:ingles|portugues))? para (portugues|ingles)", text,
    )
    if not request:
        return None
    english = engine.response_language == "en-GB"
    session = engine._work_session
    obj = current_email_object(session)
    original = str(obj.payload.get("draft_content") or "") if obj else ""
    if request[2] and not request[1]:
        history = engine._recent_conversation_history(message, limit=2)
        draft_replies = {original, draft_ready_confirmation(engine.response_language)}
        if not history or history[-1]["role"] != "assistant" or history[-1]["content"] not in draft_replies:
            return None
    if not original:
        return "Which draft should I translate?" if english else "Que rascunho queres que traduza?"

    from assistant.response_composer import ComposerRequest

    language = "pt-PT" if (request[2] or request[3]) == "portugues" else "en-GB"
    recipient = normalize_for_matching(str(obj.payload.get("recipient") or ""))
    plural = bool(re.search(r"\b(?:and|e)\b|,", recipient))
    signoff = _EMAIL_SIGNOFF.search(original)
    signature = original[signoff.end():].strip() if signoff else ""
    translation_request = (
        "Traduz este email para português de Portugal. Começa por «Assunto:». "
        "Usa «partilhar» para «share» e «Cumprimentos» para «Best regards». "
        "Mantém a assinatura exatamente como está no original."
        if language == "pt-PT" else
        "Translate this email into English. Start with “Subject:”. Copy the sender's signature exactly."
    )
    if plural and language == "pt-PT":
        translation_request += " Usa o plural para os destinatários, incluindo «convosco» para «with you»."
    translated = engine.response_composer.compose(ComposerRequest(
        intent="writing_task", user_message=f"{translation_request}\n\n{original}",
        response_language=language, temperature=0.0,
        intent_instruction=translation_instruction(language) + " Preserve recipient names and use the translated subject label.",
    )).strip()
    header = re.search(r"^(?:assunto|subject):", translated, re.I | re.M)
    if header and header.start() < 200:
        translated = translated[header.start():]
    names = set(re.findall(r"\w+", recipient)) - {"e", "and", "a", "o"}
    if (not draft_matches_language(translated, language)
            or not names.issubset(re.findall(r"\w+", normalize_for_matching(translated)))
            or (signature and not translated.endswith("\n" + signature))
            or (plural and language == "pt-PT" and re.search(r"\b(?:tu|te|contigo|tens|leste|viste|recebeste)\b",
                                                             normalize_for_matching(translated)))
            or sorted(re.findall(r"\d+", original)) != sorted(re.findall(r"\d+", translated))):
        return "I couldn't reliably translate that draft." if english else "Não consegui traduzir esse rascunho com segurança."
    obj.payload["draft_content"] = translated
    obj.payload["draft_revision"] = int(obj.payload.get("draft_revision") or 0) + 1
    obj.payload.pop("saved_file", None)
    for task in [session.active_task, *session.paused_task_stack]:
        if getattr(task, "active_artifact_id", "") == obj.id:
            task.parameters["generated_draft"] = translated
    engine._queue_semantic_object_sync(obj)
    session.export_focus = ("writing", obj.id)
    label = ("Portuguese" if language == "pt-PT" else "English") if english else ("português" if language == "pt-PT" else "inglês")
    return f"I've translated the draft into {label}." if english else f"Traduzi o rascunho para {label}."


def draft_ready_confirmation(language):
    return "The draft is ready." if language == "en-GB" else "O rascunho está pronto."


def email_content_fragment(task, message, *, related=False):
    """Nominal content answers are not a catch-all for the next short utterance."""
    text = normalize_for_matching(message).strip()
    if "?" in text or re.match(
            r"^(?:qual|quais|como|quando|onde|o que|what|which|how|when|where|"
            r"nao|ainda nao|obrigad[oa]|muda|don't|do not|not yet|thanks)\b", text):
        return False
    if re.match(r"^(?:acrescenta|inclui|adiciona|add|include)\b", text):
        return related
    if task.parameters.get("purpose") and not task.parameters.get("topic"):
        return not re.match(r"^(?:estou|hoje|quero|vou|sou|sim|podes|consegues|i|we|can|could)\b", text)
    if not re.match(r"^(?:o|a|os|as|um|uma|the|an?)\s+", text):
        return False
    return bool(related or re.match(
        r"^(?:o|a|os|as|the)\s+(?:funcionamento|limitacoes|vantagens|desvantagens|"
        r"operation|limitations|advantages|disadvantages)\b", text))


def canonical_email_question(task, response_language="pt-PT"):
    """Keep canonical email prompts in the configured language before rendering."""
    english = response_language == "en-GB"
    missing = task.missing_information
    if "recipient" in missing:
        return "Sure. Who's it for?" if english else "Claro. Para quem \u00e9?"
    if "purpose" in missing:
        return "What would you like to say or ask in the email?" if english else "O que precisas de pedir ou dizer nesse email?"
    if "topic" in missing:
        return "Which topic, more specifically?" if english else "Sobre que assunto, mais especificamente?"
    if task.parameters.get("generated_draft"):
        return "Right." if english else "Certo."
    task.pending_action = "create_draft"
    return ("I have enough information. Shall I write a first draft?" if english
            else "J\u00e1 tenho o suficiente. Queres que escreva uma primeira vers\u00e3o?")


def canonical_email_turn(task, message, response_language):
    """Answer known fields and explicit controls without inventing or collecting data."""
    if task is None or task.task_type != "compose_email":
        return None
    text = normalize_for_matching(message).replace("\u2019", "'").strip(" .!?:;")
    english = response_language == "en-GB"
    if re.fullmatch(r"(?:ainda )?nao (?:escrev[ae]s?|redijas|redige)(?: o)? (?:rascunho|email|mail)(?: ainda| por agora)?|"
                    r"(?:don't|do not) write (?:the )?(?:draft|email)(?: yet| for now)?", text):
        task.pending_action = ""
        return "I won't write the draft yet." if english else "Ainda n\u00e3o vou escrever o rascunho."
    if re.fullmatch(r"(?:qual|quem) (?:e|era) o destinatario|who (?:is|was) the recipient|who (?:is|was) (?:it|the email) for", text):
        recipient = task.entities.get("recipient") or task.entities.get("recipientRole")
        if recipient:
            return f"The recipient is {recipient}." if english else f"O destinat\u00e1rio \u00e9 {recipient}."
        return "The recipient isn't set yet." if english else "O destinat\u00e1rio ainda n\u00e3o est\u00e1 definido."
    if text in {"continua", "continue", "go on"} and task.pending_action != "create_draft":
        return canonical_email_question(task, response_language)
    return None


def is_email_resume_request(message):
    text = normalize_for_matching(message)
    return _email_reference(text) and bool(
        re.search(r"\b(?:continuar|continua|continuamos|retoma|retome|retomar|volta|volte|voltar|pegar|resume|continue|pick up|back to)\b", text)
        or (re.search(r"\b(?:abre|abrir|abro|open)\b", text)
            and re.search(r"\b(?:tarefa|task|rascunho|draft)\b", text))
        or _elliptical_email_reference(text))


def _elliptical_email_reference(text):
    return bool(re.fullmatch(r"(?:a|o) d[oa] (?:e-?mail|mail)(?:,? por favor)?[.!?]*|the (?:email|mail) (?:one|task)(?:,? please)?[.!?]*", text.strip()))


def _email_reference(text):
    return bool(re.search(r"\b(?:e-?mail|mail)\b", text) and not re.search(
        r"\b(?:nao|not|don't|do not|gmail|outlook|browser|ficheiro|file)\b|\.(?:txt|pdf|docx)\b", text))


def is_email_read_request(message):
    text = normalize_for_matching(message)
    return _email_reference(text) and bool(re.search(r"\b(?:le|ler|leia|leias|read)\b", text))


def try_written_email_reference(engine, message, *, read_only=False):
    text = normalize_for_matching(message)
    if (not read_only and engine.presence.can_use_tools()
            and re.search(r"\b(?:mostra\w*(?:-me)?|show)\b.*\b(?:uma tarefa de cada vez|one task at a time)\b", text)
            and not re.search(r"\b(?:nao (?:mostres|quero)|don't show|do not show)\b", text)):
        session = engine._work_session
        objects = [obj for obj in session.objects.values() if obj.kind in {"task_artifact", "writing_task"}]
        if not objects:
            return ("There are no tasks open in this session." if engine.response_language == "en-GB"
                    else "N\u00e3o tenho tarefas abertas nesta sess\u00e3o.")
        active_id = getattr(session.active_task, "active_artifact_id", "") or getattr(session.writing_context, "active_artifact_id", "")
        obj = next((obj for obj in objects if obj.id == active_id), objects[0])
        attention = set_attention(session, obj.id, FOCUS, source="voice_command")
        engine._queue_ui_event("attention_changed", {"object_states": dict(attention.object_states),
                                                   "focus_object_id": attention.focus_object_id, "source": attention.source})
        engine._queue_semantic_object_sync(obj)
        return (f"Let's start with {obj.title}." if engine.response_language == "en-GB"
                else f"Comecemos por {obj.title}.")
    clarification = clarify_pending_email_purpose(engine, message) if not read_only else None
    if clarification is not None:
        return clarification
    if not read_only and engine.presence.can_use_tools():
        command = text.strip(" .!?")
        named = re.fullmatch(r"quero que voltes a (?:task|tarefa) d[oe] (?:e-?mail|mail) para (?:[oa] )?(.+)", command)
        if named:
            return try_resume_written_email(engine, recipient=named[1])
        if command == "voltou a email" and email_objects(engine._work_session):
            return ("Did you mean the email draft?" if engine.response_language == "en-GB"
                    else "Estavas a referir-te ao rascunho do email?")
    read = is_email_read_request(message) or (not read_only and _elliptical_email_reference(text))
    if (read_only and not read) or not (read or is_email_resume_request(message)) or not engine.presence.can_use_tools():
        return None
    if not read:
        return try_resume_written_email(engine)
    session = engine._work_session
    obj = current_email_object(session)
    if obj is None:
        return try_resume_written_email(engine)
    context = next((task for task in [session.active_task, *session.paused_task_stack]
                    if getattr(task, "active_artifact_id", "") == obj.id), None)
    draft = str(obj.payload.get("draft_content") or getattr(context, "parameters", {}).get("generated_draft") or "")
    if not draft:
        return try_resume_written_email(engine) or localize("artifact.no_content", engine.response_language)
    attention = set_attention(session, obj.id, FOCUS, source="voice_command")
    engine._queue_ui_event("attention_changed", {"object_states": dict(attention.object_states),
                                               "focus_object_id": attention.focus_object_id, "source": attention.source})
    engine._queue_semantic_object_sync(obj)
    session.export_focus = ("writing", obj.id)
    return draft


def clarify_pending_email_purpose(engine, message):
    session = engine._work_session
    task = session.writing_context
    if task is None or task.missing_fields or not engine.presence.can_use_tools():
        return None
    if session.active_task is not None and session.active_task.task_type != "compose_email":
        return None
    focus = getattr(session.attention, "focus_object_id", "")
    if focus and focus != task.active_artifact_id:
        return None
    match = re.fullmatch(r"(?:n[aã]o[,\s]+)?((?:apenas|s[oó])\s+(?:quero\s+)?(?:perguntar|pedir|dizer|confirmar)\s+.+?)[.!?]*", message.strip(), re.I)
    if not match:
        return None
    existing = task.purpose or task.subject
    ignored = {"email", "mail", "perguntar", "pedir", "dizer", "confirmar", "apenas", "quero", "para", "sobre", "isso", "isto", "elas", "eles", "saber", "podem", "pode", "podes", "queria"}
    topic_words = {word for word in re.findall(r"\w{4,}", normalize_for_matching(existing)) if word not in ignored}
    words = set(re.findall(r"\w+", normalize_for_matching(message)))
    if not (topic_words & words or words & {"email", "mail"}):
        return None
    clarification = match[1].rstrip(" .!?")
    if normalize_for_matching(clarification) not in normalize_for_matching(existing):
        task.purpose = f"{existing} {clarification}".strip()
        if message not in task.known_facts:
            task.known_facts.append(message)
    task.ttl = 4
    engine._ensure_pending_writing_artifact(task)
    engine._record_writing_workflow_trace(task)
    return writing_workflow_question(task, engine.response_language)


def writing_workflow_question(task, response_language="pt-PT"):
    missing = set(task.missing_fields)
    if {"project", "purpose"}.issubset(missing):
        return localize("writing.ask_project_purpose", response_language)
    for field in ("recipient", "project", "purpose"):
        if field in missing:
            return localize("writing.ask_" + field, response_language)
    if task.recipient:
        return localize("writing.confirm_recipient_draft", response_language, recipient=task.recipient)
    return localize("writing.ask_draft", response_language)


def try_resume_written_email(engine, *, recipient=""):
    session = engine._work_session
    contexts = [item for item in [session.active_task, *session.paused_task_stack]
                if getattr(item, "task_type", "") == "compose_email" and item.status not in {"completed", "cancelled"}]
    # Canonical tasks retain their existing resume executor and capacity checks.
    if contexts and session.writing_context is None and not recipient:
        return None
    if recipient:
        matches = [obj for obj in email_objects(session) if obj.kind == "writing_task"
                   and normalize_for_matching(obj.payload.get("recipient")) == recipient]
        if len(matches) != 1:
            return localize("writing.which_draft", engine.response_language)
        obj = matches[0]
    else:
        obj = current_email_object(session)
    if obj is None:
        if email_objects(session):
            return localize("writing.which_draft", engine.response_language)
        document = session.document_context
        if document is not None and document.prepared_action == "compose_email":
            return "Let's continue that email draft." if engine.response_language == "en-GB" else "Vamos continuar esse rascunho."
        if session.writing_context is not None:
            return writing_workflow_question(session.writing_context, engine.response_language)
        return localize("planner.resume_no_email", engine.response_language)
    if session.active_task is not None and session.active_task.task_type != "compose_email":
        engine._pause_active_task()
    attention = set_attention(session, obj.id, FOCUS, source="voice_command")
    engine._queue_ui_event("attention_changed", {"object_states": dict(attention.object_states),
                                               "focus_object_id": attention.focus_object_id, "source": attention.source})
    engine._queue_semantic_object_sync(obj)
    session.export_focus = ("writing", obj.id)
    if getattr(session.writing_context, "active_artifact_id", "") == obj.id:
        engine._record_writing_workflow_trace(session.writing_context)
        return writing_workflow_question(session.writing_context, engine.response_language)
    return ("The email draft is still here. What would you like to change?" if engine.response_language == "en-GB"
            else "O rascunho do email continua aqui. O que queres alterar?")
