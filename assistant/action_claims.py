"""Guards for execution claims, distinct from drafts and quoted content."""
import re

from assistant.text_matching import contains_any_phrase, normalize_for_matching


def unquoted_text(response):
    return normalize_for_matching(re.sub(r'"[^"\n]*"|“[^”\n]*”|`[^`]*`', "", response)).replace("’", "'")


def unsupported_send_claim(response, tools_used=()):
    if any(name in {"send_email", "send_mail"} for name in tools_used):
        return ""
    text = unquoted_text(response)
    for sentence in re.split(r"[.!?;\n]", text):
        if re.search(r"\b(?:nao|nunca|not|never|haven't|hasn't|didn't|don't)\b", sentence):
            continue
        match = re.search(
            r"\b(?:enviei|mandei|i(?:'ve| have)?\s+(?:already\s+)?(?:sent|emailed|forwarded)|"
            r"(?:o (?:email|mail)|a mensagem)\s+(?:ja\s+)?(?:foi|esta)\s+enviad[oa]|"
            r"(?:the (?:email|mail|message)|it)\s+(?:has been|was|is)\s+(?:already\s+)?sent)\b", sentence)
        if match:
            return match[0]
    return ""


def send_not_executed_response(language):
    return ("I haven't sent the email. I can prepare the draft, but I can't send emails."
            if language == "en-GB" else
            "Não enviei o email. Posso preparar o rascunho, mas não consigo enviar emails.")


def guard_external_access_claim(response, language, tools_used=()):
    """No mailbox reader or remote Codex session is integrated in this runtime.

    An unrelated tool or an earlier assistant assertion is not an access receipt.
    Quoted drafts, denials and explicitly attributed user reports are not receipts
    either, but they may be repeated as such without claiming live access.
    """
    for sentence in re.split(r"(?<=[.!?])\s+|\n", unquoted_text(response)):
        if (sentence.rstrip().endswith("?") or re.search(
                r"\b(?:nao|nunca|not|never|haven't|hasn't|didn't|don't|can't|cannot)\b", sentence)
                or re.match(r"\s*(?:you (?:said|told me)|disseste|segundo o que disseste)\b", sentence)):
            continue
        mailbox = re.search(r"\b(?:inbox|email account|mailbox|caixa de (?:email|correio)|conta de email)\b", sentence)
        remote = re.search(r"\bi(?:'m| am|'ve| have)? (?:accessing|accessed)\b.*\b(?:remotely|remote|codex)\b", sentence)
        access = re.search(r"\b(?:i(?:'ve| have)? (?:accessed|checked|read)|acedi|consultei|verifiquei)\b", sentence)
        live_data = re.search(r"\b(?:has|have|contains?|tem|tens)\s+\d+\b|\b(?:is set to|address is|endereco e)\b", sentence)
        shown = re.search(r"\b(?:here(?:'s| is)|aqui esta)\b", sentence)
        if remote or (mailbox and (access or live_data or shown)):
            if remote:
                return ("I haven't accessed any remote folders. I can only describe files that were actually read."
                        if language == "en-GB" else
                        "N\u00e3o acedi a pastas remotas. S\u00f3 posso descrever ficheiros que tenham sido realmente lidos.")
            return ("I haven't accessed your email account, so I can't verify its contents or address. I can help with an email draft."
                    if language == "en-GB" else
                    "N\u00e3o acedi \u00e0 tua conta de email, por isso n\u00e3o posso confirmar o conte\u00fado nem o endere\u00e7o. Posso ajudar com um rascunho.")
    return response


_REQUESTS = ("abre", "abrir", "mostra", "mostrar", "foca", "minimiza", "compacta", "esconde", "oculta")
_SUCCESS = ("i opened", "esta a abrir", "abri", "ja abri", "minimizei", "minimizado", "escondi", "foquei", "esta em foco")
_OPEN_REQUEST_RE = re.compile(r"^(?:please )?open\s|\b(?:can|could|would) you (?:please )?open\b|\bplease open\b")


def unsupported_draft_edit_claim(response):
    return re.search(
        r"\b(?:here(?:'s| is) the (?:corrected|updated|revised) draft|"
        r"i(?:'ve| have)?\s+(?:corrected|updated|revised|edited)\s+(?:the |your )?(?:draft|email)|"
        r"(?:corrigi|alterei|atualizei)\s+(?:o |teu )?(?:rascunho|email))\b", unquoted_text(response))


def detect_ungrounded_workspace_operation_claim(user_message, response):
    if unsupported_draft_edit_claim(response):
        return "draft_edit_without_execution"
    write_claim = re.search(
        r"\b(?:i(?:'ve| have)?\s+(?:saved|stored|created|added|written)|"
        r"(?:it|the (?:task|file|email|note|draft))\s*(?:'s|is|was|has been)\s+(?:saved|stored|created|added))\b",
        unquoted_text(response),
    )
    if write_claim:
        return write_claim[0]
    message = normalize_for_matching(user_message)
    if not (contains_any_phrase(message, _REQUESTS) or _OPEN_REQUEST_RE.search(message.strip())):
        return ""
    text = normalize_for_matching(response)
    return next((marker for marker in _SUCCESS if marker in text), "")
