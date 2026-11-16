"""Explicit, bounded replacement of a saved personal field; no model decisions."""
import re
import sqlite3
import unicodedata


def _normal(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def correct_saved_fact(engine, message, state):
    text = _normal(message.strip())
    match = re.fullmatch(
        r"(?:(?:no projeto|in (?:the )?project) ([\w-]+),? )?"
        r"(?:corrige|correct|update) (?:a |o |the |my |meu |minha )*"
        r"(responsavel|person responsible|owner|treinador|coach)\s*:\s*"
        r"(?:e |is |it is )?([^,;!?]+),\s*(?:nao|not) ([^.!?]+)[.!]?", text)
    if not match:
        return None
    english = engine.response_language == "en-GB"
    state.pending = ""
    project, field, new, old = match.groups()
    role = r"respons[a\u00e1]vel|person responsible|owner" if field in {"responsavel", "person responsible", "owner"} else r"treinador|coach"
    pattern = re.compile(r"\b(?:" + role + r")\s+(?:e|is|chama-se)\s+" + re.escape(old.strip())
                         + r"(?=[.;,!?]|$|\s+(?:e|and)\s+(?:o|a|the)\b)", re.I)
    model = engine.personal_model
    matches = []
    for entry in model.list_entries() if model is not None else []:
        normalized = _normal(entry.description)
        if (entry.status in {"ativo", "confirmado"} and entry.confidence >= 90
                and len(normalized) == len(entry.description)
                and (not project or re.search(r"\b(?:projeto|project) " + re.escape(project) + r"\b", normalized))):
            hits = list(pattern.finditer(normalized))
            if len(hits) == 1:
                matches.append((entry, hits[0]))
    if len(matches) != 1:
        return ("Which saved fact should I correct?" if english else "Que facto guardado queres corrigir?")
    entry, hit = matches[0]
    # Slice the user's original spelling, rather than persisting normalised names.
    raw_new = re.search(r":\s*(?:[e\u00e9] |is |it is )?([^,;!?]+),", message, re.I)[1].strip()
    old_start = hit.end() - len(old.strip())
    description = entry.description[:old_start] + raw_new + entry.description[hit.end():]
    try:
        updated = model.add_or_update_entry(category=entry.category, key=entry.key, description=description,
            confidence=100, evidence="Explicit correction: " + message, source=entry.source, status="confirmado")
        stored = next((item for item in model.list_entries() if item.id == entry.id), None)
        if stored is None or stored.description != description or updated.id != entry.id:
            raise RuntimeError("correction not persisted")
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        return "I couldn't update that saved fact." if english else "N\u00e3o consegui atualizar esse facto guardado."
    state.last_saved_id = entry.id
    if engine._turn_trace is not None:
        engine._turn_trace["personal_memory_written"] = True
    return f'Updated: "{description}".' if english else f'Atualizei: "{description}".'
