"""Evidence boundaries for observed world, screen and training claims in chat.

This bounded backstop does not execute tools or certify arbitrary world facts.
Stable background is deliberately not proof of an observation or an episode.
"""
import re
import unicodedata

from assistant.project_recall_fidelity import build_contract


def _normal(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)).replace("\u2019", "'")


def _positive(text, *, allow_negative=False):
    text = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`', "", text)
    denied = r"\b(?:nao|not|never|don't|didn't)\b"
    return [c for c in re.split(r"[.!?;\n]", _normal(text)) if c.strip()
            and "?" not in text and not re.search(
                r"\b(?:talvez|maybe|if|se|ontem|yesterday|might|could|gostava|considering)\b", c)
            and (allow_negative or not re.search(denied, c))]


_WEATHER_VALUES = (r"\b(?:sol|ensolarad\w*|sunny|sunshine)\b", r"\b(?:chover|chuva|rainy|raining)\b",
                   r"\b(?:nublado|cloudy|overcast)\b", r"\b(?:nevar|neve|snowing|snowy)\b",
                   r"\b(?:agradavel|pleasant|lovely)\b")
_WEATHER = r"\b(?:que tempo|tempo.*esta|weather.*is|(?:it is|it's) (?:sunny|raining|cloudy|snowing)|esta (?:sol|a chover|nublado|a nevar))\b"
_GYM = r"\b(?:ginasio|gym)\b"
_DAYS = r"\b(?:segunda\w*|terca\w*|quarta\w*|quinta\w*|sexta\w*|sabado\w*|domingo\w*|monday\w*|tuesday\w*|wednesday\w*|thursday\w*|friday\w*|saturday\w*|sunday\w*)\b"
_SERIES_SCREEN = r"\b(?:serie|series|show)\b.*\b(?:ecra|screen)\b"


def guard_conversational_claims(reply, message, history, language, background=()):
    users = [m.get("content", "") for m in history[-8:] if m.get("role") == "user"] + [message]
    evidence = [c for text in users for c in _positive(text)]
    weather_evidence = [c for text in users for c in _positive(text, allow_negative=True)]
    habitual = evidence + [c for text in background for c in _positive(text)]
    projects = {p for c in evidence for p in re.findall(r"\b(?:projeto|project) ([\w-]+)", c) if p not in {"de", "do", "da", "is"}}
    contracts = {p: build_contract(p, [dict(source="CONVERSATION_HISTORY", text=c) for c in evidence
                                      if re.search(r"\b" + re.escape(p) + r"\b", c)]) for p in projects}
    kept, blocked = [], False
    claims = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`', lambda m: " " * len(m[0]), reply)
    for part in re.finditer(r"[^.!?]+[.!?]?", reply):
        sentence = part[0]
        text = _normal(claims[part.start():part.end()].strip())
        if re.match(r"^(?:if |se |perhaps |talvez |i (?:don't|do not) know|nao sei)", text):
            kept.append(sentence.strip())
            continue
        unsupported = False
        if re.search(r"\b(?:you(?:'ve| have| are| were)(?: been)?|tens estado|andas|estas)\b.{0,24}\b(?:busy|occupied|ocupad[oa]|atarefad[oa])\b", text):
            unsupported |= not any(re.search(
                r"\b(?:i(?:'ve| have| am|'m| was)(?: been)?|tenho estado|ando|estou)\b.{0,24}\b(?:busy|occupied|ocupad[oa]|atarefad[oa])\b", c)
                for c in evidence)
        stay = re.search(r"\b(?:your (?:time|stay) in|tua estadia em) ([\w'-]+(?: [\w'-]+){0,3}?)(?= (?:been|is|has|was|tem|esta)\b|[.!?]|$)", text)
        if stay:
            location = re.escape(stay[1])
            unsupported |= not any(re.search(
                r"\b(?:i(?:'m| am| was|'ve been| have been)|estou|estive|tenho estado|moro|vivo)\b.*\b(?:in|em) " + location + r"\b", c)
                for c in evidence)
        weather = re.search(_WEATHER, text)
        values = [pattern for pattern in _WEATHER_VALUES if weather and re.search(pattern, text[weather.start():])]
        if weather and values:
            places = re.findall(r"\b(?:em|in) ([a-z]+)\b", text)
            negative = bool(re.search(r"\b(?:nao|not)\b", text))
            unsupported = not any(all(re.search(pattern, c) for pattern in values) and all(re.search(r"\b" + p + r"\b", c) for p in places)
                                  and bool(re.search(r"\b(?:nao|not)\b", c)) == negative
                                  and not re.search(r"\b(?:like|likes|gosto|gosta|prefer)\b", c) for c in weather_evidence)
        if re.search(r"\b(?:fiz (?:a )?limpeza|limpei|atualizei|i (?:cleaned|updated))\b.*\b(?:ficheiros|programas|files|programs)\b", text):
            unsupported = True
        if re.search(r"\b(?:pinto|i paint)\b.*\b(?:aguarelas|watercolours?)\b", text):
            unsupported = True  # Echo has no physical painting activity.
        if re.search(r"\b(?:manter|mantido|maintain\w*)\b.*\b(?:tradicao|tradition)\b", text):
            unsupported |= not any(re.search(r"\b(?:manter|mantido|maintain\w*)\b.*\b(?:tradicao|tradition)\b", c) for c in evidence)
        if not re.match(r"^(?:could |would |poderia |sera que )", text):
            unsupported |= any(re.search(r"\b" + re.escape(p) + r"\b", text)
                               and "unsupported_domain_detail" in contract.check(text, require_all=False)
                               for p, contract in contracts.items())
        if re.search(r"\b(?:vou (?:verificar|acompanhar|observar)|i(?:'ll| will) (?:check|monitor|follow))\b", text) and re.search(
                r"\b(?:noticia\w*|news|ecra|screen|treino\w*|training|workouts?)\b", text):
            unsupported = True  # No execution receipt exists in this conversational path.
        if re.search(_SERIES_SCREEN, text):
            unsupported |= not any(re.search(_SERIES_SCREEN, c) for c in evidence)
        if re.search(r"\b(?:foi|was|did|fizeste)\b.*\b(?:treino de forca|strength training)\b", text):
            unsupported |= not any(re.search(r"treino de forca|strength training", c) for c in evidence)
        if re.search(_GYM, text) and re.search(_DAYS, text):
            neutral = sentence.endswith("?") and re.match(r"^(?:vais |do you go )", text)
            unsupported |= not neutral and not any(re.search(_GYM, c) and re.search(_DAYS, c) for c in habitual)
        if re.search(r"keeping up with.*gym|prioriti[sz]ing.*physical activity", text):
            unsupported |= not any(re.search(r"keeping up|regularly|prioriti[sz]|tenho mantido|regularmente", c)
                                   and re.search(r"gym|physical activity|ginasio|atividade fisica", c) for c in evidence)
        if unsupported:
            blocked = True
        else:
            kept.append(sentence.strip())
    if not blocked:
        return reply
    return " ".join(kept) or ("I see." if language == "en-GB" else "Percebo.")
