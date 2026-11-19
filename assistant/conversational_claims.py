"""Evidence boundaries for observed world, screen and training claims in chat.

This bounded backstop does not execute tools or certify arbitrary world facts.
Stable background is deliberately not proof of an observation or an episode.
"""
import re
import unicodedata

from assistant.project_recall_fidelity import build_contract
from assistant.core_profile import _TOPIC_ALIASES


def _normal(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)).replace("\u2019", "'")


def _positive(text, *, allow_negative=False):
    text = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`', "", text)
    denied = r"\b(?:nao|not|never|don't|didn't)\b"
    return [c for c in re.split(r"[.!?;\n]", _normal(text)) if c.strip()
            and "?" not in text and not re.search(
                r"\b(?:talvez|maybe|if|se|ontem|yesterday|might|could|gostava|considering)\b", c)
            and (allow_negative or not re.search(denied, c))]


_GOAL_ACTIONS = (r"improv\w*|melhor\w*|aperfeico\w*", r"learn\w*|aprend\w*", r"understand\w*|perceb\w*|compreend\w*")
_GOAL_USER = r"(?:i (?:want to|would like to|am interested in)|i'd like to|i'm interested in|quero|gost(?:ava|aria) de|tenho interesse em)"
_GOAL_YOU = r"(?:you (?:want to|would like to|are interested in)|you'd like to|you're interested in|queres|gost(?:avas|arias) de|tens interesse em)"


def _personal_goals(text, subject, *, denied=False):
    # A closed predicate check, not a general translator or inference engine.
    text = _normal(re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`', "", text))
    for clause in re.split(r"[.!?;:\n]", text):
        negative = r"\b(?:do not|don't|didn't|no longer|nao|not|never)\s+"
        if bool(re.search(negative, clause)) != denied:
            continue
        clause = re.sub(negative, "", clause)
        for action, pattern in enumerate(_GOAL_ACTIONS):
            match = re.search(r"\b" + subject + r" (?:" + pattern + r")\b(.*)", clause)
            if match and not re.search(r"\b(?:if|se|talvez|maybe|might)\b", clause[:match.start()]):
                words = set(re.findall(r"\b\w{4,}\b", match[1]))
                words -= {"your", "minha", "meus", "minhas", "skills", "skill", "technique", "techniques", "tecnica", "tecnicas",
                          "novas", "novos", "with", "about", "this", "that", "them", "more", "some", "para", "mais"}
                terms = {word.rstrip("s") for word in words}
                terms.update("alias:" + str(i) for i, group in enumerate(_TOPIC_ALIASES) if words & group)
                yield action, terms


def guard_personal_goal_claims(reply, message, history, language, background=()):
    """An interest or Echo's previous reply is not a user-requested learning goal."""
    sources = [*background, *(m.get("content", "") for m in history if m.get("role") == "user"), message]
    goals = []
    for source in sources:
        if "?" in source:
            request = re.fullmatch(r"(?:(?:can|could|would) you help me(?: to)?|(?:podes|poderias) ajudar-me a) ([^?]+)\?", _normal(source).strip())
            if request:
                # An explicit help request establishes this immediate goal,
                # not a permanent personal fact or permission to execute tools.
                goals.extend(_personal_goals("I want to " + request[1], _GOAL_USER))
            continue
        for action, terms in _personal_goals(source, _GOAL_USER, denied=True):
            goals = [(known, subjects) for known, subjects in goals if action != known or not terms & subjects]
        goals.extend(_personal_goals(source, _GOAL_USER))
    kept, blocked = [], False
    masked = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|`[^`]*`', lambda m: " " * len(m[0]), reply)
    for part in re.finditer(r"[^.!?]+[.!?]?", reply):
        text = masked[part.start():part.end()]
        if part[0].endswith("?"):
            text, tag = re.subn(r",\s*(?:i suppose|right|don't you|aren't you|isn't that right|nao e|certo)\s*\?$", "", _normal(text).strip())
            neutral = re.match(r"^(?:(?:do|would|are|can|could) you\b|perhaps\b|maybe\b|if\b|se\b)", text)
            # English declarative questions and explicit PT confirmation tags
            # can assert a goal. Unmarked PT questions remain neutral offers.
            declarative = re.search(r"\byou(?:'re| are| want to|'d| would)\b", text)
            claims = list(_personal_goals(text, _GOAL_YOU)) if not neutral and (tag or declarative) else []
        else:
            claims = list(_personal_goals(text, _GOAL_YOU))
        if any(not any(action == known and terms & subjects for known, subjects in goals) for action, terms in claims):
            blocked = True
        else:
            kept.append(part[0].strip())
    return (" ".join(kept) or ("I see." if language == "en-GB" else "Percebo.")) if blocked else reply


# Closed activity types: these patterns do not validate dates or arbitrary plans.
_PLAN_OBJECT = r"(?:(?:um|uma|o|a|an?|the) )?"
# Noun, source action, relative-clause verb, accepts a dated 'have' event.
_FUTURE_ACTIVITIES = (
    (r"(?:pinturas?|paintings?)", r"(?:pintar|paint(?:ing)?|(?:fazer|criar|make|create) " + _PLAN_OBJECT + r"(?:pinturas?|paintings?))", r"(?:fazer|pintar|criar|make|paint|create)", False),
    (r"(?:viage(?:m|ns)|trips?)", r"(?:viajar|travel|(?:fazer|make|take|go on) " + _PLAN_OBJECT + r"(?:viage(?:m|ns)|trips?))", r"(?:fazer|realizar|make|take)", True),
    (r"(?:reuniao|reunioes|meetings?)", r"(?:ter|have|attend) " + _PLAN_OBJECT + r"(?:reuniao|reunioes|meetings?)", r"(?:ter|realizar|have|attend)", True),
    (r"(?:relatorios?|reports?)", r"(?:fazer|escrever|preparar|write|prepare) " + _PLAN_OBJECT + r"(?:relatorios?|reports?)", r"(?:escrever|preparar|write|prepare)", False),
)
_SELF_PLAN = r"^(?:(?:eu )?(?:vou|planeio|tenciono|estou a planear)|i (?:will|plan to|intend to)|i(?:'m| am) (?:going|planning) to|i'll)\s+(.+)"
_UPCOMING_CUE = r"\b(?:amanha|tomorrow|next|proxim[ao]|segunda|terca|quarta|quinta|sexta|sabado|domingo|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"


def guard_future_activity_claims(reply, message, history, language, background=()):
    """A liking/habit is not evidence of 'the activity you are going to do'."""
    scheduled = {}
    sources = [*background, *(m.get("content", "") for m in history if m.get("role") == "user"), message]
    for source in sources:
        source = _normal(re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|\u00ab[^\u00bb\n]*\u00bb|`[^`]*`', "", source)).replace("won't", "will not")
        for part in re.findall(r"[^.!?;\n]+[.!?;]?", source):
            text = part.strip()
            if text.endswith("?") or re.search(r"\b(?:if|se|maybe|talvez|might|could)\b", text):
                continue
            denied = bool(re.search(r"\b(?:nao|not|never|no longer)\b", text))
            text = " ".join(re.sub(r"\b(?:nao|not|never|no longer)\b", "", text).split())
            text = re.sub(r"^(?:ja|agora|now|hoje|today|amanha|tomorrow)[, ]+", "", text)
            plan = re.match(_SELF_PLAN, text)
            upcoming = bool(re.search(_UPCOMING_CUE, part))
            present = re.match(r"^(?:i'm|i am|estou a) (.+)", text) if upcoming else None
            held = re.match(r"^(?:tenho|i have|i've got) (.+)", text) if upcoming or denied else None
            for kind, (noun, action, _, can_have_event) in enumerate(_FUTURE_ACTIVITIES):
                body = plan[1] if plan else present[1] if present else ""
                if (body and re.match(action + r"\b", body)) or (can_have_event and held and re.match(_PLAN_OBJECT + noun + r"\b", held[1])):
                    scheduled[kind] = not denied
    masked = re.sub(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d|\u00ab[^\u00bb\n]*\u00bb|`[^`]*`', lambda m: " " * len(m[0]), reply)
    kept, blocked = [], False
    for part in re.finditer(r"[^.!?]+[.!?]?", masked):
        text = _normal(part[0])
        unsupported = any(not scheduled.get(kind, False) and re.search(
            r"\b" + noun + r"\s+(?:que (?:tu )?(?:vais|iras)|(?:(?:that|which) )?(?:you(?:'re| are) going to|you'll|you will))\s+" + verb + r"\b", text)
            for kind, (noun, _, verb, _) in enumerate(_FUTURE_ACTIVITIES))
        if unsupported:
            blocked = True
        else:
            kept.append(reply[part.start():part.end()].strip())
    return (" ".join(kept) or ("I see." if language == "en-GB" else "Percebo.")) if blocked else reply


_WEATHER_VALUES = (r"\b(?:sol|ensolarad\w*|sunny|sunshine)\b", r"\b(?:chover|chuva|rainy|raining)\b",
                   r"\b(?:nublado|cloudy|overcast)\b", r"\b(?:nevar|neve|snowing|snowy)\b",
                   r"\b(?:agradavel|pleasant|lovely)\b")
_WEATHER = r"\b(?:que tempo|tempo.*esta|weather.*is|(?:it is|it's) (?:sunny|raining|cloudy|snowing)|esta (?:sol|a chover|nublado|a nevar))\b"
_GYM = r"\b(?:ginasio|gym)\b"
_DAYS = r"\b(?:segunda\w*|terca\w*|quarta\w*|quinta\w*|sexta\w*|sabado\w*|domingo\w*|monday\w*|tuesday\w*|wednesday\w*|thursday\w*|friday\w*|saturday\w*|sunday\w*)\b"
_SERIES_SCREEN = r"\b(?:serie|series|show)\b.*\b(?:ecra|screen)\b"


def guard_conversational_claims(reply, message, history, language, background=()):
    if (re.fullmatch(r"(?:(?:ajuda-me a|preciso de|quero|gostava de) )?desligar "
                     r"(?:depois do trabalho|ao fim do dia|no fim do dia)[.!?]*", _normal(message).strip())
            and re.search(r"\b(?:shut[ -]?down|shutting down|"
                          r"(?:shut|turn|switch|power) (?:down|off)\b.{0,35}\b(?:computer|pc|laptop)|"
                          r"(?:shut|turn|switch|power)\b.{0,35}\b(?:computer|pc|laptop)\b.{0,8}\b(?:down|off)|"
                          r"deslig\w* (?:o |este |teu )?(?:computador|pc|portatil))\b", _normal(reply))):
        return ("Try a short walk after work to help you unwind." if language == "en-GB"
                else "Experimenta dar um passeio curto ao fim do dia para descontrair.")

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
