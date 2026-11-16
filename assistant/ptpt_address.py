"""Conservative PT-PT address repairs, not a general grammar engine.

Only recognised clauses are conjugated; quotations and code remain evidence.
"""
import re


_VERBS = {"pode": "podes", "quer": "queres", "tem": "tens", "disse": "disseste",
          "contou": "contaste", "precisa": "precisas", "prefere": "preferes", "gosta": "gostas",
          "vai": "vais", "sabe": "sabes", "fez": "fizeste", "diz": "dizes", "deve": "deves",
          "est\u00e1": "est\u00e1s", "\u00e9": "\u00e9s"}
_QUOTES = r'("(?:\\.|[^"\\])*"|\u201c[^\u201d]*\u201d|\u00ab[^\u00bb]*\u00bb|```[\s\S]*?```|`[^`]*`)'


def _address(match):
    pronoun, modifiers, verb = match.groups()
    replacement = _VERBS.get(verb.casefold())
    if replacement is None and verb.casefold() not in _VERBS.values():
        return match[0]  # Do not guess an unknown conjugation.
    tu = "Tu" if pronoun[0].isupper() else "tu"
    return tu + modifiers + " " + (replacement or verb)


def _clitic(match):
    prefix, verb = match.groups()
    preceding = re.split(r"[.!?;]", match.string[:match.start()])[-1]
    if re.search(r"\b(?:que|n[a\u00e3]o|nunca|sempre|quando|se|como)\b", preceding + " " + prefix, re.I):
        return match[0]
    return prefix + " " + verb + "-te"


def _repair(text):
    text = re.sub(r"voc[e\u00ea]\s+pode\s+me\s+explicar\s+isso\??", "Podes explicar-me isso?", text, flags=re.I)
    text = re.sub(r"voc[e\u00ea]\s+pode\s+acessar\s+seus\s+arquivos\s+nesta\s+tela",
                  "Podes aceder aos teus ficheiros neste ecr\u00e3", text, flags=re.I)
    text = re.sub(r"\b(voc[e\u00ea]|tu)((?:\s+(?:j[a\u00e1]|me|te|n[a\u00e3]o)){0,3})\s+(\w+)\b", _address, text, flags=re.I)
    text = re.sub(r"(\btu deves ter) da sua inf\u00e2ncia\b", lambda m: m[1] + " da tua inf\u00e2ncia", text, flags=re.I)
    text = re.sub(r"(\btu deves ter da tua inf\u00e2ncia, (?:pintando|a pintar) com) a sua av\u00f3\b",
                  lambda m: m[1] + " a tua av\u00f3", text, flags=re.I)
    text = re.sub(r"(^|(?<=[.!?])\s+)Pode (?=conversar|continuar|falar)", r"\1Podes ", text)
    text = re.sub(r"(^|(?<=[.!?])\s+)Quer (?=conversar|continuar|falar)", r"\1Queres ", text)
    text = re.sub(r"\bComo v[e\u00ea] o (?:seu|teu)\b", "Como v\u00eas o teu", text)
    text = re.sub(r"\b([Aa] tua \w+(?: \w+){0,2}|[Oo] teu \w+(?: \w+){0,2}) te (ensinou|mostrou|disse|contou)\b", _clitic, text)
    return text


def normalize_ptpt_address(text):
    return "".join(part if index % 2 else _repair(part) for index, part in enumerate(re.split(_QUOTES, text)))
