"""Split a reply into sentences for speech.

The voice synthesises the whole reply before it plays anything; a 100-character
reply waits about 1.8 s, a 250-character one over 4 s. Spoken sentence by
sentence, the first sound comes after the first sentence only (about 0.5 s).
The split has to be right, because a wrong one is heard as a pause in the
middle of "Dr. Silva" or "3.5".

Returns the text unsplit (one chunk) whenever it is short or has no safe place
to split, so the caller's existing single-file path stays the fallback.
"""

from __future__ import annotations

import re

# Below this, splitting gains nothing: the whole reply is ready in well under a second.
MIN_TEXT_CHARS = 60
# A chunk shorter than this ("Sir.", "Yes.", "Ok.") is joined to a neighbour: the
# voice reads a lone fragment badly, and it would add a pause for no gain.
MIN_CHUNK_CHARS = 12

# Words whose full stop does not end a sentence. Lower-case, without the stop.
_ABBREVIATIONS = frozenset(
    """mr mrs ms dr dra prof profa sr sra srs sras eng enga arq st sta jr sr vs etc no nº n fig vol pp pag pág tel
    av r ex exmo exma lda ltd inc co dept approx ca cf al a.m p.m e.g i.e p.ex""".split()
)
# A sentence end: . ! ? … (possibly repeated, possibly followed by a closing quote or bracket), then whitespace.
_BOUNDARY = re.compile(r"([.!?…]+[\"'”’»)\]]*)(\s+)")


def _ends_sentence(before: str, mark: str, after: str) -> bool:
    """Is the punctuation `mark`, found after `before` and followed by `after`, a real sentence end?"""
    if not after:
        return False
    if mark[0] in "!?…" or mark.startswith(".."):
        return True
    word = re.search(r"([\w.ºª'’-]+)$", before)
    last = word.group(1) if word else ""
    bare = last.lower().rstrip(".")
    if bare in _ABBREVIATIONS:
        return False
    # An initial ("J. Silva") or a single letter is not a sentence.
    if len(bare) == 1 and bare.isalpha():
        return False
    # An ordinal written with a stop ("2.º", "1.ª") continues with its marker.
    if after[0] in "ºª":
        return False
    # The next sentence starts with a capital, a digit, a quote, a bracket or a dash;
    # a lower-case letter means the stop was inside the sentence.
    return bool(re.match(r"[\"'“‘«(\[¿¡—–-]*[A-ZÀ-ÖØ-Þ0-9]", after))


def _split_line(line: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(line):
        if _ends_sentence(line[start:match.start()], match.group(1), line[match.end():]):
            sentences.append(line[start:match.end(1)].strip())
            start = match.end()
    rest = line[start:].strip()
    if rest:
        sentences.append(rest)
    return sentences


def _join_short(chunks: list[str]) -> list[str]:
    """Join every chunk shorter than MIN_CHUNK_CHARS to a neighbour: forward when
    there is one, otherwise back onto the previous chunk."""
    joined: list[str] = []
    carry = ""
    for chunk in chunks:
        current = f"{carry} {chunk}".strip() if carry else chunk
        if len(current) < MIN_CHUNK_CHARS:
            carry = current
            continue
        joined.append(current)
        carry = ""
    if carry:
        if joined:
            joined[-1] = f"{joined[-1]} {carry}"
        else:
            joined.append(carry)
    return joined


def split_for_speech(text: str) -> list[str]:
    """The reply as chunks to speak in order. One chunk means "do not split"."""
    clean = str(text or "").strip()
    if not clean:
        return []
    if len(clean) < MIN_TEXT_CHARS:
        return [clean]
    try:
        chunks = [sentence for line in clean.splitlines() if line.strip() for sentence in _split_line(line.strip())]
        chunks = _join_short(chunks)
    except Exception:  # noqa: BLE001 - any surprise in the split falls back to the whole reply
        return [clean]
    # Nothing may be lost or reordered; if the pieces do not add up, speak the whole reply.
    if not chunks or " ".join(" ".join(chunks).split()) != " ".join(clean.split()):
        return [clean]
    return chunks
