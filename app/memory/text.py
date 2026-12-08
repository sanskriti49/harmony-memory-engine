"""Small lexical helpers shared by retrieval, grounding and deletion resolution."""

from __future__ import annotations

import re

_TOK = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an the and or but if of to in on at for from by with about as is am are was were be been being "
    "i me my mine you your yours we our it its this that these those he she they them his her their "
    "do does did have has had can could would should will shall may might must not no yes so just "
    "very really please also too what which who whom how when where why there here then than now "
    "get got make made some any all more most such only own same into over under again further once "
    "like want need know think tell told say said user prefers prefer".split()
)


def tokens(text: str) -> list[str]:
    return _TOK.findall((text or "").lower())


def content_stems(text: str) -> set[str]:
    return {t[:5] for t in tokens(text) if t not in STOP and len(t) > 1}


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def overlap(query: str, doc: str) -> float:
    """Fraction of the query's content stems found in doc."""
    q = content_stems(query)
    if not q:
        return 0.0
    return len(q & content_stems(doc)) / len(q)


def is_grounded(evidence: str, sources: list[str]) -> bool:
    """Evidence must come from user-authored text (verbatim modulo punctuation/case)."""
    ev = normalize(evidence)
    if len(ev) < 3:
        return False
    joined = " \n ".join(normalize(s) for s in sources)
    if ev in joined:
        return True
    ev_toks = tokens(evidence)
    src = set(tokens(" ".join(sources)))
    return len(ev_toks) >= 3 and sum(t in src for t in ev_toks) / len(ev_toks) >= 0.85


_ACKS = frozenset("""ok okay k kk yes yeah yep yup no nope nah sure thanks thank you thx ty cheers great good nice
cool perfect fine awesome lovely later bien gracias vale si lol haha hah lmao hmm hm ah oh wow done got it
noted right alright all right sounds good good ideas great ideas makes sense will do bye hi hello hey""".split())


def is_trivial_ack(text: str) -> bool:
    """True for pure acknowledgements/greetings ("perfect", "ok thanks", "Gracias!").

    Deliberately exact: every token must be an acknowledgement word, so short
    disclosures like "I'm vegan" are never skipped.
    """
    toks = tokens(text)
    return 0 < len(toks) <= 4 and all(t in _ACKS for t in toks)
