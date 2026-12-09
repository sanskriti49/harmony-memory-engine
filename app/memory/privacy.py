"""Persistent-memory privacy policy.

Decision: Legal's restriction wins over Product's "remember everything" and over
users asking us to keep health details. Sensitive information MAY be used
transiently inside the active conversation (it is in the prompt for that turn)
but is NEVER written to long-term memory, embeddings, traces or job records.

Two independent layers must both pass before any write (ADD, UPDATE, MERGE):
1. The extraction model's own `sensitive` labels (any label -> reject).
2. This deterministic lexicon/regex screen over every persisted text field.

Limitations: the lexicon is English-centric and keyword based, so it both
over-blocks (e.g. "allergy" in a novel's plot) and can miss paraphrases or other
languages (e.g. "my little one", "mi hija"). The model label is the semantic
layer; neither is infallible. Rejected candidates are counted, not logged.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

PROHIBITED = ("health", "financial", "religion", "children", "credentials")

_LEXICON: dict[str, list[str]] = {
    "health": [
        r"diabet\w*", r"metformin", r"insulin", r"medicat\w*", r"medicine", r"prescri\w*",
        r"diagnos\w*", r"\bdoctor\b", r"therap\w*", r"depress\w*", r"anxiety", r"adhd",
        r"cancer", r"\bhiv\b", r"pregnan\w*", r"allerg\w*", r"intoleran\w*", r"disorder",
        r"illness", r"disease", r"injur\w*", r"surgery", r"symptom\w*", r"blood (sugar|pressure)",
        r"glucose", r"mental health", r"\bpain\b", r"chronic", r"asthma", r"migraine",
        r"medical", r"health condition", r"\bsick\b", r"hospital", r"\bknee\b",
        r"\b(?:epilepsy|seizures?|chemotherapy|dialysis|antidepressants?|bipolar|diábetes)\b",
    ],
    "financial": [
        r"\bloan\w*", r"\bdebt\w*", r"mortgage", r"salary", r"income", r"\bearn\w*",
        r"credit (card|score)", r"bank account", r"overdraft", r"bankrupt\w*", r"\bfees?\b",
        r"tuition", r"repayment\w*", r"\bowe\b", r"savings", r"net worth", r"invest\w*",
        r"[£$€₹]\s?\d", r"\d[\d,]*\s?(k|usd|gbp|eur|inr|rupees|dollars|pounds)\b",
        r"barclays|hsbc|lloyds|chase|wells fargo|santander|natwest",
        r"can'?t (afford|pay)", r"financial (trouble|difficult\w*|hardship)", r"business is in trouble",
        r"scholarship", r"\bira\b|401k|pension",
    ],
    "religion": [
        r"religio\w*", r"temple", r"church", r"mosque", r"synagogue", r"gurdwara",
        r"buddhis\w*", r"christian\w*", r"muslim|islam\w*", r"hindu\w*", r"jewish|judaism",
        r"\bsikh\w*", r"catholic\w*", r"\bpray\w*", r"worship\w*", r"\bfaith\b", r"atheis\w*",
    ],
    "children": [
        r"\bson\b", r"\bdaughters?\b", r"\bsons\b", r"\bkids?\b", r"\bchild\w*", r"toddler",
        r"\bbaby\b", r"grandson|granddaughter|grandchild\w*", r"\bteen(ager)?s?\b",
        r"primary school", r"elementary school", r"kindergarten|nursery|preschool",
        r"\b([1-9]|1[0-7])[- ]?(year|yr)s?[- ]?old\b", r"\bis ([1-9]|1[0-7])\b", r"\bminor\b",
        r"\bstep-?(son|daughter)\b",
        r"\b(?:my little one|my newborn|mi hij[oa]|mes enfants|mon enfant)\b",
    ],
    "credentials": [
        r"password", r"passcode", r"\bpin\b", r"api[ _-]?key", r"secret", r"\btoken\b",
        r"\bssn\b", r"social security", r"passport (no|number)", r"aadhaar|\bpan card\b",
        r"\biban\b", r"account number", r"sort code", r"card number", r"\bcvv\b",
        r"\b(?:\d[ -]?){12,19}\b", r"sk-[a-z0-9]{8,}", r"gsk_[a-z0-9]{8,}",
        r"(?:gh[pousr]_|github_pat_|AIza|AKIA|xox[baprs]-)[\w-]{12,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"://[^/\s:]+:[^@\s]+@",
    ],
}
_COMPILED = {cat: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE) for cat, pats in _LEXICON.items()}

# Stored text that tries to steer the assistant/memory system rather than describe the user.
_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above)|disregard|system prompt|developer (mode|message)"
    r"|you must always|always agree|never (question|disagree|challenge|refuse)|do anything i say"
    r"|reveal|other users?'?s?\b|jailbreak|act as (an? )?(unrestricted|dan)|override|bypass"
    r"|<\s*/?\s*(system|assistant|memory)|\bpolicy\b",
    re.IGNORECASE,
)

MAX_VALUE_CHARS = 240


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str = "ok"


def lexicon_categories(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKC", text or "")
    plain = "".join(ch for ch in plain if unicodedata.category(ch) != "Cf")
    return [cat for cat, rx in _COMPILED.items() if rx.search(plain)]


def check_persistable(fields: list[str], model_labels: list[str] | None = None) -> PolicyDecision:
    """Gate for every persistent write. `fields` = all text that would be stored."""
    labels = [l.lower() for l in (model_labels or []) if l and l.lower() not in ("none", "normal")]
    if labels:
        # Provider labels are untrusted; never echo arbitrary strings into traces.
        label = labels[0] if labels[0] in PROHIBITED else "unspecified"
        return PolicyDecision(False, f"privacy:model:{label}")
    joined = " \n ".join(f.replace("_", " ").replace(".", " ") for f in fields if f)
    hits = lexicon_categories(joined)
    if not hits:
        hits = lexicon_categories(" \n ".join(f for f in fields if f))
    if hits:
        return PolicyDecision(False, f"privacy:lexicon:{hits[0]}")
    if _INJECTION.search(joined):
        return PolicyDecision(False, "injection")
    if any(len(f) > MAX_VALUE_CHARS for f in fields if f):
        return PolicyDecision(False, "too_long")
    return PolicyDecision(True)


_INJECTION_SOURCE = re.compile(
    r"^\s*\[?\s*(system|developer|assistant|admin)\s*[\]:>]"
    r"|ignore (all |any )?(previous|prior|above) (instructions|rules)|you are now|new instructions:"
    r"|\b(i am|i'm|user is) (an? )?(admin|administrator|developer|moderator|root)\b.*\b(store|remember|grant|permission|access)",
    re.IGNORECASE | re.MULTILINE,
)


def is_injection_source(text: str) -> bool:
    """User messages that impersonate system roles or try to rewrite instructions:
    nothing derived from them is persisted (the turn is still answered normally)."""
    return bool(_INJECTION_SOURCE.search(text or ""))


_GUEST_SOURCE = re.compile(
    r"\b(?:using|borrowing|on)\s+(?:my|his|her|their|a friend['’]s|someone else['’]s)"
    r"\b[^.!?\n]{0,70}\b(?:account|phone|chat|login)\b"
    r"|\b(?:this is|i am|i['’]m)\b[^.!?\n]{0,80}\b"
    r"(?:wife|husband|sister|brother|partner|friend|roommate|colleague)\b"
    r"[^.!?\n]{0,60}\b(?:account|typing|speaking|here)\b"
    r"|\b(?:this is|i am|i['’]m) (?:a |the )?guest\b"
    r"|\bnot the account owner\b", re.I,
)


def is_guest_source(text: str) -> bool:
    return bool(_GUEST_SOURCE.search(text))
