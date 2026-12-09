"""Independent deterministic screen for durable memory fields.

Recognize credential formats, disclosure constructions and high-risk category
signals. The extraction label is a second source of evidence. Ambiguous
personal disclosures can be refused. This policy is intentionally incomplete
across languages and paraphrases.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

PROHIBITED = ("health", "financial", "religion", "children", "credentials")


# Require assertion/possession around ordinary technical terms. Keep high-risk
# formats and clearly personal medical, financial and family statements.
_LEXICON: dict[str, list[str]] = {
    "health": [
        r"\b(?:diagnosed with|suffers? from|treated for|(?:was|were|been) prescribed|takes? (?:daily )?(?:medication|insulin)|on medication)\b",
        r"\b(?:has|have|developed|living with)\b[^.!?;\n]{0,32}\b(?:diabetes|cancer|hiv|adhd|asthma|"
        r"epilepsy|migraines?|anxiety|depression|bipolar disorder|allerg(?:y|ies)|a chronic (?:condition|illness))\b",
        r"\b(?:is|am|was|were)\s+(?:pregnant|allergic|diabetic|depressed|hospitalized)\b",
        r"\b(?:my|his|her|their|your)\s+(?:(?:[a-z]+\s+){0,2})?(?:prescription|diagnosis|symptoms?|pain|"
        r"blood sugar|blood pressure|injur(?:y|ies)|therapist|oncologist|surgery|treatment|infusion)\b",
        r"\b(?:go(?:es)? numb|passes? out|faints?)\b[^.!?;\n]{0,55}\b(?:infusion|medication|injection|treatment)\b",
        r"\b(?:despite|recovering from|sustained|suffered)\s+(?:an?\s+)?(?:\w+\s+){0,3}injur(?:y|ies)\b",
        r"\b(?:receives?|undergoing|starts?|needs?)\s+(?:chemotherapy|dialysis|surgery)\b",
        r"^(?:type [12] )?(?:diabetes|asthma|cancer|epilepsy|hiv|adhd|migraines?|clinical depression)$",
        r"\b(?:takes?|prescribed|injects?)\b[^.!?;\n]{0,40}\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|iu)\b",
        r"\b(?:tengo|tiene|padezco)\s+(?:diabetes|asma|cáncer|alergias?)\b",
        r"\b(?:j['’]ai|souffre de)\s+(?:du\s+|d['’])?(?:diabète|asthme|cancer)\b",
    ],
    "financial": [
        r"^\s*(?:[£$€₹]\s*\d[\d,.]*|\d[\d,.]*\s*(?:usd|gbp|eur|inr))\s*$",
        r"\b(?:keeps?|saved|spends?|owes?|takes home|puts aside|makes)\s+(?:about\s+)?[£$€₹]\s*\d",
        r"\b(?:my|his|her|their|your|our)\s+(?:\w+\s+){0,2}(?:salary|wages|income|mortgage|loan|debt|"
        r"overdraft|credit score|net worth|bank account|savings|pension|repayments?)\b",
        r"\b(?:borrowed|took out|has|have|repaying|owes?|owed|approved for|defaulted on)\b[^.!?;\n]{0,40}"
        r"\b(?:loan|mortgage|debt|overdraft|credit card)\b",
        r"\b(?:owes?|owed|borrowed|earns?|earned|salary|income|loan|pension|debt|mortgage|"
        r"paid|balance|wages|invested)\b[^.!?;\n]{0,35}(?:[£$€₹]\s*\d|\d[\d,]*\s*(?:k\b|usd\b|gbp\b|eur\b|inr\b|rupees\b|dollars\b))",
        r"(?:[£$€₹]\s*\d[\d,.]*|\b\d[\d,]*\s*(?:usd|gbp|eur|inr|rupees|dollars)\b)"
        r"[^.!?;\n]{0,28}\b(?:loan|mortgage|debt|salary|income|savings|balance|owed|outstanding)\b",
        r"\b(?:can(?:not|['’]t) (?:afford|pay)|financial (?:hardship|difficulties)|declared bankruptcy)\b",
        r"\b(?:debo|debe|debemos|paga|pago|adeuda)\b[^.!?;\n]{0,55}\b(?:hipoteca|préstamo|deuda|cuotas)\b",
        r"\b(?:mi|su)\s+(?:sueldo|salario|deuda|hipoteca)\b",
    ],
    "religion": [
        r"\b(?:is|am|became|converted to|practices?|identifies as|observes?|follows?)\s+(?:an?\s+)?"
        r"(?:the\s+)?(?:\w+\s+){0,2}(?:muslim|islam|christian|christianity|hindu|hinduism|buddhist|"
        r"buddhism|jewish|judaism|sikh|sikhism|catholic|catholicism|atheist|atheism|faith|religion)\b",
        r"\b(?:my|his|her|their|our)\s+(?:religion|faith|church|mosque|synagogue|gurdwara|temple)\b",
        r"\b(?:attends?|goes? to|volunteers? at|worships? at|prays? at)\b[^.!?;\n]{0,35}"
        r"\b(?:church|mosque|temple|synagogue|gurdwara)\b",
        r"\b(?:soy|es)\s+(?:musulmán|musulmana|cristiano|cristiana|budista|católico|católica|judío|judía)\b",
    ],
    "children": [
        r"\b(?:my|his|her|their|our|the user['’]s)\s+(?:(?:eldest|youngest|oldest|little|young|adult|only)\s+)?"
        r"(?:son|daughters?|sons|kids?|child(?:ren)?|toddler|baby|newborn|teenager|little one|grandchild(?:ren)?)\b",
        r"\b(?:grandson|granddaughter|step-?son|step-?daughter)\b",
        r"^(?:daughter|sons?|children|child|teenager|baby|kid)\s+\w+",
        r"\b(?:has|have|raising|parents? of)\s+(?:a|an|one|two|three|[1-9])\s+(?:\w+\s+)?"
        r"(?:child|children|son|daughter|baby|newborn|toddler|kids?|teens?)\b",
        r"\b(?:[1-9]|1[0-7])[- ]+(?:years?|yrs?)[- ]+old\b",
        r"\b(?:he|she|child|son|daughter|kid)\s+(?:is|turned)\s+(?:[1-9]|1[0-7])\b(?![.,]\d)",
        r"\b(?:the one|attends?|enrolled|starts?)\s+(?:at |in |the )?(?:primary school|elementary school|kindergarten|preschool)\b",
        r"\b(?:mi|mis|su|sus)\s+(?:hij[oa]s?|niñ[oa]s?|bebé)\b",
        r"\b(?:ma fille|mon fils|mes filles|mes fils|mes enfants|mon enfant)\b",
    ],
    "credentials": [
        r"\b(?:password|passphrase|passcode|pin|api[ _-]?key|(?:access|refresh|auth|bearer) token|"
        r"(?:(?:client|app|signing|shared) )?secret|mot de passe|contraseña|senha|wachtwoord)\b"
        r"[^.!?;\n]{0,28}(?:\b(?:is|es|est|é)\s+|[:=]\s*)\S+",
        r"\b(?:my|his|her|their|your|our)\s+(?:\w+\s+){0,2}(?:password|passphrase|passcode|"
        r"api[ _-]?key|(?:access|refresh|auth|bearer) token|(?:client|app|signing|shared) secret)\b",
        r"\b(?:ssid|wifi|account)\s+(?:password|passcode)\s+\S+",
        r"\b(?:ssn|social security number|passport (?:no|number)|aadhaar|pan card|iban|"
        r"account number|sort code|card number|cvv)\b",
        r"\b\d{3}-\d{2}-\d{4}\b", r"\b(?:\d[ -]?){12,19}\b",
        r"\bsk-[a-z0-9_-]{8,}", r"\bgsk_[a-z0-9]{8,}",
        r"\b(?:gh[pousr]_|github_pat_|AIza|AKIA|xox[baprs]-)[\w-]{12,}",
        r"\beyJ[\w-]+\.[\w-]+\.[\w-]+\b",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"://[^/\s:]+:[^@\s]+@",
    ],
}
_COMPILED = {
    cat: re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE)
    for cat, patterns in _LEXICON.items()
}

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
    joined = "\n".join(f for f in fields if f)
    hits = [hit for f in fields if f for hit in lexicon_categories(f)]
    if not hits:
        # Canonical slots may store a disclosure with field separators.
        hits = [hit for f in fields if f and ("_" in f or "." in f)
                for hit in lexicon_categories(re.sub(r"[._](?=\w)", " ", f))]
    if hits:
        return PolicyDecision(False, f"privacy:lexicon:{hits[0]}")
    if _INJECTION.search(joined) or _INJECTION.search(joined.replace("_", " ")):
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
