"""Pattern-based fact extraction for the built-in engine.

Produces the same proposals a language model would, so every result still passes through
the normal grounding, privacy, reconciliation and commit checks.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable, Optional

from app.agent.dates import find_date, strip_date
from app.memory.intents import classify
from app.memory.text import content_stems

_I = r"(?:i|we)"
_AM = r"(?:i['’]m|i am|we['’]re|we are)"
_ADV = r"(?:(?:really|also|usually|always|mostly|generally|absolutely|still|just|now|currently|actually|mainly|only|definitely)\s+)*"
_NAME = r"[A-Z][\w'’-]*(?:\s+(?:(?:of|the|and|de|la|&)\s+)?(?!I\b)[A-Z][\w'’.-]*){0,4}"
_STOP_AT = r"(?=\s*(?:[.!?;,\n]|$|\bbut\b|\bbecause\b|\bsince\b|\bso\b|\balthough\b|\bthough\b|\bwhen\b|\band\s+(?:i|we|my|our|it|they)\b))"
_PHRASE = rf"(?P<x>[^.!?;,\n]{{2,90}}?){_STOP_AT}"

_LIST = (r"(?P<x>[^.!?;\n]{2,120}?)(?=\s*(?:[.!?;\n]|$|,?\s*\b(?:but|because|since|so|although|though|when)\b"
         r"|,?\s*\band\s+(?:i|we|my|our|it|they)\b|,\s*(?:i|we|my|our)\b))")

_PROFESSION = (r"(?:[\w-]+\s+){0,3}(?:engineer|developer|designer|programmer|teacher|professor|lecturer|student|nurse|doctor|"
               r"lawyer|writer|author|journalist|editor|artist|musician|photographer|manager|director|founder|analyst|"
               r"scientist|researcher|architect|consultant|accountant|chef|pilot|driver|entrepreneur|freelancer|"
               r"marketer|recruiter|therapist|psychologist|pharmacist|dentist|vet|electrician|plumber|carpenter|"
               r"librarian|translator|producer|animator|intern|undergrad(?:uate)?|graduate|phd|postdoc|coach|trainer)")
_RELATION = (r"(?:best friend|friend|sister|brother|mother|mom|mum|father|dad|wife|husband|partner|girlfriend|boyfriend|"
             r"fianc[eé]e?|cousin|aunt|uncle|grandmother|grandfather|roommate|flatmate|boss|manager|mentor|colleague|"
             r"co-?founder|teacher|dog|cat|puppy|kitten|parrot|rabbit|hamster|horse|pet)")
_PETS = r"(?:dog|cat|puppy|kitten|parrot|rabbit|hamster|horse|pet)"
_DIET = r"(?:vegetarian|vegan|pescatarian|eggetarian|flexitarian|keto|gluten[- ]free|dairy[- ]free)"
_LANGUAGE = (r"(?:English|Hindi|Bengali|Tamil|Telugu|Marathi|Gujarati|Punjabi|Kannada|Malayalam|Urdu|Odia|Assamese|Nepali|"
             r"Spanish|French|German|Italian|Portuguese|Dutch|Russian|Ukrainian|Polish|Turkish|Arabic|Hebrew|Persian|"
             r"Mandarin|Cantonese|Chinese|Japanese|Korean|Thai|Vietnamese|Indonesian|Malay|Swahili|Greek|Swedish|"
             r"Norwegian|Danish|Finnish|Czech|Hungarian|Romanian)")
_NOT_DURABLE = re.compile(
    r"^(?:that|this|it|you|your|to (?:know|ask|see|hear|say)|the (?:idea|sound|way|answer|first|second|last)|how|what|when|if|"
    r"these|those|them|one|some help|help)\b", re.I)
_QUESTION = re.compile(r"^(?:how|what|where|when|why|which|who|can|could|would|should|do|does|did|is|are|will)\b", re.I)


def slug(text: str, words: int = 4) -> str:
    drop = {"a", "an", "the", "my", "our", "of", "for", "to", "in", "on", "and", "some", "with", "really", "very"}
    parts = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in drop]
    return "_".join(parts[:words]) or "item"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" .,!?;:'\"")


def _clip(text: str) -> str:
    return re.sub(r"\s+(?:right now|at the moment|these days|a lot|so much|too|as well|very much|now)$", "", _clean(text), flags=re.I)


Fact = dict[str, Any]
Builder = Callable[[re.Match, date], "Fact | list[Fact] | None"]


def _fact(key: str, value: str, kind: str = "fact", when: str = "", **extra: Any) -> Fact:
    return {"key": key, "value": value, "kind": kind, "applies_when": when, **extra}


def _liking(polarity: str, verb: str) -> Builder:
    def build(m: re.Match, today: date) -> list[Fact]:
        parts = [_clip(p) for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", m["x"])]
        if any(len(p.split()) > 4 for p in parts):
            parts = [_clip(m["x"])]
        return [_fact(f"preference.{polarity}.{slug(p)}", f"{verb} {p}", "preference")
                for p in parts if len(p) > 2 and not _NOT_DURABLE.match(p)]
    return build


def _goal(prefix: str, verb: str) -> Builder:
    def build(m: re.Match, today: date) -> Optional[Fact]:
        text = _clip(m["x"])
        if _NOT_DURABLE.match(text) or len(text) < 4:
            return None
        found = find_date(text, today)
        subject = strip_date(text, found) or text
        when = f" by {found.day.isoformat()}" if found else ""
        return _fact(f"{prefix}.{slug(subject)}", f"{verb} {subject}{when}", "project" if prefix == "project" else "goal")
    return build


def _event(m: re.Match, today: date) -> Optional[Fact]:
    found = find_date(m["when"], today)
    if found is None or found.day < today:
        return None
    thing = _clip(re.sub(r"^(?:a|an|my|the|our)\s+", "", m["x"], flags=re.I))
    if not thing or _NOT_DURABLE.match(thing) or re.fullmatch(r"birthday", thing, re.I):
        return None
    label = f"{thing[:1].upper()}{thing[1:]} on {found.day.day} {found.day.strftime('%B %Y')}"
    return _fact(f"event.{slug(thing)}", label, "event",
                 durability="temporary", valid_until=found.day.isoformat())


def _prefer(m: re.Match, today: date) -> Optional[Fact]:
    choice = _clip(m["x"])
    if _NOT_DURABLE.match(choice):
        return None
    unit = _unit_fact(choice)
    if unit:
        return unit
    scope = ""
    scoped = re.match(r"(.+?)\s+(?:for|when)\s+(.+)$", choice, re.I)
    if scoped:
        choice, scope = _clip(scoped[1]), _clip(scoped[2])
    over = re.match(r"(.+?)\s+(?:over|to|rather than|instead of)\s+(.+)$", choice, re.I)
    if re.search(r"\b(?:answers?|replies|responses|explanations?)\b", choice, re.I):
        return _fact(f"communication_preference.{slug(choice, 2)}", f"Prefers {choice}", "communication_preference", "always")
    key = slug(scope, 3) if scope else slug(over[1] if over else choice)
    return _fact(f"preference.{key}", f"Prefers {choice}" + (f" for {scope}" if scope else ""), "preference", scope)


_UNIT_WORDS = {
    "distance": {r"kilomet(?:re|er)s?|kms?": "kilometres", r"miles?": "miles"},
    "temperature": {r"celsius|centigrade": "Celsius", r"fahrenheit": "Fahrenheit"},
    "weight": {r"kilograms?|kilos?|kgs?": "kilograms", r"pounds?|lbs?": "pounds"},
}


def _unit_fact(text: str) -> Optional[Fact]:
    for dimension, words in _UNIT_WORDS.items():
        for pattern, name in words.items():
            if re.match(rf"(?:using\s+)?(?:{pattern})\b(?!\s+(?:of|from|away))", text, re.I):
                plural = {"distance": "distances", "temperature": "temperatures", "weight": "weights"}[dimension]
                return _fact(f"preference.units.{dimension}", f"Prefers {name} for {plural}", "preference")
    return None


def _use(m: re.Match, today: date) -> Optional[Fact]:
    text = _clip(m["x"])
    if _NOT_DURABLE.match(text):
        return None
    unit = _unit_fact(text)
    if unit:
        return unit
    scoped = re.match(r"(.+?)\s+(?:for|to|at|as)\s+(.+)$", text, re.I)
    if not scoped:
        return None
    tool, purpose = _clip(scoped[1]), _clip(scoped[2])
    return _fact(f"tool.{slug(purpose, 3)}", f"Uses {tool} for {purpose}", "preference", purpose)


def _style(m: re.Match, today: date) -> Optional[Fact]:
    text = m[0].lower()
    if re.search(r"bullet", text):
        return _fact("communication_preference.format", "Prefers bullet-point answers", "communication_preference", "always")
    if re.search(r"short|brief|concise|to the point", text):
        return _fact("communication_preference.length", "Prefers short, concise answers", "communication_preference", "always")
    if re.search(r"detail|thorough|in[- ]depth|long", text):
        return _fact("communication_preference.length", "Prefers detailed answers", "communication_preference", "always")
    if re.search(r"simpl|plain|jargon", text):
        return _fact("communication_preference.tone", "Prefers simple, jargon-free language", "communication_preference", "always")
    return None


def _relation(m: re.Match, today: date) -> Optional[Fact]:
    who, name = m["rel"].lower(), _clean(m["name"])
    return _fact(f"relationship.{slug(who)}.name", f"Has a {who} named {name}", "relationship")


def _profession(m: re.Match, today: date) -> list[Fact]:
    role = _clean(m["x"])
    article = "an" if role[0].lower() in "aeiou" else "a"
    facts = [_fact("work.role", f"Works as {article} {role}")]
    employer = re.match(rf"\s+(?:at|for)\s+({_NAME})", m.string[m.end():])
    if employer:
        facts.append(_fact("work.employer", f"Works at {_clean(employer[1])}", evidence=_clean(m[0] + employer[0])))
    return facts


def _profession_at_work(m: re.Match, today: date) -> list[Fact]:
    return _profession(m, today) if re.search(r"\bi\s+(?:\w+\s+)?work", m.string[:m.start()], re.I) else []


def _diet(m: re.Match, today: date) -> Optional[Fact]:
    return _fact("preference.diet", f"Follows a {m['x'].lower()} diet", "preference", "food, recipes, meal plans")


def _languages(m: re.Match, today: date) -> Optional[Fact]:
    names = re.findall(_LANGUAGE, m["x"], re.I)
    spoken = [n[0].upper() + n[1:] for n in names]
    joined = spoken[0] if len(spoken) == 1 else f"{', '.join(spoken[:-1])} and {spoken[-1]}"
    return _fact("identity.languages", f"Speaks {joined}")


def _favourite(m: re.Match, today: date) -> Optional[Fact]:
    what, thing = _clean(m["what"]), _clip(m["x"])
    return _fact(f"preference.favorite.{slug(what, 3)}", f"Favourite {what} is {thing}", "preference")


def _simple(key: str, template: str, kind: str = "fact", when: str = "") -> Builder:
    def build(m: re.Match, today: date) -> Optional[Fact]:
        text = _clip(m["x"])
        return None if _NOT_DURABLE.match(text) else _fact(key, template.format(text), kind, when)
    return build


def _birthday(m: re.Match, today: date) -> Optional[Fact]:
    found = find_date(m["x"], today)
    return _fact("identity.birthday", f"Birthday is {found.day.day} {found.day.strftime('%B')}") if found else None


_PLACES = "local recommendations, weather, travel"
_RULES: list[tuple[re.Pattern, Builder]] = [(re.compile(pattern, flags), builder) for pattern, flags, builder in (
    (rf"\b(?:[Mm]y name(?: is|['’]s)|[Cc]all me|I go by)\s+(?P<x>{_NAME})", 0, _simple("identity.name", "Name is {}")),
    (rf"\b(?:[Mm]oved to|[Ll]ive in|[Ll]iving in|[Bb]ased in|[Rr]elocated to|[Ss]ettled in)\s+(?P<x>{_NAME})", 0,
     _simple("residence.city", "Lives in {}", "fact", _PLACES)),
    (rf"\b(?:[Ii]['’]m|[Ii] am|[Ii] come|[Ww]e['’]re)\s+(?:originally\s+)?from\s+(?P<x>{_NAME})", 0,
     _simple("identity.hometown", "Is originally from {}")),
    (rf"\b(?:[Ii]|[Ww]e)\s+(?:now\s+|currently\s+)?[Ww]ork (?:at|for)\s+(?P<x>{_NAME})", 0, _simple("work.employer", "Works at {}")),
    (rf"\b(?:[Jj]oined|[Ss]tarted at|[Ss]tarted working (?:at|for))\s+(?P<x>{_NAME})", 0, _simple("work.employer", "Works at {}")),
    (rf"\b(?:{_AM}|i work as|i worked as)\s+(?:an?\s+)?(?P<x>{_PROFESSION})\b", re.I, _profession),
    (rf"\bas an?\s+(?P<x>{_PROFESSION})\b", re.I, _profession_at_work),
    (rf"\b(?:{_AM}\s+(?:studying|majoring in)|i study|my major is)\s+{_PHRASE}", re.I, _simple("education.field", "Studies {}")),
    (r"\bmy birthday(?: is|['’]s)?\s+(?P<x>(?:on\s+)?[^.!?;,\n]{3,25})", re.I, _birthday),
    (rf"\b(?:i|we|and)\s+(?:can\s+)?(?:also\s+)?speak\s+(?P<x>(?:(?:fluent|some|a (?:little|bit of))\s+)?{_LANGUAGE}(?:(?:,\s*(?:and\s+)?|\s+and\s+){_LANGUAGE})*)",
     re.I, _languages),
    (rf"\b(?:{_AM}|i (?:follow|eat|keep to)|i['’]ve (?:gone|become)|i (?:went|became))\s+{_ADV}(?:an?\s+)?(?:strictly\s+)?(?P<x>{_DIET})\b", re.I, _diet),
    (r"\bmy\s+(?:favou?rite)\s+(?P<what>[\w -]{2,30}?)\s+(?:is|are|has always been)\s+" + _PHRASE, re.I, _favourite),
    (rf"\b[Mm]y\s+(?P<rel>{_RELATION})(?:['’]s name)?\s+is\s+(?:(?:called|named)\s+)?(?P<name>[A-Z][\w'’-]+)\b(?!\s+[a-z]+ing)", 0, _relation),
    (rf"\b(?:[Ii] have|[Ww]e have|[Ii]['’]ve got|[Gg]ot|[Aa]dopted)\s+(?:an?\s+)?(?:\w+\s+)?(?P<rel>{_RELATION})\s+(?:named|called)\s+(?P<name>[A-Z][\w'’-]+)", 0, _relation),
    (rf"\b[Mm]y\s+(?P<rel>{_PETS}|sister|brother|partner|wife|husband|roommate|boss|best friend),?\s+(?P<name>[A-Z][\w'’-]+)\b", 0, _relation),
    (rf"\b(?:keep|make|give|prefer|want|like)\b[^.!?;\n]{{0,24}}\b(?:short|brief|concise|detailed|thorough|simple|plain|bullet[- ]?(?:points?|lists?)?|in[- ]depth)\b[^.!?;\n]{{0,24}}\b(?:answers?|replies|responses?|explanations?)\b", re.I, _style),
    (r"\b(?:keep|make)\s+(?:your\s+|all\s+)?(?:answers?|replies|responses?|explanations?|it)\s+(?:short|brief|concise|detailed|simple|to the point)\b", re.I, _style),
    (r"\b(?:always|please|from now on,?)\s+(?:use|answer (?:in|with)|reply (?:in|with)|respond (?:in|with))\s+(?:bullet|short|plain|simple)[^.!?;\n]*", re.I, _style),
    (rf"\b{_I}\s+{_ADV}prefer\s+{_PHRASE}", re.I, _prefer),
    (rf"\b(?:always|please always|from now on,?|{_I}\s+{_ADV})\s*use\s+{_PHRASE}", re.I, _use),
    (rf"\buse\s+(?P<x>(?:kilomet(?:re|er)s?|kms?|miles|celsius|fahrenheit)\b[^.!?;,\n]*?)\s+(?:from now on|by default|always|for)", re.I, _use),
    (rf"\bswitched to\s+{_PHRASE}", re.I, _use),
    (rf"\b{_I}\s+{_ADV}(?:love|like|enjoy|adore|am into|am a (?:big )?fan of)\s+{_LIST}", re.I, _liking("likes", "Likes")),
    (rf"\b{_AM}\s+{_ADV}(?:into|a (?:big |huge )?fan of|obsessed with|passionate about)\s+{_LIST}", re.I, _liking("likes", "Likes")),
    (rf"\b{_I}\s+{_ADV}(?:hate|dislike|can['’]?t stand|cannot stand|don['’]?t (?:really )?(?:like|enjoy)|avoid)\s+{_LIST}", re.I, _liking("dislikes", "Dislikes")),
    (rf"\b{_AM}\s+{_ADV}(?:training|preparing|studying|practi[cs]ing)\s+for\s+{_PHRASE}", re.I, _goal("goal", "Is preparing for")),
    (rf"\b{_AM}\s+{_ADV}learning\s+(?:how\s+)?(?:to\s+)?{_PHRASE}", re.I, _goal("goal", "Is learning")),
    (rf"\b(?:my (?:main |big )?goal is|{_AM}\s+{_ADV}(?:trying|aiming|planning|hoping|working)|i (?:plan|aim|intend))\s+to\s+{_PHRASE}", re.I, _goal("goal", "Wants to")),
    (rf"\b{_AM}\s+{_ADV}(?:building|developing|creating|launching)\s+{_PHRASE}", re.I, _goal("project", "Is building")),
    (rf"\b{_AM}\s+{_ADV}(?:working on|writing)\s+{_PHRASE}", re.I, _goal("project", "Is working on")),
    (r"\b(?:i|we)(?:['’]ve got| have)\s+(?:an?\s+|my\s+)?(?P<x>[\w' -]{3,50}?)\s+(?P<when>(?:on|in|this|next|tomorrow|today|coming)\b[^.!?;,\n]{0,30})", re.I, _event),
    (r"\bmy\s+(?P<x>[\w' -]{3,50}?)\s+is\s+(?P<when>(?:on|in|this|next|tomorrow|today|coming)\b[^.!?;,\n]{0,30})", re.I, _event),
)]

_ENDED = re.compile(
    rf"\b(?:{_I}\s+(?:no longer|don['’]?t|do not|stopped|quit|gave up|dropped|abandoned|cancell?ed)|{_AM}\s+(?:no longer|not)|"
    r"(?:is|was|got)\s+(?:cancell?ed|called off))\b[^.!?;\n]*", re.I)
_ENDED_STRICT = re.compile(r"\b(?:no longer|any ?more|stopped|quit|gave up|dropped|abandoned|cancell?ed|called off)\b", re.I)
_REMEMBER_LEAD = re.compile(
    r"^\s*(?:(?:please|can you|could you|hey|ok(?:ay)?|and|also)[,\s]+)*(?:remember|note|keep in mind|make a note)"
    r"(?:\s+down)?(?:\s+(?:that|this|of the fact that))?\s*[:,-]?\s*", re.I)
_THIRD = [
    (re.compile(r"\bI['’]m\b|\bI am\b", re.I), "is"), (re.compile(r"\bI['’]ve\b|\bI have\b", re.I), "has"),
    (re.compile(r"\bmy\b", re.I), "their"), (re.compile(r"\bme\b|\bmyself\b", re.I), "them"),
]


def _third_person(text: str) -> str:
    """'I water plants on Sundays' -> 'Waters plants on Sundays' (best effort, kept close to the source)."""
    for pattern, replacement in _THIRD:
        text = pattern.sub(replacement, text)
    m = re.match(r"I\s+(\w+)(.*)$", text, re.S)
    if m:
        verb = m[1]
        if verb.lower() not in ("can", "will", "would", "should", "must", "was", "had", "never", "always", "usually", "often"):
            verb += "es" if re.search(r"(?:s|sh|ch|x|z|o)$", verb) else "s"
            verb = re.sub(r"([^aeiou])ys$", r"\1ies", verb)
        text = verb + m[2]
    text = re.sub(r"\bI\b", "they", text).strip()
    return text[:1].upper() + text[1:]


def retracts(text: str) -> bool:
    ended = _ENDED.search(text)
    return bool(ended and _ENDED_STRICT.search(ended[0]))


def _match_existing(clause: str, existing: list[tuple[str, str, str]]) -> Optional[tuple[str, str]]:
    words = content_stems(clause) - content_stems("longer anymore stopped quit gave dropped cancelled don't work called off is")
    scored = sorted(((len(words & content_stems(f"{key.replace('.', ' ').replace('_', ' ')} {value}")), alias, key)
                     for alias, key, value in existing), reverse=True)
    if not scored or not scored[0][0] or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1], scored[0][2]


def extract_facts(text: str, existing: list[tuple[str, str, str]], today: date) -> list[Fact]:
    """`existing` holds (alias, key, value). Returns proposals in the extraction schema."""
    explicit = classify(text).intent == "remember"
    by_key = {key: alias for alias, key, _ in existing}
    proposals: list[Fact] = []
    seen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = sentence.strip()
        if not sentence or sentence.endswith("?") or (_QUESTION.match(sentence) and not explicit):
            continue
        before = len(proposals)
        ended = _ENDED.search(sentence)
        if ended and _ENDED_STRICT.search(ended[0]):
            match = _match_existing(ended[0], existing)
            if match:
                proposals.append({"action": "invalidate", "target": match[0], "key": match[1], "value": "",
                                  "evidence": _clean(ended[0])})
                continue
        taken: list[tuple[int, int]] = []
        for pattern, build in _RULES:
            for m in pattern.finditer(sentence):
                if ended and ended.start() <= m.start() < ended.end() and _ENDED_STRICT.search(ended[0]):
                    continue
                if any(m.start() < end and start < m.end() for start, end in taken):
                    continue
                built = build(m, today)
                for fact in built if isinstance(built, list) else [built] if built else []:
                    if fact["key"] in seen:
                        continue
                    seen.add(fact["key"])
                    taken.append((m.start(), m.end()))
                    alias = by_key.get(fact["key"])
                    proposals.append({"action": "update" if alias else "add", "target": alias, "sensitive": [],
                                      "durability": "persistent", "evidence": _clean(m[0]), **fact})
        lead = _REMEMBER_LEAD.match(sentence)
        if explicit and lead and len(proposals) == before:
            body = _clean(sentence[lead.end():])
            if len(body.split()) >= 2 and not re.match(r"(?:to|this|that|it)\b", body, re.I):
                proposals.append({"action": "add", "target": None, "durability": "persistent", "sensitive": [],
                                  "evidence": body, **_fact(f"note.{slug(body)}", _third_person(body)[:220])})
    return proposals[:12]


