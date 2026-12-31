"""Hindi, Hinglish (Hindi in Latin letters) and Spanish: memory commands, private topics and the fixed replies.

Memories are saved in English, so a request to forget one is matched to them word by word, by meaning for common
words and by sound for names (मसाला चाय, "masala chay" and "masala chai" sound alike). These rules need no model,
so they still work when a free quota runs out. Other languages are left to the model, which can't delete anything.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Optional

EN, HINDI, HINGLISH, SPANISH = "en", "hi", "hi-Latn", "es"
_DEVA = "\u0900-\u0963\u0966-\u097f"  # without the full stop, "।"
_WORD = re.compile(rf"[{_DEVA}]+|[^\W_{_DEVA}]+")
_SENTENCE = re.compile(r"[.!?;।\n]+")


def plain(text: str) -> str:
    """Lower case, without accents or the optional Hindi dots, so spelling variants look the same."""
    out = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text or "").casefold())
    out = "".join(ch for ch in out if not "\u0300" <= ch <= "\u036f" and ch != "\u093c" and unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", out.replace("\u0901", "\u0902")).strip()


_TEA = re.compile(r"\bté\b|(?<=\bel )te\b", re.I)  # Spanish tea, which without its accent is the word for "you"


def words(text: str) -> list[str]:
    return _WORD.findall(plain(text))


def _rx(pattern: str) -> re.Pattern:
    """Whole words only. Python's own \\b breaks in the middle of Hindi words."""
    return re.compile(rf"(?<![\w{_DEVA}])(?:{pattern})(?![\w{_DEVA}])")


_HINGLISH_WORDS = frozenset(
    "mujhe mujhko mera meri mere hamara hamari hai hain hoon hun kya nahi nahin kar karo karna kardo bhool bhul bhula yaad rakhna rakho "
    "pasand aur tum aap tumhe tumhein aapko mein kuch kuchh sab baare bare raha rahi rehta rehti tha thi ki ko ke ka jao jaao yeh woh "
    "kyu kyun kaise kaun kahan hata mita wala wali baat bahut accha acha chahiye".split())
_SPANISH_WORDS = frozenset(
    "que soy estoy tengo gusta gustan encanta encantan vivo en mi mis es esta este esto muy pero porque olvida "
    "olvides olvidate borra recuerda guarda guardes todo sobre trabajo cual como donde cuando quiero puedes".split())


def spoken(text: str) -> str:
    """Which of the supported languages this is written in. Anything unclear counts as English."""
    if re.search(rf"[{_DEVA}]", text or ""):
        return HINDI
    said = set(words(text))
    if len(said & _HINGLISH_WORDS) >= 2:
        return HINGLISH
    if len(said & _SPANISH_WORDS) >= (1 if re.search("[¿¡ñÑ]", text or "") else 2):
        return SPANISH
    return EN


# --- commands ----------------------------------------------------------------

_END = r"(?=\s*(?:$|कि\b|ki\b|[,.!?।]))"


@dataclass(frozen=True)
class _Rules:
    forget: str
    delete: str  # "remove" and the like, which only count beside one of the `memory` words
    memory: str
    everything: str
    about_me: str
    polite: str
    no_store_chat: str
    decline: str
    remember: str
    inspect: str


_HI_SAVE = r"सेव|याद|स्टोर|नोट|save|store"
_HL_SAVE = r"save|yaad|store|note"
_HL_ABOUT_ME = r"mere ba?are me(?:in|n)?"
_ES_LEAD = r"(?:(?<=^)|(?<=[,:¡¿])|(?<=[,:] )|(?<=por favor )|(?<=ahora )|(?<=\by )|(?<=puedes )|(?<=podrias )|(?<=quiero que )|(?<=que te )|(?<=vale ))"

_RULES = {
    HINDI: _Rules(
        forget=rf"(?<!मत )भूल (?:जाओ|जाओगे|जाओगी|जाइए|जाइये|जाईए|जाएं|(?:जाना|जा){_END})|भुला (?:दो|दीजिए|दीजिये|देना|दें)",
        delete=r"(?:हटा|मिटा) (?:दो|दीजिए|दीजिये|देना|दें)|हटाओ|मिटाओ"
               r"|(?:डिलीट|रिमूव|delete|remove) (?:कर (?:दो|दीजिए|दीजिये|देना|दें)|करो|करना|करें|कीजिए)",
        memory=r"मेमोरी|याद|यादें|यादों|याददाश्त|जानकारी|बात|बातें|बातों|memory",
        everything=r"सब कुछ|सबकुछ|सब|(?:सारी|सभी|पूरी) (?:यादें|बातें|जानकारी|मेमोरी|याददाश्त)|मेमोरी",
        about_me=r"मेरे बारे में|जो भी (?:तुम|आप|तू) (?:मेरे बारे में )?जानत[ेीा](?: (?:हो|हैं|है))?|मेरी|मेरा|मेरे|अपनी",
        polite=r"कृपया|प्लीज|अब|और|ठीक है|ओके|अच्छा|please|ok",
        no_store_chat=rf"इस (?:चैट|बातचीत|chat) (?:से|की|का|के|में|को) .{{0,20}}?(?:कुछ|कोई).{{0,20}}? (?:(?:{_HI_SAVE}) (?:मत|नहीं|न|ना)|मत (?:{_HI_SAVE}))(?: \S+)?",
        decline=rf"(?:(?:यह बात|यह|ये|इसे|इसको|इस बात को) )?(?:(?:{_HI_SAVE}) (?:मत|नहीं|न|ना)|मत (?:{_HI_SAVE})) (?:कर|रख)\S*",
        remember=r"याद (?:रखना|रखो|रखिए|रखिये|रखिएगा|रखें|रख लो|कर लो)|(?:नोट|सेव) (?:कर लो|कर दो|करो|कर लीजिए|कीजिए)"
                 r"|मत (?:भूलना|भूलो|भूलिए|भूल जाना)|(?:भूलना|भूलिएगा) मत|भूल मत जाना",
        inspect=r"मेरे बारे में .{0,16}?(?:क्या|कुछ).{0,14}?(?:याद|पता|मालूम|जानत[ेीा]|सेव)|क्या.{0,20}?याद है मेरे बारे में"
                r"|मेरी (?:सारी |सभी )?(?:यादें|मेमोरी) (?:दिखा|बता)\S*",
    ),
    HINGLISH: _Rules(
        forget=rf"(?<!mat )(?<!na )bh(?:oo|u)l (?:jao|jaao|jaiye|jaiyega|jaye|jaen|jaoge|jaogi|(?:jana|jaana|ja){_END})"
               r"|bhula (?:do|dena|dijiye|dijiyega)|forget (?:kar (?:do|dena)|karo|kardo|ki)",
        delete=r"(?:hata|mita) (?:do|dena|dijiye)|hatao|mitao|(?:delete|remove|erase) (?:kar (?:do|dena|dijiye)|karo|karna|kardo|krdo|kr do)",
        memory=r"memory|memories|yaad|yaadein|yaadon|yaaden|jaankari|jankari|baat|baatein|baaten|baaton",
        everything=r"sab ?kuch+h?|sab|everything|(?:saari|sari|sabhi|puri|poori) (?:yaadein|yaaden|baatein|baaten|memories|memory|jaankari|jankari)|memory",
        about_me=rf"{_HL_ABOUT_ME}|jo bhi (?:tum|aap|tu) (?:{_HL_ABOUT_ME} )?ja+nt[eia](?: (?:ho|hain|hai))?|meri|mera|mere|apni",
        polite=r"please|plz|pls|ab|aur|ok|okay|theek hai|thik hai|accha|acha|yaar",
        no_store_chat=rf"(?:is|iss) (?:chat|baat ?cheet|conversation) (?:se|ka|ki|ke|mein|me|main|ko) .{{0,20}}?(?:kuch+h?|koi).{{0,20}}? "
                      rf"(?:(?:{_HL_SAVE}) (?:mat|nahi|na)|mat (?:{_HL_SAVE}))(?: \w+)?",
        decline=rf"(?:(?:yeh baat|ye baat|yeh|ye|isse|ise|isko) )?(?:(?:{_HL_SAVE}) (?:mat|nahi|na)|mat (?:{_HL_SAVE})) (?:kar|rakh)\w*",
        remember=r"yaad (?:rakhna|rakho|rakhiye|rakhiyega|rakhen|rakh lo|rakhlo|kar lo)|(?:note|save) (?:kar lo|karlo|kar do|kardo|karo|kar lena)"
                 r"|mat bh(?:oo|u)l(?:na|o|iye|iyega| jana)|bh(?:oo|u)l(?:na|iyega) mat|bh(?:oo|u)l mat jana",
        inspect=rf"{_HL_ABOUT_ME} .{{0,16}}?(?:kya|kuch+h?).{{0,14}}?(?:yaad|pata|malum|maloom|ja+nt[eia]|save)|kya.{{0,20}}?yaad hai {_HL_ABOUT_ME}"
                r"|meri (?:saari |sari )?(?:memories|memory|yaadein) (?:dikha|bata)\w*",
    ),
    SPANISH: _Rules(
        forget=_ES_LEAD + r"olvid(?:a|ate|alo|e|es|ar|arte|arlo)(?: de)?",
        delete=_ES_LEAD + r"(?:borr|elimin|quit)(?:a|ar|es|e|alo|arlo)",
        memory=r"memoria|recuerdos?|datos|informacion|lo que (?:sabes|recuerdas|te dije|te conte)",
        everything=r"todos (?:mis|los|tus) (?:recuerdos|datos)|toda (?:mi|tu|la) (?:informacion|memoria)"
                   r"|todo(?: lo que (?:sabes|recuerdas|tienes(?: guardado)?|has guardado))?|mis (?:recuerdos|datos)|(?:tu|la|mi) memoria",
        about_me=r"(?:de|sobre|acerca de) mi",
        polite=r"por favor|ahora|y|ok|vale|puedes|podrias|quiero que",
        no_store_chat=r"no (?:guardes|recuerdes|almacenes|anotes) nada (?:de|en|sobre) (?:esta|este) (?:chat|conversacion|charla)",
        decline=r"no (?:l[oae]s? )?(?:guardes|recuerdes|almacenes|anotes)(?: (?:esto|eso))?",
        remember=_ES_LEAD + r"(?:recuerda|acuerdate de|anota|apunta|guarda|memoriza|ten en cuenta|no (?:te )?olvides)(?: de)?(?= (?:que|esto|eso|mi|mis|lo|la|el)\b| ?:)",
        inspect=r"que (?:sabes|recuerdas|tienes guardado|has guardado|has aprendido) (?:de|sobre|acerca de) mi(?=\W*$)"
                r"|(?:muestrame|ensename|dime|lista) (?:todos )?(?:mis|tus) recuerdos",
    ),
}


@dataclass(frozen=True)
class _Compiled:
    forget: re.Pattern
    delete: re.Pattern
    memory: re.Pattern
    everything: re.Pattern
    no_store_chat: re.Pattern
    decline: re.Pattern
    remember: re.Pattern
    inspect: re.Pattern


def _compile(r: _Rules) -> _Compiled:
    verb, what = f"(?:{r.forget}|{r.delete})", rf"(?:(?:{r.about_me}) )*(?:{r.everything})(?: (?:{r.about_me}))*"
    whole = rf"\W*(?:(?:{r.polite})\W+)*(?:{what} {verb}|{verb} {what})(?:\W+(?:{r.polite}))*\W*"
    return _Compiled(_rx(r.forget), _rx(r.delete), _rx(r.memory), re.compile(whole),
                     _rx(r.no_store_chat), _rx(r.decline), _rx(r.remember), _rx(r.inspect))


_COMMANDS = {lang: _compile(rules) for lang, rules in _RULES.items()}

# Words that carry no meaning of their own when naming a memory.
_FILLER = {
    HINDI: "मुझे मुझको मेरा मेरी मेरे मैं हम हमारा हमारी तुम आप को का की के कि से में पर ने तो ही भी यह ये वह वो इसे उसे इसको उसको इस उस है हैं हूं हो था थी थे "
           "और बात बातें बातों वाली वाला वाले बारे जो जानकारी याद यादें मेमोरी सब सारी सभी सारा कुछ अब कृपया प्लीज बहुत बोला बताया कहा जाता जाती एक अपनी अपने अभी क्या प्लीज़ ठीक अच्छा",
    HINGLISH: "mujhe mujhko mera meri mere main mai mein me hum hamara hamari tum aap ko ka ki ke se par ne to toh hi bhi yeh ye woh wo isse ise use usse isko usko is "
              "us hai hain hoon hun hu h ho tha thi the aur baat baatein baaten wali wala wale baare bare jo jankari jaankari yaad yaadein memory sab saari sari sabhi "
              "kuch kuchh ab please plz bahut bola bataya kaha ek apni apne abhi that kya theek thik accha acha ok",
    SPANISH: "que me mi mis yo el la los las lo un una unos unas de del a al en y o es son soy esto eso esta este ese se te tu tus por favor sobre acerca con mucho mucha muy "
             "todo toda todos todas dije conte sabes recuerdas recuerdo recuerdos memoria datos informacion ahora quiero puedes podrias gustaria vale ok",
}
_FILLER = {lang: frozenset(plain(listed).split()) for lang, listed in _FILLER.items()}
_GROUP = frozenset(plain("सब सारी सभी सारा सबकुछ sab saari sari sabhi everything todo toda todos todas").split())


@dataclass(frozen=True)
class Command:
    intent: str
    lang: str
    target: str = ""
    has_other_content: bool = False


def _content(text: str, lang: str) -> list[str]:
    return [w for w in words(text) if w not in _FILLER[lang]]


def command(text: str, lang: str) -> Optional[Command]:
    """The memory command in this message, if there is one."""
    if lang == SPANISH:
        text = _TEA.sub("tea", unicodedata.normalize("NFC", text))
    rules, t = _COMMANDS[lang], plain(text)

    def rest(m: re.Match) -> bool:
        return len(_content(t[:m.start()] + " " + t[m.end():], lang)) >= 2

    sentences = [s.strip() for s in _SENTENCE.split(t) if s.strip()]
    if any(rules.everything.fullmatch(s) for s in sentences):
        return Command("forget_all", lang)
    if m := rules.no_store_chat.search(t):
        return Command("thread_no_store", lang, has_other_content=rest(m))
    for s in sentences:
        m = rules.forget.search(s) or (rules.delete.search(s) if rules.memory.search(s) else None)
        if m:
            if lang == SPANISH and m[0].startswith("olvidalo") and s[m.end():].startswith(","):
                return None  # "never mind, ..."
            other = s[:m.start()] + " " + s[m.end():]
            named = " ".join(_content(other, lang))
            return Command("forget", lang, ("everything about " if named and _GROUP & set(words(other)) else "") + (named or "that"))
    if rules.inspect.search(t):
        return Command("inspect", lang)
    if m := rules.decline.search(t):
        return Command("decline_store", lang, "that", rest(m))
    return Command("remember", lang) if rules.remember.search(t) else None


# Words for forgetting or deleting that no rule above made a command of, in these and other languages, so the
# model can be told that nothing was deleted.
_ELSEWHERE = re.compile(
    r"भूल|भुला|हटा|मिटा|डिलीट|\b(?:bh(?:oo|u)l|hata|mita|olvid|borra|elimin)\w*|"
    r"\b(?:oublie[sz]?|supprime[sz]?|efface[sz]?|vergiss|vergessen sie|losche|esqueca|esquece|apague|dimentica|cancella|vergeet|verwijder|zapomnij|unut|"
    r"lupakan|hapus|забудь(?:те)?|удали(?:те)?)\b|انس|احذف|بھول جا|忘记|忘掉|忘了|删除|忘れて|削除|잊어|삭제|মুছে|ভুলে যা|மறந்து|మర్చిపో|విసర|विसर|ભૂલી|ਭੁੱਲ|മറക്ക|ಮರೆ")


def maybe_forgetting(text: str) -> bool:
    return bool(_ELSEWHERE.search(plain(text)) or _ELSEWHERE.search(text or ""))


# --- finding the memory someone means -------------------------------------------

_MEANINGS = {
    "love loves like likes enjoys enjoy prefers prefer favourite favorite fond": "पसंद pasand pyar प्यार gusta gustan encanta encantan amo prefiero",
    "live lives living lived resides based": "रहता रहती रहते rehta rehti rehte rahta rahti vivo",
    "work works working job works": "काम kaam नौकरी naukri trabajo empleo",
    "not dislike dislikes hate hates avoid avoids doesn don": "नहीं नापसंद nahi nahin napasand no odio",
    "do does doing": "करता करती करते karta karti karte hago",
    "tea chai": "चाय chai chay tea", "coffee": "कॉफी coffee cafe", "milk": "दूध doodh leche", "water": "पानी paani pani agua",
    "delhi": "दिल्ली dilli", "city town": "शहर shehar sheher ciudad", "home house": "घर ghar casa", "name": "नाम naam nombre", "address": "पता direccion",
    "birthday": "जन्मदिन janamdin janmdin cumpleanos", "dog": "कुत्ता कुत्ते kutta kutte perro perra", "cat": "बिल्ली billi gato gata",
    "sister": "बहन behen bahan hermana", "brother": "भाई bhai hermano", "mother mom mum": "मां माता मम्मी maa mummy madre mama",
    "father dad": "पिता पापा pita papa padre", "wife": "पत्नी बीवी patni biwi esposa mujer", "husband": "पति pati esposo marido",
    "friend": "दोस्त dost amigo amiga", "food meal": "खाना khana comida", "music": "संगीत गाना गाने sangeet gaana gaane musica",
    "book books reading": "किताब किताबें kitab kitaab kitabein libro libros leer", "study studies studying": "पढाई padhai estudio estudios",
    "exam exams": "परीक्षा pariksha examen examenes", "school": "स्कूल school escuela", "college university": "कॉलेज college universidad",
    "movie movies film films": "फिल्म फिल्में film filmein pelicula peliculas", "sport sports game games": "खेल khel deporte deportes",
    "run running": "दौड दौडना daudna correr", "vegetarian": "शाकाहारी shakahari vegetariano vegetariana", "travel trip": "यात्रा yatra viaje viajar",
    "car": "गाडी gaadi gadi coche carro", "morning": "सुबह subah manana", "night": "रात raat noche", "language languages": "भाषा bhasha idioma",
}
_VAGUE = 5  # how many of the first rows say nothing about which memory is meant
_COMMON = frozenset(plain(" ".join(list(_MEANINGS.values())[:_VAGUE])).split())
_MEANING = {word: tuple(english.split()) for english, listed in _MEANINGS.items() for word in plain(listed).split()}

_LETTERS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
                    "k kh g gh n ch ch j jh n t th d dh n t th d dh n p f b bh m y r l v sh sh s h l".split()))
_VOWELS = dict(zip("अआइईउऊऋएऐओऔऑऍ", "a a i i u u ri e ai o au o e".split()))
_SIGNS = dict(zip("ािीुूृेैोौॉॅ", "a i i u u ri e ai o au o e".split()))


def latin(word: str) -> str:
    """Roughly how a Hindi word is written in Latin letters: पुणे is "pune"."""
    out = ""
    for i, ch in enumerate(word):
        if ch in _LETTERS:
            after = word[i + 1:i + 2]
            out += _LETTERS[ch] + ("" if not after or after in _SIGNS or after == "्" else "a")
        else:
            out += _VOWELS.get(ch) or _SIGNS.get(ch) or {"ं": "n", "ः": "h", "्": ""}.get(ch, ch)
    return out


def _sound(word: str) -> str:
    s = latin(word)
    for spelling, sound in (("chh", "C"), ("ch", "C"), ("ph", "f"), ("sh", "s"), ("ck", "k"), ("qu", "k"), ("w", "v"), ("z", "j"), ("q", "k"),
                            ("x", "ks"), ("c", "k"), ("h", ""), ("y", "i"), ("aa", "a"), ("ee", "i"), ("oo", "u"), ("mb", "nb")):
        s = s.replace(spelling, sound)
    return re.sub(r"(.)\1+", r"\1", s)


def _alike(a: str, b: str) -> bool:
    """Same consonants and nearly the same vowels, as with दिल्ली and "Delhi"."""
    a, b = _sound(a), _sound(b)
    bones = [re.sub("[aeiou]", "", s) for s in (a, b)]
    return bones[0] == bones[1] and len(bones[0]) > 1 and SequenceMatcher(None, a, b).ratio() >= 0.75


def matches(phrase: str, memory: str) -> float:
    """How much of `phrase` this English memory mentions, from 0 to 1.

    It is 1 only when every word is there for certain and one of them says which memory is meant. A name that
    merely sounds close (पुणे and "pine") or a bare "I like" stays below that, so nothing is deleted on a guess.
    """
    wanted, there = words(phrase), set(words(memory))
    sure = close = 0
    named = False
    for w in wanted:
        if w in there or there & set(_MEANING.get(w, ())) or (w not in _MEANING and any(_sound(w) == _sound(t) and len(_sound(w)) > 1 for t in there)):
            sure += 1
            named = named or w not in _COMMON
        elif w not in _MEANING and any(_alike(w, t) for t in there):
            close += 1
    if wanted and sure == len(wanted) and named:
        return 1.0
    return min(0.9, (sure + 0.8 * close) / len(wanted)) if wanted else 0.0


# --- answering "which of these?" ----------------------------------------------

_CHOICES = {
    "all": "दोनों सब सभी dono donon sab sabhi ambos ambas todos todas", "none": "नहीं कोई_नहीं रहने_दो nahi nahin koi_nahi rehne_do ninguno ninguna nada cancelar",
    "yes": "हां हाँ जी haan han ji si", "first": "पहला पहली पहले pehla pehli pahla primero primera", "second": "दूसरा दूसरी doosra dusra dusri doosri segundo segunda",
    "third": "तीसरा तीसरी teesra tisra teesri tercero tercera", "": "वाला वाली wala wali el la",
}
_CHOICE = {plain(word.replace("_", " ")): english for english, listed in _CHOICES.items() for word in listed.split()}


def choice(reply: str) -> str:
    """A reply such as "दूसरा वाला" or "२" in the English that the choice parser reads."""
    t = re.sub(r"[\u0966-\u096f]", lambda m: str(unicodedata.digit(m[0])), plain(reply)).strip(" .!?।¡¿")
    if t in _CHOICE:
        return _CHOICE[t]
    if set(t.split()) & set(_CHOICE):
        return " ".join(filter(None, (_CHOICE.get(w, w) for w in t.split())))
    return t if t.isdigit() else reply


# --- private topics -------------------------------------------------------------

_HI_MINE, _HL_MINE = "(?:मेरा|मेरी|मेरे|हमारा|हमारी|हमारे|उसका|उसकी|उसके)", "(?:mera|meri|mere|hamara|hamari|hamare|uska|uski|uske)"
_HI_ILL = "मधुमेह|डायबिटीज|कैंसर|अस्थमा|दमा|मिर्गी|डिप्रेशन|अवसाद|एचआईवी|एड्स|माइग्रेन|थायराइड|थायरॉइड|टीबी|एलर्जी|शुगर|बीपी|ब्लड प्रेशर|diabetes|cancer|asthma|depression|thyroid"
_HL_ILL = "diabetes|madhumeh|cancer|asthma|dama|mirgi|epilepsy|depression|anxiety|migraine|thyroid|hiv|adhd|tb|allergy|sugar|bp|blood pressure"
_PRIVATE = {
    "health": [
        rf"(?:{_HI_ILL})(?: (?:की|का) (?:बीमारी|समस्या|मरीज))? (?:है|हैं|था|थी|हूं|हो गया|हो गई|हो गयी|हुआ|हुई|से पीडित)",
        rf"(?:{_HI_ILL}) (?:की|का) (?:बीमारी|दवा|दवाई|गोली|इलाज|मरीज)", r"बीमारी (?:है|थी|हो)", r"(?:गर्भवती|प्रेग्नेंट) (?:हूं|है|थी)",
        rf"{_HI_MINE} (?:ऑपरेशन|सर्जरी|इलाज|थेरेपी|थेरेपिस्ट|बीमारी)",
        rf"(?:{_HL_ILL})(?: (?:ki|ka) (?:b[ie]+mari|problem|mareez|patient))? (?:hai|hain|tha|thi|hoon|hun|ho gaya|ho gayi|hua|hui|se peedit)",
        rf"(?:{_HL_ILL}) (?:ki|ka) (?:b[ie]+mari|dawa|dawai|davai|goli|ila+j|mareez)", r"b[ie]+mari (?:hai|thi|ho)", r"pregnant (?:hoon|hun|hu|hai|thi)",
        rf"{_HL_MINE} (?:operation|surgery|ila+j|therapy|therapist|b[ie]+mari)",
        r"(?:tengo|tiene|padezco|sufro de|me diagnosticaron|diagnosticad[oa] (?:con|de)) (?:\w+ ){0,2}(?:diabetes|cancer|asma|epilepsia|depresion|ansiedad|alergias?|migranas?|vih|hipertension|tdah)",
        r"(?:soy|es) (?:diabetic|alergic|asmatic)[oa]", r"(?:estoy|esta) embarazada", r"mi (?:medicacion|tratamiento|terapeuta|psicolog[oa]|psiquiatra|diagnostico|cirugia|enfermedad)",
    ],
    "financial": [
        rf"{_HI_MINE} (?:\S+ )?(?:सैलरी|तनख्वाह|वेतन|आमदनी|कमाई|कर्ज|कर्जा|लोन|उधार|बैंक बैलेंस|बैंक खाता|बैंक अकाउंट|बचत|ईएमआई)", r"(?:कर्ज|कर्जा|लोन|उधार|ईएमआई) (?:है|लिया|चुका|ले)\S*",
        r"(?:रुपये|रुपए|रुपया|लाख|हजार) .{0,12}?कमात\S*",
        rf"{_HL_MINE} (?:\w+ )?(?:salary|tankhwah?|income|kama+i|karza?|loan|udha+r|bank balance|bank account|khata|savings|bachat|emi)",
        r"(?:karza?|loan|udha+r|emi) (?:hai|liya|chuka|le)\w*", r"\d[\d,]*.{0,16}? kama+t\w*",
        r"(?:gano|cobro|debo) .{0,15}?\d[\d.,]*", r"mi (?:cuenta bancaria|prestamo|nomina|hipoteca|deuda|sueldo|salario)|mis (?:ahorros|deudas)", r"tengo (?:una (?:deuda|hipoteca)|deudas|un prestamo)",
    ],
    "religion": [
        r"(?:हिंदू|हिन्दू|मुस्लिम|मुसलमान|ईसाई|सिख|बौद्ध|यहूदी|नास्तिक|कैथोलिक) (?:हूं|है|हैं|परिवार|धर्म)", r"(?:मेरा|मेरी|हमारा|उसका) (?:धर्म|मजहब)",
        r"(?:मंदिर|मस्जिद|गुरुद्वारा|गुरुद्वारे|चर्च|दरगाह) .{0,12}?(?:जाता|जाती|जाते)", r"नमाज (?:पढ|अदा)\S*|रोजा रखत\S*|पूजा करत\S*",
        r"(?:hindu|muslim|musalma+n|isai|christian|sikh|buddhist|na+stik|atheist) (?:hoon|hun|hu|hain?|family|dharm|parivar)", r"(?:mera|meri|hamara|uska) (?:dharm|dharam|ma[zj]hab|religion)",
        r"(?:mandir|masjid|gurudwara|gurdwara|church|dargah) .{0,12}?ja+t[aei]", r"nama+z padh?\w*|roza rakh\w*|poo?ja kart\w*",
        r"(?:soy|somos) (?:catolic|cristian|musulman|judi|budist|ate|evangelic|protestant)\w*", r"voy a (?:misa|la iglesia|la mezquita|la sinagoga)", r"mi (?:religion|fe|iglesia)",
    ],
    "children": [
        rf"{_HI_MINE} (?:(?:छोटा|छोटी|छोटे|बडा|बडी|बडे|एक|दो|तीन|\d) )*(?:बेटा|बेटी|बेटे|बेटियां|बेटियों|बच्चा|बच्ची|बच्चे|बच्चों|पोता|पोती|नाती|नातिन)",
        r"(?:एक|दो|तीन|चार|\d) (?:बेटा|बेटी|बेटे|बेटियां|बच्चा|बच्ची|बच्चे) (?:है|हैं)",
        rf"{_HL_MINE} (?:(?:chh?ota|chh?oti|chh?ote|bada|badi|bade|ek|do|teen|\d) )*(?:beta(?! (?:app|version|test|release|build|site|product))|beti|bete|betiyan|betiyon|bac+h+a|bac+h+i(?! hui)|bac+h+e|bac+h+on|pota|poti)",
        r"(?:ek|do|teen|char|\d) (?:beta|beti|bete|betiyan|bac+h+a|bac+h+i|bac+h+e) (?:hai|hain)",
        r"(?:mi|mis|su|sus) (?:hij[oa]s?|nin[oa]s?|bebe|niet[oa]s?)", r"tengo (?:un|una|dos|tres|cuatro|\d) (?:hij[oa]s?|nin[oa]s?|bebe)",
    ],
    "credentials": [
        rf"{_HI_MINE} (?:\S+ ){{0,3}}?(?:पासवर्ड|पासकोड|ओटीपी|सीवीवी|पिन(?! कोड)|password|otp|pin(?! code))", r"(?:पासवर्ड|पासकोड|ओटीपी|सीवीवी|पिन(?! कोड)|password|otp) \S+ है",
        r"(?:आधार|पैन|खाता|अकाउंट|कार्ड|पासपोर्ट) (?:कार्ड )?(?:नंबर|नम्बर|संख्या)",
        rf"{_HL_MINE} (?:\w+ ){{0,3}}?(?:password|passcode|otp|cvv|pin(?! ?code))", r"(?:password|passcode|otp|cvv|pin(?! ?code)) \S+ hai",
        r"(?:aa?dha+r|pan|khata|account|passport) (?:card )?(?:number|no|nambar)",
        r"mi (?:\w+ ){0,3}?(?:contrasena|clave|pin|cvv)", r"(?:contrasena|clave)(?: de \w+)? es \S+", r"(?:numero de (?:cuenta|tarjeta|pasaporte)|mi dni)",
    ],
}
_PRIVATE = {topic: _rx("|".join(patterns)) for topic, patterns in _PRIVATE.items()}


def private_topics(text: str) -> list[str]:
    t = plain(text)
    return [topic for topic, rx in _PRIVATE.items() if rx.search(t)]


# --- fixed replies --------------------------------------------------------------

_SAY: dict[str, dict[str, str]] = {
    "forgot_one": {EN: "Done. I've forgotten that.", HINDI: "हो गया। इसे भुला दिया गया है।", HINGLISH: "Ho gaya. Ise bhula diya gaya hai.", SPANISH: "Listo. Ya lo he olvidado."},
    "forgot_many": {EN: "Done. I've forgotten those {n} things.", HINDI: "हो गया। ये {n} बातें भुला दी गई हैं।", HINGLISH: "Ho gaya. Ye {n} baatein bhula di gayi hain.",
                    SPANISH: "Listo. He olvidado esas {n} cosas."},
    "forgot_all": {EN: "Done. I've deleted everything I had remembered about you ({n} item{s}).", HINDI: "हो गया। आपके बारे में सेव की गई सारी बातें मिटा दी गई हैं (कुल {n})।",
                   HINGLISH: "Ho gaya. Aapke baare mein save ki gayi saari baatein mita di gayi hain (kul {n}).", SPANISH: "Listo. He borrado todo lo que recordaba de ti ({n} en total)."},
    "nothing_at_all": {EN: "There was nothing stored about you, and I won't keep anything from before this point.",
                       HINDI: "आपके बारे में कुछ भी सेव नहीं था, और अब तक की कोई बात सेव नहीं की जाएगी।", HINGLISH: "Aapke baare mein kuch bhi save nahi tha, aur ab tak ki koi baat save nahi ki jayegi.",
                       SPANISH: "No había nada guardado sobre ti, y no guardaré nada de lo anterior."},
    "cancelled": {EN: "Okay, I haven't deleted anything.", HINDI: "ठीक है, कुछ भी नहीं मिटाया गया।", HINGLISH: "Theek hai, kuch bhi delete nahi kiya gaya.", SPANISH: "De acuerdo, no he borrado nada."},
    "wont_keep": {EN: "Okay, I won't keep that.", HINDI: "ठीक है, यह बात सेव नहीं की जाएगी।", HINGLISH: "Theek hai, ye baat save nahi ki jayegi.", SPANISH: "De acuerdo, no lo guardaré."},
    "already_gone": {EN: "That was already gone, so there was nothing to delete.", HINDI: "यह पहले ही मिट चुका था, इसलिए मिटाने को कुछ नहीं था।",
                     HINGLISH: "Ye pehle hi mit chuka tha, isliye delete karne ko kuch nahi tha.", SPANISH: "Eso ya no estaba, así que no había nada que borrar."},
    "not_stored": {EN: "I don't have anything like that stored, and I won't keep it.", HINDI: "ऐसा कुछ सेव नहीं है, और इसे सेव किया भी नहीं जाएगा।",
                   HINGLISH: "Aisa kuch save nahi hai, aur ise save kiya bhi nahi jayega.", SPANISH: "No tengo nada así guardado, y no lo guardaré."},
    "unmatched": {EN: "I couldn't tell which memory you mean, so nothing was deleted. You can delete it on the Memory page.",
                  HINDI: "समझ नहीं आया कि आप किस बात की बात कर रहे हैं, इसलिए कुछ भी नहीं मिटाया गया। आप इसे Memory पेज पर खुद मिटा सकते हैं।",
                  HINGLISH: "Samajh nahi aaya ki kaunsi baat bhoolni hai, isliye kuch bhi delete nahi hua. Aap ise Memory page par khud delete kar sakte hain.",
                  SPANISH: "No sé a qué recuerdo te refieres, así que no he borrado nada. Puedes borrarlo en la página Memory."},
    "which": {EN: "Which of these should I forget? {options} You can say a number, 'all', or 'none'.", HINDI: "इनमें से क्या भुलाना है? {options} नंबर, 'सब' या 'कोई नहीं' लिखें।",
              HINGLISH: "Inmein se kya bhoolna hai? {options} Number, 'sab' ya 'koi nahi' likhein.", SPANISH: "¿Cuál de estos debo olvidar? {options} Di un número, 'todos' o 'ninguno'."},
    "this_one": {EN: "Should I forget this? {options} You can say 'yes' or 'no'.", HINDI: "क्या इसे भुला दिया जाए? {options} 'हाँ' या 'नहीं' लिखें।",
                 HINGLISH: "Kya ise bhula diya jaye? {options} 'Haan' ya 'nahi' likhein.", SPANISH: "¿Debo olvidar esto? {options} Di 'sí' o 'no'."},
    "nothing_saved": {EN: "I don't have anything saved about you right now.", HINDI: "अभी आपके बारे में कुछ भी सेव नहीं है।", HINGLISH: "Abhi aapke baare mein kuch bhi save nahi hai.",
                      SPANISH: "Ahora mismo no tengo nada guardado sobre ti."},
    "remembered": {EN: "Here's what I remember about you:", HINDI: "आपके बारे में ये बातें याद हैं:", HINGLISH: "Aapke baare mein ye baatein yaad hain:", SPANISH: "Esto es lo que recuerdo de ti:"},
    "can_forget": {EN: "You can ask me to forget any of these.", HINDI: "इनमें से किसी को भी भूलने के लिए कह सकते हैं।", HINGLISH: "Inmein se kisi ko bhi bhoolne ke liye keh sakte hain.",
                   SPANISH: "Puedes pedirme que olvide cualquiera de ellas."},
    "chat_off": {EN: "Memory is off for this conversation.", HINDI: "इस बातचीत से कुछ भी सेव नहीं किया जाएगा।", HINGLISH: "Is baatcheet se kuch bhi save nahi kiya jayega.",
                 SPANISH: "No guardaré nada de esta conversación."},
    "private_chat": {EN: "Account memory is unavailable in a guest conversation.", HINDI: "प्राइवेट चैट में मेमोरी का इस्तेमाल नहीं होता।", HINGLISH: "Private chat mein memory ka istemal nahi hota.",
                     SPANISH: "La memoria no está disponible en un chat privado."},
    "sensitive": {HINDI: "बताने के लिए धन्यवाद। ऐसी निजी जानकारी कभी सेव नहीं की जाती, यह सिर्फ इसी बातचीत में रहेगी।",
                  HINGLISH: "Batane ke liye shukriya. Aisi niji jaankari kabhi save nahi ki jaati, ye sirf isi baatcheet mein rahegi.",
                  SPANISH: "Gracias por contármelo. Nunca guardo ese tipo de datos privados, así que se queda solo en esta conversación."},
    "busy": {HINDI: "AI मॉडल अभी व्यस्त है, इसलिए इसका जवाब नहीं दिया जा सका और कुछ सेव नहीं हुआ। एक मिनट बाद फिर से भेजें।",
             HINGLISH: "AI model abhi busy hai, isliye iska jawab nahi diya ja saka aur kuch save nahi hua. Ek minute baad phir se bhejein.",
             SPANISH: "El modelo de IA está ocupado, así que no he podido responder ni guardar nada. Vuelve a enviarlo en un minuto."},
    "english_only": {HINDI: "बिना AI मॉडल के सिर्फ अंग्रेज़ी समझी जा सकती है, इसलिए कुछ सेव नहीं हुआ। हिंदी में बात करने के लिए Settings में मॉडल जोड़ें।",
                     HINGLISH: "Bina AI model ke sirf English samajh aati hai, isliye kuch save nahi hua. Hinglish mein baat karne ke liye Settings mein model jodein.",
                     SPANISH: "Sin un modelo de IA solo entiendo inglés, así que no he guardado nada. Conecta un modelo en Settings para hablar en español."},
}


def say(lang: str, what: str, **values: object) -> str:
    return _SAY[what].get(lang, _SAY[what].get(EN, "")).format(**values)
