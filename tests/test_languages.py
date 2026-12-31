"""Memory commands, private topics and honest replies in Hindi, Hinglish and Spanish."""

import pytest

from app.llm.local import LocalBrain
from app.memory import languages
from app.memory.intents import classify, parse_choice
from app.memory.privacy import lexicon_categories
from tests.conftest import extraction, prop
from tests.test_memory_lifecycle import say, values


@pytest.mark.parametrize("text,intent", [
    ("मसाला चाय वाली बात भूल जाओ", "forget"),
    ("भूल जाओ कि मुझे मसाला चाय पसंद है", "forget"),
    ("मेरे बारे में सब कुछ भूल जाओ", "forget_all"),
    ("मेरी सारी यादें मिटा दो", "forget_all"),
    ("चाय के बारे में सब कुछ भूल जाओ", "forget"),
    ("भूल मत जाना कि मैं पुणे में रहती हूँ", "remember"),
    ("याद रखना कि मुझे चाय पसंद है", "remember"),
    ("इसे सेव मत करना", "decline_store"),
    ("इस चैट से कुछ भी सेव मत करना", "thread_no_store"),
    ("तुम्हें मेरे बारे में क्या याद है?", "inspect"),
    ("मैं चाबियां भूल जाती हूँ", "chat"),
    ("मैं सब कुछ भूल जाना चाहती हूँ", "chat"),
    ("फोटो से बैकग्राउंड हटा दो", "chat"),
    ("Bhool jao ki mujhe masala chai pasand hai", "forget"),
    ("chai wali baat memory se hata do", "forget"),
    ("sab kuch bhool jao", "forget_all"),
    ("mat bhoolna ki main Pune mein rehti hoon", "remember"),
    ("ye save mat karna", "decline_store"),
    ("is chat se kuch bhi save mat karna", "thread_no_store"),
    ("tumhe mere baare mein kya yaad hai", "inspect"),
    ("main hamesha chabi bhool jaati hoon", "chat"),
    ("Olvida que me encanta el té", "forget"),
    ("Olvida todo lo que sabes de mí", "forget_all"),
    ("Olvida todo sobre el té", "forget"),
    ("no olvides que vivo en Madrid", "remember"),
    ("no guardes esto", "decline_store"),
    ("no guardes nada de esta conversación", "thread_no_store"),
    ("¿Qué sabes de mí?", "inspect"),
    ("¿Qué sabes de mi ciudad?", "chat"),
    ("Mi hermano siempre olvida sus llaves", "chat"),
    ("olvídalo, sigamos", "chat"),
])
def test_commands(text, intent):
    assert classify(text).intent == intent


@pytest.mark.parametrize("text", ["I moved from Los Angeles to El Paso", "the main thing to do is relax", "I love chai"])
def test_english_with_borrowed_words_stays_english(text):
    assert languages.spoken(text) == languages.EN and classify(text).intent == "chat"


@pytest.mark.parametrize("text,topic", [
    ("मुझे मधुमेह है", "health"), ("मुझे शुगर है", "health"), ("मैं गर्भवती हूँ", "health"),
    ("मेरी सैलरी 50000 है", "financial"), ("मैं रोज़ मंदिर जाती हूँ", "religion"), ("मेरे दो बच्चे हैं", "children"),
    ("मेरा पासवर्ड abc है", "credentials"),
    ("Mujhe sugar ki bimari hai", "health"), ("main mahine ka 50000 kamati hoon", "financial"), ("main muslim hoon", "religion"),
    ("meri beti 5 saal ki hai", "children"), ("mera wifi password abc hai", "credentials"),
    ("soy alérgica al polen", "health"), ("gano 2000 euros al mes", "financial"), ("soy católica", "religion"),
    ("tengo dos hijos", "children"), ("mi contraseña es abc", "credentials"),
])
def test_private_topics_are_recognised(text, topic):
    assert topic in lexicon_categories(text)


@pytest.mark.parametrize("text", [
    "मुझे मसाला चाय पसंद है", "मेरा नाम पूजा है", "मेरा पिन कोड 411001 है", "मैं कैंसर पर रिसर्च करती हूँ", "मेरा भाई दिल्ली में है",
    "chai mein sugar kam", "mera pin code 411001 hai", "mera beta version ready hai", "Vivo en Madrid", "me gusta el azúcar", "Prefers less sugar",
])
def test_ordinary_details_are_not_private(text):
    assert lexicon_categories(text) == []


def test_only_a_certain_match_counts_in_full():
    assert languages.matches("मसाला चाय पसंद", "The user enjoys masala chai") == 1
    assert languages.matches("मुंबई", "Lives in Mumbai") == 1
    assert languages.matches("encanta tea", "Loves chai") == 1
    assert 0 < languages.matches("पुणे", "Likes pine") < 1
    assert 0 < languages.matches("पसंद", "Likes hiking") < 1
    assert languages.matches("दाल", "Lives in Delhi") == 0


def test_choices():
    assert parse_choice("दूसरा वाला", 3) == [1] and parse_choice("२", 3) == [1]
    assert parse_choice("दोनों", 2) == parse_choice("dono", 2) == parse_choice("ambos", 2) == [0, 1]
    assert parse_choice("कोई नहीं", 2) == parse_choice("koi nahi", 2) == parse_choice("ninguno", 2) == []
    assert parse_choice("हाँ", 1) == parse_choice("yes", 1) == [0] and parse_choice("नहीं", 1) == []
    assert parse_choice("yes", 2) is None


def remember(svc, key, value, evidence, t):
    svc.llm.add("extraction", extraction(prop(key=key, value=value, evidence=evidence)))
    say(svc, evidence, t=t)


@pytest.fixture
def stocked(svc):
    remember(svc, "drink.tea", "The user loves masala chai", "I love masala chai", 0)
    remember(svc, "home.city", "The user lives in Delhi", "I live in Delhi", 1)
    assert len(values(svc)) == 2
    return svc


@pytest.mark.parametrize("text", [
    "भूल जाओ कि मुझे मसाला चाय पसंद है", "Bhool jao ki mujhe masala chai pasand hai", "Olvida que me encanta el té"])
def test_forgetting_deletes_the_english_memory(stocked, text):
    reply = say(stocked, text, t=5).reply
    assert values(stocked) == ["The user lives in Delhi"]
    assert reply == languages.say(languages.spoken(text), "forgot_one")


def test_an_uncertain_match_is_offered_and_kept_until_confirmed(stocked):
    t = stocked.assistant.new_thread("u1")
    asked = say(stocked, "भूल जाओ कि मुझे पसंद है", thread=t, t=5)
    assert len(values(stocked)) == 2 and len(asked.clarification["options"]) == 1
    assert "masala chai" in asked.reply and "'हाँ'" in asked.reply
    assert say(stocked, "नहीं", thread=t, t=6).reply == languages.say(languages.HINDI, "cancelled")
    assert len(values(stocked)) == 2
    say(stocked, "भूल जाओ कि मुझे पसंद है", thread=t, t=7)
    say(stocked, "हाँ", thread=t, t=8)
    assert values(stocked) == ["The user lives in Delhi"]


def test_the_models_pick_is_offered_not_deleted(stocked):
    stocked.llm.add("forget_resolve", {"scope": "specific", "targets": ["F1"]})
    asked = say(stocked, "मेरे गृहनगर वाली बात भूल जाओ", t=5)
    assert len(values(stocked)) == 2 and len(asked.clarification["options"]) == 1


def test_no_match_never_claims_a_deletion(stocked):
    assert say(stocked, "मेरी साइकिल वाली बात भूल जाओ", t=5).reply == languages.say(languages.HINDI, "unmatched")
    assert len(values(stocked)) == 2


def test_the_model_is_told_when_nothing_was_deleted(stocked):
    say(stocked, "Oublie que je bois du thé", t=5)
    prompt = next(m for purpose, m in reversed(stocked.llm.calls) if purpose == "response")
    assert "nothing was deleted" in str(prompt)
    assert len(values(stocked)) == 2


def test_a_private_detail_is_not_saved_even_when_translated(svc):
    remember(svc, "health", "The user watches what they eat", "मुझे मधुमेह है", 0)
    assert values(svc) == []


@pytest.mark.parametrize("demo,what", [(True, "busy"), (False, "english_only")])
def test_the_built_in_engine_admits_it_saved_nothing(make_services, demo, what):
    svc = make_services(llm=LocalBrain(demo=demo))
    assert say(svc, "याद रखना कि मुझे मसाला चाय पसंद है").reply == languages.say(languages.HINDI, what)
    assert values(svc) == []
    svc.engine.shutdown()
