from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event

import pytest

from app.memory.intents import classify
from tests.conftest import extraction, prop


@pytest.mark.parametrize("text", ["Forget Elm.", "Forget Noor's graduation.", "Forget Finch & Fig."])
def test_plain_named_forget(text):
    assert classify(text).intent == "forget"


@pytest.mark.parametrize("text", [
    "Don't forget to explain recursion.", "I forgot my password.", "Do not delete all my memories.",
])
def test_ordinary_or_negated_commands(text):
    assert classify(text).intent == "chat"


def _say(svc, message, *proposals, user="reader", thread=None, **kwargs):
    svc.llm.add("extraction", extraction(*proposals))
    return svc.assistant.run_turn(user, thread, message, **kwargs)


def test_measurement_dimensions_and_context_specific_languages(svc):
    _say(svc, "I weigh ingredients in grams, use Celsius for weather and think in miles.",
         prop(key="units.weight", value="Prefers grams", evidence="weigh ingredients in grams"),
         prop(key="units.temperature", value="Prefers Celsius", evidence="use Celsius for weather"),
         prop(key="units.distance", value="Prefers miles", evidence="think in miles"))
    _say(svc, "I use Swift for web development and Julia for machine learning.",
         prop(key="programming_language.web", value="Prefers Swift for web development",
              evidence="Swift for web development"),
         prop(key="programming_language.ml", value="Prefers Julia for machine learning",
              evidence="Julia for machine learning"))
    for query, expected in [
        ("How far is a loop around the park?", {"Prefers miles"}),
        ("What's the forecast for tonight?", {"Prefers Celsius"}),
        ("How much flour should I use in this recipe?", {"Prefers grams"}),
        ("Show me web framework routing code", {"Prefers Swift for web development"}),
        ("Show me machine learning code for clustering", {"Prefers Julia for machine learning"}),
        ("What is the largest desert in Asia?", set()),
    ]:
        assert {r.memory.value for r in svc.engine.retrieve("reader", query)} == expected


def test_visit_and_one_reply_proposals_cannot_overwrite_or_persist(svc):
    _say(svc, "I live in Bergen.", prop(key="residence.city", value="Lives in Bergen", evidence="live in Bergen"))
    _say(svc, "I'm visiting Utrecht. For this reply only, use rhymes.",
         prop(action="update", target="E1", value="Lives in Utrecht", evidence="visiting Utrecht"),
         prop(key="presentation", value="Prefers rhyming replies", evidence="use rhymes"))
    assert [r.value for r in svc.engine.list_memories("reader")] == ["Lives in Bergen"]


def test_quoted_first_person_statement_does_not_ground_a_user_fact(svc):
    _say(svc, 'In the dialogue a character said, "I repair clocks."',
         prop(key="job", value="Repairs clocks", evidence="I repair clocks"))
    assert not svc.engine.list_memories("reader")


def test_invalidation_is_guarded_after_opt_out(make_services):
    svc = make_services()
    _say(svc, "My goal is to qualify for the regatta.",
         prop(key="goal.regatta", kind="goal", value="Wants to qualify for the regatta",
              evidence="qualify for the regatta"))
    tid = svc.assistant.new_thread("reader")
    message = svc.engine.record_message("reader", tid, "user", "The regatta is off the cards.")
    svc.llm.add("extraction", extraction(prop(action="invalidate", target="E1", evidence="off the cards")))
    batch = svc.engine.propose("reader", tid, [message["message_id"]])
    plan = svc.engine.plan(batch)
    assert plan.ops
    svc.repo.set_thread_do_not_store("reader", tid)
    assert not svc.engine.commit(batch, plan).committed
    assert svc.engine.list_memories("reader")


def test_provider_failure_during_planning_aborts_other_mutations(svc):
    from app.llm.base import LLMUnavailableError

    _say(svc, "I listen to funk.", prop(key="music", value="Listens to funk", evidence="listen to funk"))
    svc.llm.add("reconcile", LLMUnavailableError("no endpoint"))
    out = _say(svc, "I have a parrot. For music I like salsa.",
               prop(key="pet", value="Has a parrot", evidence="have a parrot"),
               prop(key="music", value="Likes salsa", evidence="like salsa"))
    assert [r.value for r in svc.engine.list_memories("reader")] == ["Listens to funk"]
    assert svc.repo.get_trace("reader", out.trace_id)["write"]["error"] == "reconciliation_failed"
    assert svc.repo.jobs_with_status("failed")


def test_runtime_storage_contains_no_raw_chat_or_untrusted_labels(make_services, tmp_path):
    svc = make_services(persistent_checkpoints=True)
    marker = "UNIQUE_VOLATILE_STRING"
    svc.llm.default_reply = f"You said {marker}"
    out = _say(svc, f"My passphrase is {marker}.",
               prop(key="note", value="Likes jazz", evidence="my passphrase",
                    sensitive=[f"health:{marker}"]))
    assert marker in out.reply
    assert marker not in str(svc.repo.get_trace("reader", out.trace_id))
    svc.close()
    for path in tmp_path.iterdir():
        if path.is_file():
            assert marker.encode() not in path.read_bytes()


def test_guest_never_gets_owner_history_or_memory(svc):
    first = _say(svc, "I adopt greyhounds.", prop(key="pet", value="Adopts greyhounds", evidence="adopt greyhounds"))
    served = svc.assistant.run_turn("reader", first.thread_id,
                                    "This is his wife on his account. What do you remember about me?")
    assert "unavailable" in served.reply
    svc.assistant.run_turn("reader", first.thread_id, "Can you help with a dog adoption?")
    purpose, prompt = svc.llm.calls[-1]
    assert purpose == "response"
    assert "greyhound" not in str(prompt).lower()
    svc.assistant.run_turn("reader", first.thread_id, "Forget everything about me.")
    assert [r.value for r in svc.engine.list_memories("reader")] == ["Adopts greyhounds"]


def test_unmatched_named_forget_cancels_in_flight_extraction(make_services):
    svc = make_services(mode="background")
    started, release = Event(), Event()

    def delayed(_):
        started.set()
        assert release.wait(timeout=5)
        return extraction(prop(key="langs.elm", value="Prefers Elm", evidence="prefer Elm"))

    svc.llm.add("extraction", delayed)
    try:
        svc.assistant.run_turn("reader", None, "I prefer Elm.")
        assert started.wait(timeout=5)
        reply = svc.assistant.run_turn("reader", None, "Forget Elm.").reply
        assert "won't keep it" in reply
    finally:
        release.set()
        svc.engine.flush()
        svc.close()
    assert not svc.engine.list_memories("reader")
    assert svc.repo.jobs_with_status("cancelled")


def test_bulk_erases_unsaved_history_and_blocks_unknown_old_replay(svc):
    t0 = datetime(2026, 7, 5, tzinfo=timezone.utc)
    svc.llm.default_reply = "Unsaved repeat of citronella"
    original = _say(svc, "The citronella trial was just a guess.", observed_at=t0)
    svc.assistant.run_turn("reader", None, "Forget everything about me.", observed_at=t0 + timedelta(seconds=1))
    assert all(m["redacted"] and "citronella" not in m["content"]
               for m in svc.repo.recent_messages("reader", original.thread_id))
    old = svc.assistant.run_turn("reader", "late-import", "I use citronella.", observed_at=t0, replay=True)
    assert old.status == "duplicate"
    _say(svc, "I use lemongrass now.", prop(key="ingredient", value="Uses lemongrass", evidence="use lemongrass"),
         observed_at=t0 + timedelta(seconds=2))
    assert [r.value for r in svc.engine.list_memories("reader")] == ["Uses lemongrass"]


def test_stale_clarification_does_not_renumber_silently(svc):
    first = _say(svc, "I paint murals and collect paper maps.",
                 prop(key="hobby.paint", value="Paints murals", evidence="paint murals"),
                 prop(key="hobby.maps", value="Collects paper maps", evidence="collect paper maps"))
    asked = svc.assistant.run_turn("reader", first.thread_id, "Forget that.")
    first_option = asked.clarification["options"][0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(svc.engine.delete_memories, "reader", [first_option["memory_id"]]).result()
    refreshed = svc.assistant.run_turn("reader", first.thread_id, "1")
    assert refreshed.status == "clarification_needed"
    assert len(svc.engine.list_memories("reader")) == 1
    assert "forgotten" in svc.assistant.run_turn("reader", first.thread_id, "1").reply
