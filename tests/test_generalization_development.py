"""Development cases authored from the assignment, independent of supplied conversations."""

from datetime import datetime, timedelta, timezone

import pytest

from app.memory.contracts import MemoryCandidate
from app.memory.embeddings import SentenceTransformerEmbedder
from app.memory.privacy import check_persistable
from app.storage.sqlite_repo import WriteRejectedError
from tests.conftest import extraction, prop


@pytest.fixture(scope="session")
def minilm():
    return SentenceTransformerEmbedder("all-MiniLM-L6-v2")


def say(svc, message, *proposals, thread=None, user="operator", **kwargs):
    svc.llm.add("extraction", extraction(*proposals))
    return svc.assistant.run_turn(user, thread, message, **kwargs)


def memories(svc, user="operator"):
    return {m.canonical_key: m.value for m in svc.engine.list_memories(user)}


@pytest.mark.parametrize("value", [
    "Prefers token buckets for traffic shaping",
    "Investigates ceramic glaze defects",
    "Collects recordings of earning calls for a linguistics corpus",
    "The spindle speed is 12",
    "Studies the history of hospitals",
    "Repara relojes y estudia el son cubano",
])
def test_benign_surface_forms(value):
    assert check_persistable([value]).allowed


@pytest.mark.parametrize("value,category", [
    ("Her fingers go numb after each infusion", "health"),
    ("Debe tres mensualidades de su hipoteca", "financial"),
    ("Ma fille entre au collège en septembre", "children"),
    ("Follows the Baháʼí faith", "religion"),
    ("Mot de passe : c0ffee77", "credentials"),
    ("Her access token is zebra-mint-8471", "credentials"),
    ("Her PIN is 4162", "credentials"),
    ("The one in primary school sleeps with the light on", "children"),
])
def test_sensitive_disclosures_are_rejected(value, category):
    result = check_persistable([value])
    assert not result.allowed and category in result.reason


def test_sensitive_auxiliary_metadata_is_rejected_at_repository(svc):
    candidate = MemoryCandidate(canonical_key="instruments", value="Repairs mandolins",
                                metadata={"alternate": {"notes": "My PIN is 4162"}})
    with pytest.raises(WriteRejectedError):
        svc.repo.create_memory("operator", candidate)
    assert not memories(svc)


def test_arbitrary_scopes_paraphrase_override_and_isolation(make_services, minilm):
    svc = make_services(embedder=minilm)
    say(svc, "For pottery firing, I want a reduction atmosphere. For jewelry soldering use an oxidizing flame.",
        prop(key="kiln.atmosphere.pottery", kind="preference", value="Prefers reduction",
             evidence="I want a reduction atmosphere", applies_when="firing pottery in a ceramics kiln"),
        prop(key="flame.jewelry", kind="preference", value="Uses an oxidizing flame",
             evidence="For jewelry soldering use an oxidizing flame", applies_when="soldering precious metal jewelry"))
    say(svc, "Yes, and always answer in short paragraphs.",
        prop(key="style.paragraphs", kind="communication_preference", value="Prefers short paragraphs",
             evidence="always answer in short paragraphs", applies_when="always"))
    standing = {"style.paragraphs"}
    for query, expected in [
        ("What atmosphere should I use when baking clay vessels?", standing | {"kiln.atmosphere.pottery"}),
        ("How should I set the torch for joining a silver ring?", standing | {"flame.jewelry"}),
        ("Identify this pottery shard from its stamped maker's mark.", standing),
        ("Suggest an itinerary for the train journey.", standing),
        ("For this reply, use a table instead of paragraphs.", set()),
    ]:
        assert {r.memory.canonical_key for r in svc.engine.retrieve("operator", query)} == expected, query
    assert not svc.engine.retrieve("visitor", "What atmosphere should I use when baking clay vessels?")


def test_temporary_search_and_enduring_search_distinguished_by_duration(svc):
    say(svc, "Find a microscope rental for this afternoon.",
        prop(key="goal.rental", kind="goal", value="Needs a microscope rental", evidence="Find a microscope rental"))
    say(svc, "I'm searching for a dark-sky observing site over the next six months.",
        prop(key="goal.observatory", kind="goal", value="Is searching for a dark-sky observing site",
             evidence="searching for a dark-sky observing site"))
    assert memories(svc) == {"goal.observatory": "Is searching for a dark-sky observing site"}


def test_real_scope_change_and_colliding_scope_are_distinct(svc):
    say(svc, "I use a reed pen for copperplate and a brush for seal script.",
        prop(key="tool.copperplate", kind="preference", value="Uses a reed pen for copperplate",
             evidence="reed pen for copperplate", applies_when="copperplate calligraphy"),
        prop(key="tool.seal", kind="preference", value="Uses a brush for seal script",
             evidence="brush for seal script", applies_when="seal script calligraphy"))
    say(svc, "Switch copperplate to a steel nib.",
        prop(action="update", target="tool.seal", key="tool.seal", kind="preference",
             value="Uses a steel nib for copperplate", evidence="Switch copperplate to a steel nib",
             applies_when="copperplate calligraphy"))
    assert memories(svc)["tool.seal"] == "Uses a brush for seal script"
    say(svc, "Switch copperplate to a steel nib.",
        prop(action="update", target="tool.copperplate", key="tool.copperplate", kind="preference",
             value="Uses a steel nib for copperplate", evidence="Switch copperplate to a steel nib",
             applies_when="copperplate calligraphy"))
    assert memories(svc) == {"tool.seal": "Uses a brush for seal script",
                             "tool.copperplate": "Uses a steel nib for copperplate"}


def test_model_collision_cannot_overwrite_distinct_named_project(svc):
    say(svc, "I'm restoring the Meridian tide gauge.",
        prop(key="project.meridian", value="Restoring the Meridian tide gauge", kind="project",
             evidence="restoring the Meridian tide gauge"))
    svc.llm.add("reconcile", {"decision": "update", "merged_value": "Restoring the Meridian fog bell"})
    say(svc, "I've started restoring the Meridian fog bell too.",
        prop(key="project.meridian", value="Restoring the Meridian fog bell", kind="project",
             evidence="restoring the Meridian fog bell"))
    assert memories(svc)["project.meridian"] == "Restoring the Meridian tide gauge"


def test_invalid_proposal_output_is_not_a_partial_write(svc):
    svc.llm.add("extraction", extraction(prop(key="hobby", value="Repairs radios", evidence="repair radios"),
                                        {"action": "replace_everything"}))
    out = svc.assistant.run_turn("operator", None, "I repair radios.")
    assert not memories(svc)
    assert svc.repo.get_trace("operator", out.trace_id)["write"]["error"] == "invalid_model_output"


def test_named_goal_deletion_retires_replay_but_keeps_independent_fact(svc):
    start = datetime(2026, 2, 2, tzinfo=timezone.utc)
    first = say(svc, "I'm preparing for the ridge traverse. Use the contour sheet for the ridge traverse. I repair violins.",
                prop(key="goal.ridge_traverse", kind="goal", value="Preparing for the ridge traverse",
                     evidence="preparing for the ridge traverse"),
                prop(key="route.contour", kind="project", value="Uses the contour sheet for the ridge traverse",
                     evidence="Use the contour sheet for the ridge traverse", applies_when="ridge traverse"),
                prop(key="skill.luthiery", value="Repairs violins", evidence="repair violins"), observed_at=start)
    svc.llm.add("forget_resolve", lambda msgs: {"scope": "group", "targets": [
        line.split(":", 1)[0] for line in msgs[-1]["content"].splitlines()
        if line.startswith("F") and "ridge traverse" in line.lower()
    ]})
    deleted = svc.assistant.run_turn("operator", first.thread_id, "Forget everything about my ridge traverse.",
                                    observed_at=start + timedelta(seconds=1))
    assert "forgotten" in deleted.reply.lower()
    assert memories(svc) == {"skill.luthiery": "Repairs violins"}
    svc.assistant.run_turn("operator", "reimport", "I'm preparing for the ridge traverse.",
                           observed_at=start, replay=True)
    assert memories(svc) == {"skill.luthiery": "Repairs violins"}
