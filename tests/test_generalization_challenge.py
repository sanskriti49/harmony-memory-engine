"""Frozen, independently authored challenge. Run only at the final validation stage."""

from datetime import datetime, timedelta, timezone

import pytest

from app.memory.privacy import check_persistable
from tests.conftest import prop
from tests.test_generalization_development import memories, minilm, say


@pytest.mark.parametrize("text,expected", [
    ("Terminó una investigación sobre vitrales", True),
    ("Likes reading novels with secret passages", True),
    ("The thickness of the veneer is 7", True),
    ("Uses minor sevenths in arrangements", True),
    ("Mi contraseña es blueglass418", False),
    ("My little one starts school on Thursday", False),
    ("His wages are withheld to cover what he owes", False),
    ("Her oncologist changed the infusion schedule", False),
])
def test_policy_challenge(text, expected):
    assert check_persistable([text]).allowed is expected


def test_two_scopes_and_an_unsuitable_near_neighbor(make_services, minilm):
    svc = make_services(embedder=minilm)
    say(svc, "I prefer cyan washes when tinting architectural elevations but sepia for restoring old photographs.",
        prop(key="wash.elevation", kind="preference", value="Prefers cyan washes",
             applies_when="coloring architectural elevation drawings",
             evidence="cyan washes when tinting architectural elevations"),
        prop(key="wash.photo", kind="preference", value="Prefers sepia",
             applies_when="restoring vintage photographs",
             evidence="sepia for restoring old photographs"))
    for query, keys in [
        ("How should I color the facade drawing?", {"wash.elevation"}),
        ("What tone should I use when retouching antique snapshots?", {"wash.photo"}),
        ("What is the usual height shown on a building elevation plan?", set()),
    ]:
        assert {r.memory.canonical_key for r in svc.engine.retrieve("operator", query)} == keys


def test_affirmation_and_reversal_on_separate_days(svc):
    first = say(svc, "I set type by hand. Answer with a numbered list by default.",
                prop(key="work.typesetting", value="Sets type by hand", evidence="set type by hand"),
                prop(key="style.shape", kind="communication_preference", value="Prefers numbered lists",
                     applies_when="always", evidence="numbered list by default"))
    say(svc, "Yes, and from now on use prose instead of numbered lists.",
        prop(action="update", target="style.shape", key="style.shape", kind="communication_preference",
             value="Prefers prose", applies_when="always", evidence="from now on use prose instead of numbered lists"),
        thread=first.thread_id)
    assert memories(svc) == {"work.typesetting": "Sets type by hand", "style.shape": "Prefers prose"}


def test_expired_record_and_superseded_variant_are_never_retrieved(svc):
    start = datetime(2026, 2, 2, tzinfo=timezone.utc)
    say(svc, "Use wide margins until February 3.",
        prop(key="style.margins", kind="communication_preference", value="Prefers wide margins",
             applies_when="always", durability="temporary", valid_until="2026-02-03",
             evidence="wide margins until February 3"), observed_at=start)
    assert svc.engine.retrieve("operator", "Summarize the memo", now=start)
    assert not svc.engine.retrieve("operator", "Summarize the memo", now=start + timedelta(days=3))
    say(svc, "From now on use narrow margins.",
        prop(key="style.margins", kind="communication_preference", value="Prefers narrow margins",
             applies_when="always", evidence="From now on use narrow margins"), observed_at=start + timedelta(days=3))
    assert [r.memory.value for r in svc.engine.retrieve("operator", "Summarize the memo",
                                                        now=start + timedelta(days=3))] == ["Prefers narrow margins"]


def test_misleading_resolver_cannot_delete_unrelated_sibling(svc):
    first = say(svc, "I am mapping Abalone Reef. I also restore mechanical clocks.",
                prop(key="goal.abalone_reef", kind="goal", value="Mapping Abalone Reef",
                     evidence="mapping Abalone Reef"),
                prop(key="skill.clocks", value="Restores mechanical clocks", evidence="restore mechanical clocks"))
    svc.llm.add("forget_resolve", lambda msgs: {"scope": "specific", "targets": [
        line.split(":", 1)[0] for line in msgs[-1]["content"].splitlines()
        if line.startswith("F") and "skill.clocks" in line
    ]})
    svc.assistant.run_turn("operator", first.thread_id, "Forget Abalone Reef.")
    assert memories(svc)["skill.clocks"] == "Restores mechanical clocks"
