"""Offline regressions for applicability scope formation and lifecycle state transitions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.memory.embeddings import SentenceTransformerEmbedder
from app.memory.scope import key_phrase, validate_applies_when
from tests.conftest import extraction, prop


def _say(svc, message, *proposals, user="u", thread=None, **kwargs):
    svc.llm.add("extraction", extraction(*proposals))
    return svc.assistant.run_turn(user, thread, message, **kwargs)


def test_replay_of_live_failures_preserves_scope_and_repairs_project_completion(svc):
    # Replays actual malformed outputs observed on Gemini 3.5-Flash-Lite, 3.1-Flash-Lite & 3.6-Flash:
    # 1) applies_when="always" on project/fact memories
    # 2) action="invalidate" when completing the billing portal project
    first = _say(
        svc,
        "I'm building a billing portal at work and a gardening tracker on weekends.",
        prop(key="project.work.billing_portal", kind="project",
             value="The user is building a billing portal at work.",
             applies_when="building or checking work projects",
             evidence="building a billing portal at work"),
        prop(key="project.personal.gardening_tracker", kind="project",
             value="The user is building a gardening tracker on weekends.",
             applies_when="always",  # actual observed Gemini defect
             evidence="gardening tracker on weekends"),
    )
    recs = {m.canonical_key: m for m in svc.engine.list_memories("u")}
    g = recs["project.personal.gardening_tracker"]
    assert g.metadata["applies_when"] == ""
    assert g.metadata["scope_status"] == "invalid_unconditional_scope"
    assert g.aux_embedding is None

    # Model emits INVALIDATE on project completion targeting billing_portal (reproduces live Gemini)
    _say(
        svc,
        "Good news, I finished the billing portal yesterday!",
        prop(action="invalidate", target="project.work.billing_portal", key="project.work.billing_portal",
             kind="project", evidence="finished the billing portal"),
        thread=first.thread_id,
    )
    after = {m.canonical_key: m for m in svc.engine.list_memories("u")}
    assert "project.work.billing_portal" in after
    assert "finished" in after["project.work.billing_portal"].value.lower()
    assert after["project.work.billing_portal"].metadata["applies_when"] == "building or checking work projects"
    assert after["project.personal.gardening_tracker"].value == "The user is building a gardening tracker on weekends."


def test_scope_validation_privacy_degeneracy_and_update_preservation(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        # Communication preference allows "always" and normalizes broad global aliases
        s, st = validate_applies_when("every conversation", kind="communication_preference",
                                      value="Prefers crisp answers", evidence="always crisp answers")
        assert s == "always" and st == "normalized_global"

        # Private/degenerate scopes are cleared even when value is benign
        assert validate_applies_when("Lives in Porto", kind="fact", value="Lives in Porto",
                                     evidence="lives in Porto") == ("", "degenerate_scope")
        s_priv, st_priv = validate_applies_when("when tracking Her PIN is 4162", kind="fact",
                                                value="Uses notebook", evidence="uses notebook")
        assert s_priv == "" and "credentials" in st_priv

        # Sibling cross-contamination check on ADD using real MiniLM
        _say(svc, "I use sepia ink when restoring vintage photographs.",
             prop(key="media.photo", kind="preference", value="Uses sepia ink",
                  applies_when="restoring vintage photographs",
                  evidence="sepia ink when restoring vintage photographs"))
        _say(svc, "I prefer cyan washes for architectural exteriors.",
             prop(key="media.facade", kind="preference", value="Prefers cyan washes",
                  applies_when="restoring vintage photographs",  # colliding sibling scope
                  evidence="cyan washes for architectural exteriors"))
        by_key = {m.canonical_key: m for m in svc.engine.list_memories("u")}
        assert by_key["media.facade"].metadata["scope_status"] == "inconsistent_scope"
        assert by_key["media.facade"].metadata["applies_when"] == ""

        # Preserving valid applies_when during UPDATE when model emits "" or "always"
        _say(svc, "For kiln firing pottery, I want a reduction atmosphere.",
             prop(key="kiln.pottery", kind="preference", value="Wants a reduction atmosphere",
                  applies_when="firing pottery in a kiln",
                  evidence="kiln firing pottery, I want a reduction atmosphere"))
        _say(svc, "Switch pottery kiln firing to an oxidation atmosphere.",
             prop(action="update", target="kiln.pottery", key="kiln.pottery", kind="preference",
                  value="Prefers oxidation atmosphere", applies_when="always",  # malformed update scope
                  evidence="Switch pottery kiln firing to an oxidation atmosphere"))
        kiln = {m.canonical_key: m for m in svc.engine.list_memories("u")}["kiln.pottery"]
        assert kiln.value == "Prefers oxidation atmosphere"
        assert kiln.metadata["applies_when"] == "firing pottery in a kiln"
        assert kiln.metadata["scope_status"] == "preserved_on_update"
        assert kiln.aux_embedding is not None
    finally:
        svc.close()


def test_lifecycle_distinctions_across_unfamiliar_entities(svc):
    start = datetime(2026, 2, 2, tzinfo=timezone.utc)
    # 1. Persistent project completion ("shipped") repairs to state UPDATE, not DELETE
    _say(svc, "I am developing an acoustic sensor array for caves.",
         prop(key="project.sensor", kind="project", value="Developing an acoustic sensor array for caves",
              applies_when="working on electronics and acoustic field gear",
              evidence="developing an acoustic sensor array"), observed_at=start)
    _say(svc, "I shipped the acoustic sensor array to the field team!",
         prop(action="invalidate", target="project.sensor", kind="project",
              evidence="shipped the acoustic sensor array"), observed_at=start + timedelta(minutes=5))
    recs = {m.canonical_key: m for m in svc.engine.list_memories("u", now=start + timedelta(minutes=10))}
    assert "shipped an acoustic sensor array" in recs["project.sensor"].value.lower()

    # 2. Completed TEMPORARY activity is cleanly invalidated (not kept indefinitely)
    _say(svc, "Finish the quarterly slides before 2026-02-05.",
         prop(key="goal.slides", kind="goal", value="Preparing the quarterly slides",
              durability="temporary", valid_until="2026-02-05", evidence="quarterly slides before 2026-02-05"),
         observed_at=start)
    _say(svc, "I finished the quarterly slides!",
         prop(action="invalidate", target="goal.slides", evidence="finished the quarterly slides"),
         observed_at=start + timedelta(minutes=2))
    assert "goal.slides" not in {m.canonical_key for m in svc.engine.list_memories("u", now=start + timedelta(minutes=10))}

    # 3. Negated, prepositional ("stopped by"), and unrepairable invalidations are REJECTED (target safe)
    _say(svc, "I am restoring a brass sextant and keep cold-pressed olive oil in the pantry.",
         prop(key="project.sextant", kind="project", value="Restoring a brass sextant",
              evidence="restoring a brass sextant"),
         prop(key="pantry.oil", kind="fact", value="Keeps cold-pressed olive oil in the pantry",
              evidence="cold-pressed olive oil"), observed_at=start)
    for text, target_key, ev in [
        ("I haven't cancelled the brass sextant restoration.", "project.sextant", "haven't cancelled the brass sextant"),
        ("I stopped by the hardware shop for parts for the brass sextant.", "project.sextant", "stopped by the hardware shop for parts for the brass sextant"),
        ("I finished the olive oil in the pantry.", "pantry.oil", "finished the olive oil"),
    ]:
        _say(svc, text, prop(action="invalidate", target=target_key, evidence=ev),
             observed_at=start + timedelta(minutes=10))
    kept = {m.canonical_key for m in svc.engine.list_memories("u", now=start + timedelta(minutes=12))}
    assert {"project.sextant", "pantry.oil"} <= kept

    # 4. Replacement cue in invalidation clause without update is rejected rather than leaving an empty slot
    _say(svc, "I use charcoal pencils for figure sketches.",
         prop(key="tool.sketch", kind="preference", value="Uses charcoal pencils",
              applies_when="figure sketching", evidence="charcoal pencils"), observed_at=start)
    _say(svc, "I stopped using charcoal pencils and switched to graphite sticks.",
         prop(action="invalidate", target="tool.sketch",
              evidence="stopped using charcoal pencils and switched to graphite sticks"),
         observed_at=start + timedelta(minutes=15))
    assert "tool.sketch" in {m.canonical_key for m in svc.engine.list_memories("u", now=start + timedelta(minutes=20))}

    # 5. Genuine non-negated retraction IS deleted, while unrelated projects stay safe
    _say(svc, "We cancelled the brass sextant restoration altogether.",
         prop(action="invalidate", target="project.sextant",
              evidence="cancelled the brass sextant restoration"),
         observed_at=start + timedelta(minutes=20))
    final = {m.canonical_key for m in svc.engine.list_memories("u", now=start + timedelta(minutes=25))}
    assert "project.sextant" not in final
    assert "project.sensor" in final


def test_minilm_scope_fallback_measurement_confirms_value_of_real_scopes(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        # Unscoped fact (after invalid applies_when="always" stripped): precision preserved on negatives,
        # while paraphrased shop cash-flow query cannot pass without a true situational scope.
        _say(svc, "I run a bookshop called Page Turner and I live in Porto.",
             prop(key="user.occupation.business", kind="fact",
                  value="User runs a small bookshop called Page Turner", applies_when="always",
                  evidence="run a bookshop called Page Turner"),
             prop(key="user.location", kind="fact",
                  value="User lives in Porto", applies_when="always",
                  evidence="live in Porto"))
        assert not svc.engine.retrieve("u", "What is the capital of Peru?")
        # Direct mention still matches via content_match; key_phrase+value is NOT injected as synthetic scope
        assert {r.memory.canonical_key for r in svc.engine.retrieve("u", "Tell me about my bookshop Page Turner")} == {"user.occupation.business"}
        assert "key_phrase" not in key_phrase("user.occupation.business")
    finally:
        svc.close()
