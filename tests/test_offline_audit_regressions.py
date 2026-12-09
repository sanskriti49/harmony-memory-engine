"""Targeted offline regressions for concurrency locks, lifecycle EOL transitions,
sibling compatibility, unscoped own-task retrieval, UUID scoping, and safe degradation."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.llm.base import LLMUnavailableError
from app.llm.mock import ScriptedLLM
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory import embeddings as emb_mod
from app.memory import forgetting as forget_mod
from app.memory.contracts import MemoryCandidate
from app.memory.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from app.memory.engine import MAX_EXISTING_IN_PROMPT
from app.memory.scope import scope_embedding_text, validate_applies_when
from app.service import build_services
from evaluation.live_generalization_eval import _scan_sqlite_text
from tests.conftest import extraction, prop

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _say(svc, message, *proposals, user="u", thread=None, **kwargs):
    if proposals:
        svc.llm.add("extraction", extraction(*proposals))
    return svc.assistant.run_turn(user, thread, message, **kwargs)


def test_concurrent_build_embedder_shares_model_and_inference_lock(monkeypatch):
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    class DummyST:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            self.model_name = model_name
            self.device = device

        def get_sentence_embedding_dimension(self) -> int:
            return 8

        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32):
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.015)
            with counter_lock:
                active -= 1
            return np.ones((len(texts), 8), dtype=np.float32)

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", DummyST)
    key = "_test_dummy_concurrent_st"
    emb_mod._MODEL_CACHE.pop(key, None)
    emb_mod._MODEL_INFER_LOCKS.pop(key, None)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(pool.map(lambda _: SentenceTransformerEmbedder(key), range(8)))
        assert len({id(e._model) for e in instances}) == 1
        assert len({id(e._lock) for e in instances}) == 1

        with ThreadPoolExecutor(max_workers=8) as pool:
            vecs = list(pool.map(lambda e: e.embed(["hello"]), instances))
        assert len(vecs) == 8
        assert max_active == 1
    finally:
        emb_mod._MODEL_CACHE.pop(key, None)
        emb_mod._MODEL_INFER_LOCKS.pop(key, None)


def test_user_lock_released_during_slow_adjudication_and_occ_prevents_resurrection(tmp_path):
    started = threading.Event()
    release = threading.Event()

    class BlockingAdjudicateLLM(ScriptedLLM):
        def complete(self, messages, *, purpose: str, **kwargs):
            if purpose == "reconcile":
                started.set()
                assert release.wait(timeout=5.0), "test timed out waiting to release adjudication"
                return json.dumps({
                    "decision": "update",
                    "merged_value": "Prefers oolong tea",
                    "qualifier": "",
                })
            return super().complete(messages, purpose=purpose, **kwargs)

    llm = BlockingAdjudicateLLM()
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'lock.db'}",
        checkpoint_db_path=":memory:",
        llm_provider="mock",
        extraction_mode="sync",
    )
    svc = build_services(cfg, llm=llm, embedder=HashingEmbedder(), in_memory_checkpoints=True)
    try:
        tid = svc.assistant.new_thread("u")
        m0 = svc.engine.record_message("u", tid, "user", "I drink green tea.")
        llm.add("extraction", extraction(
            prop(key="preference.tea", kind="preference", value="Prefers green tea", evidence="drink green tea"),
        ))
        rep0 = svc.engine.process_messages("u", tid, [m0["message_id"]])
        assert len(rep0.committed) == 1
        orig_id = rep0.committed[0]["memory_id"]

        # Turn 2 triggers ADD on occupied slot -> enters adjudicate() on worker thread
        m1 = svc.engine.record_message("u", tid, "user", "Actually I drink oolong tea now.")
        llm.add("extraction", extraction(
            prop(key="preference.tea", kind="preference", value="Prefers oolong tea", evidence="drink oolong tea"),
        ))
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(svc.engine.process_messages, "u", tid, [m1["message_id"]])
            assert started.wait(timeout=3.0)

            # Foreground retrieve + destructive delete must complete promptly without waiting on slow HTTP!
            t_fg = time.perf_counter()
            found = svc.engine.retrieve("u", "tea")
            assert len(found) == 1
            deleted = svc.engine.delete_memories("u", [orig_id])
            fg_elapsed = time.perf_counter() - t_fg
            assert deleted == [orig_id]
            assert fg_elapsed < 0.5, f"foreground ops blocked for {fg_elapsed:.2f}s while adjudicating"

            release.set()
            rep1 = fut.result(timeout=3.0)

        # OCC / write guard must reject stale mutation rather than resurrecting the deleted record
        assert rep1.committed == []
        assert any(
            r["reason"] in (
                "source_before_forget",
                "key_forgotten_after_source",
                "source_forgotten",
                "target_gone",
                "stale_revision",
            )
            for r in rep1.rejected
        ), f"unexpected rejections: {rep1.rejected}"
        assert svc.engine.list_memories("u") == []

        # Concurrent foreground update while adjudicate() sleeps -> worker hits stale_revision safely
        started.clear()
        release.clear()
        mc = svc.engine.record_message("u", tid, "user", "I drink black coffee.")
        llm.add("extraction", extraction(
            prop(key="preference.coffee", kind="preference", value="Prefers black coffee", evidence="drink black coffee"),
        ))
        rep_c0 = svc.engine.process_messages("u", tid, [mc["message_id"]])
        coffee_id = rep_c0.committed[0]["memory_id"]

        mc2 = svc.engine.record_message("u", tid, "user", "Now I drink oolong tea instead of coffee.")
        llm.add("extraction", extraction(
            prop(key="preference.coffee", kind="preference", value="Prefers oolong tea", evidence="oolong tea"),
        ))
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut2 = pool.submit(svc.engine.process_messages, "u", tid, [mc2["message_id"]])
            assert started.wait(timeout=3.0)
            t_fg2 = time.perf_counter()
            updated = svc.repo.update_memory("u", coffee_id, 1, value="Prefers espresso only")
            assert updated.revision == 2
            assert (time.perf_counter() - t_fg2) < 0.5
            release.set()
            rep_c1 = fut2.result(timeout=3.0)
        assert rep_c1.committed == []
        assert any(r["reason"] == "stale_revision" for r in rep_c1.rejected)
        assert svc.repo.get_by_id("u", coffee_id).value == "Prefers espresso only"
    finally:
        svc.close()


def test_eol_deprecation_repairs_to_status_update_preserving_siblings(svc):
    t0 = _say(
        svc,
        "I maintain two internal services: ledger-audit and ledger-sync.",
        prop(key="project.ledger_audit", kind="project",
             value="The user maintains an internal service named ledger-audit",
             applies_when="internal services", evidence="maintain two internal services: ledger-audit"),
        prop(key="project.ledger_sync", kind="project",
             value="The user maintains an internal service named ledger-sync",
             applies_when="internal services", evidence="ledger-sync"),
    )
    # Model proposes INVALIDATE on deprecated ledger-audit (exact Pass 2 failure pattern)
    _say(
        svc,
        "We deprecated ledger-audit yesterday and decommissioned its queue workers.",
        prop(action="invalidate", target="project.ledger_audit", key="project.ledger_audit",
             value="Deprecated ledger-audit", evidence="deprecated ledger-audit yesterday"),
        thread=t0.thread_id,
    )
    by_key = {m.canonical_key: m for m in svc.engine.list_memories("u")}
    assert "project.ledger_sync" in by_key
    assert "ledger-sync" in by_key["project.ledger_sync"].value
    assert "project.ledger_audit" in by_key
    assert "deprecated" in by_key["project.ledger_audit"].value.lower()
    assert by_key["project.ledger_audit"].metadata.get("applies_when") == "internal services"

    # True retraction ("abandoned") still deletes non-EOL retracted entity
    _say(
        svc,
        "I also run a weekend podcast.",
        prop(key="hobby.podcast", kind="project",
             value="The user runs a weekend podcast", evidence="run a weekend podcast"),
        thread=t0.thread_id,
    )
    _say(
        svc,
        "I abandoned the weekend podcast completely.",
        prop(action="invalidate", target="hobby.podcast", key="hobby.podcast",
             value="", evidence="abandoned the weekend podcast"),
        thread=t0.thread_id,
    )
    assert "hobby.podcast" not in {m.canonical_key for m in svc.engine.list_memories("u")}

    # Explicit user forgetting still removes deprecated ledger-audit cleanly
    svc.llm.add("forget_resolve", {"scope": "specific", "targets": ["F1"]})
    _say(svc, "Forget everything about ledger-audit.", thread=t0.thread_id)
    assert "project.ledger_audit" not in {m.canonical_key for m in svc.engine.list_memories("u")}
    assert "project.ledger_sync" in {m.canonical_key for m in svc.engine.list_memories("u")}


def test_compatible_subattributes_and_mutually_exclusive_conditional_siblings(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        # 1. Compatible orthogonal sub-attributes (conductivity vs acidity) must co-exist
        _say(
            svc,
            "For lettuce reservoirs I target 1.4 mS/cm EC and buffer pH to 5.8.",
            prop(key="hydroponics.nutrient.ec", kind="preference",
                 value="The user targets 1.4 mS/cm EC for lettuce reservoirs.",
                 applies_when="mixing leafy greens nutrient reservoirs",
                 evidence="target 1.4 mS/cm EC"),
            prop(key="hydroponics.nutrient.ph", kind="preference",
                 value="The user buffers hydroponic reservoirs to pH 5.8.",
                 applies_when="adjusting reservoir acidity for lettuce",
                 evidence="buffer pH to 5.8"),
        )
        hydro_keys = {
            r.memory.canonical_key
            for r in svc.engine.retrieve(
                "u",
                "Mix a fresh 50-liter nutrient tank for butterhead lettuce seedlings—what target solution conductivity and acidity should I hit?",
            )
        }
        assert {"hydroponics.nutrient.ec", "hydroponics.nutrient.ph"} <= hydro_keys

        # 2. Mutually exclusive conditional alternatives (Pass 2 p2_market exact records): street beats architectural
        _say(
            svc,
            "Use Matrix metering for architectural exteriors and Center-Weighted metering for street candids.",
            prop(key="photography.metering_mode.architectural", kind="preference",
                 value="The user uses Matrix metering when shooting architectural exteriors.",
                 applies_when="shooting architectural exteriors",
                 evidence="Matrix metering for architectural exteriors"),
            prop(key="photography.metering_mode.street", kind="preference",
                 value="The user uses Center-Weighted metering when shooting street candids.",
                 applies_when="shooting street candids",
                 evidence="Center-Weighted metering for street candids"),
        )
        meter_keys = {
            r.memory.canonical_key
            for r in svc.engine.retrieve(
                "u",
                "Which metering setting fits capturing quick unposed portraits in a market?",
            )
        }
        assert "photography.metering_mode.street" in meter_keys
        assert "photography.metering_mode.architectural" not in meter_keys

        # 3. Unfamiliar held-out fermentation domain: orthogonal attributes kept together
        _say(
            svc,
            "I ferment kraut in a 2.5% sea salt brine and hold cellar crocks at 68F.",
            prop(key="fermentation.brine.salinity", kind="preference",
                 value="Uses 2.5% sea salt brine concentration for kraut.",
                 applies_when="mixing cabbage fermentation brine",
                 evidence="2.5% sea salt brine"),
            prop(key="fermentation.brine.temperature", kind="preference",
                 value="Keeps kraut crocks at 68F cellar ambient.",
                 applies_when="fermenting kraut batches in cellar",
                 evidence="hold cellar crocks at 68F"),
        )
        ferm_keys = {
            r.memory.canonical_key
            for r in svc.engine.retrieve(
                "u",
                "Starting a new sauerkraut batch—what salt ratio and ambient temperature do I set?",
            )
        }
        assert {"fermentation.brine.salinity", "fermentation.brine.temperature"} <= ferm_keys
    finally:
        svc.close()


def test_unscoped_own_task_retrieval_and_impersonal_negative_guard(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        _say(
            svc,
            "I own SpokeWorks bicycle workshop, keep hives in Asturias, and soak glass pendants at 1050F in my Paragons kiln.",
            prop(key="business.name", kind="fact",
                 value="The user owns a small bicycle repair workshop called SpokeWorks.",
                 applies_when="", evidence="own SpokeWorks bicycle workshop"),
            prop(key="apiary.hive.location", kind="fact",
                 value="The user keeps honeybee hives in an orchard in Asturias.",
                 applies_when="", evidence="keep hives in Asturias"),
            prop(key="glass.annealer", kind="fact",
                 value="The user runs a Paragons kiln schedule soaking borosilicate marble pendants at 1050F before ramp-down.",
                 applies_when="", evidence="soak glass pendants at 1050F in my Paragons kiln"),
        )
        assert "business.name" in {
            r.memory.canonical_key for r in svc.engine.retrieve(
                "u", "We took a loan for a new wheel-truing stand—can you draft a simple workshop cash-flow sheet?"
            )
        }
        assert "apiary.hive.location" in {
            r.memory.canonical_key for r in svc.engine.retrieve(
                "u", "What blooming wildflowers near where my bees sit support late-season forage?"
            )
        }
        assert "glass.annealer" in {
            r.memory.canonical_key for r in svc.engine.retrieve(
                "u", "How long should thick soda-lime or boro pendants stress-relieve before slow cooling in my studio kiln?"
            )
        }
        # Impersonal trivia & adversarial first-person near-neighbors stay suppressed
        for neg_q in (
            "What historical year did commercial beekeeping adopt Langstroth movable frames?",
            "My neighbor asked where wasp traps go near his patio.",
            "I want to glaze stoneware mugs at Cone 6 in my electric pottery kiln—what vent fan works best?",
            "I bought a new stationary exercise bike for my apartment—which heart rate zone burns fat?",
        ):
            assert svc.engine.retrieve("u", neg_q) == [], f"Unexpected false positive on: {neg_q}"
    finally:
        svc.close()


def test_meta_prefix_normalization_in_scope():
    assert validate_applies_when(
        "discussing bench repair projects", kind="fact", value="Services vintage movements",
    ) == ("bench repair projects", "explicit")
    assert validate_applies_when(
        "when talking about the espresso bar", kind="fact", value="Uses 9 bar pressure",
    ) == ("espresso bar", "explicit")
    _, status = validate_applies_when(
        "discussing Her PIN is 4162", kind="fact", value="Uses notebook",
    )
    assert status.startswith("privacy:")


def test_stale_embedding_model_reembedded_in_propose_and_forgetting(make_services):
    emb = HashingEmbedder()
    svc = make_services(embedder=emb)
    try:
        zero_vec = [0.0] * emb.dim
        # Create MAX_EXISTING_IN_PROMPT + 2 memories with same dim=256 but stale embedding_model tag!
        for i in range(MAX_EXISTING_IN_PROMPT + 1):
            svc.repo.create_memory("u", MemoryCandidate(
                canonical_key=f"note.filler_{i}", value=f"Unrelated pottery glaze note {i}",
                embedding=zero_vec, metadata={"embedding_model": "legacy-encoder-v0"},
            ))
        target = svc.repo.create_memory("u", MemoryCandidate(
            canonical_key="hobby.origami", value="Folds geometric paper cranes",
            embedding=zero_vec, metadata={"embedding_model": "legacy-encoder-v0"},
        ))

        # 1. forgetting._score re-embeds stale-model rows rather than using stale zero vectors
        all_recs = svc.repo.list_memories("u")
        ranked = forget_mod._score(svc.engine, "paper cranes", all_recs)
        assert ranked[0][1].memory_id == target.memory_id
        assert ranked[0][0] > 0.55

        res = svc.assistant.run_turn("u", None, "Forget about folds geometric paper cranes.")
        assert res.status == "ok"
        assert svc.repo.get_by_id("u", target.memory_id) is None

        # 2. engine.propose (> MAX_EXISTING_IN_PROMPT) re-embeds stale vectors safely without crashing
        tid = svc.assistant.new_thread("u")
        m = svc.engine.record_message("u", tid, "user", "Tell me about paper glazes.")
        svc.llm.add("extraction", extraction())
        batch = svc.engine.propose("u", tid, [m["message_id"]])
        assert batch.skipped_reason is None
    finally:
        svc.close()


def test_trusted_uuid_exemption_scope_in_sqlite_scanner(make_services, tmp_path):
    svc = make_services(persistent_checkpoints=True)
    try:
        res = _say(svc, "I restore maps.", prop(key="hobby", value="Restores maps", evidence="restore maps"))
        assert res.status == "ok"
        assert _scan_sqlite_text(tmp_path / "m.db", ["password"]) == []
        assert _scan_sqlite_text(tmp_path / "m.db.ckpt", ["password"]) == []

        # Inject a raw UUID secret directly into memories.value bypassing ingest validation:
        # _scan_sqlite_text must NOT mask arbitrary UUIDs inside memories.value!
        secret_uuid = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        svc.repo.create_memory("u", MemoryCandidate(canonical_key="hobby2", value=f"Backup token {secret_uuid}"))
    finally:
        svc.close()

    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        rows = conn.execute("SELECT memory_id FROM memories WHERE canonical_key='hobby2'").fetchall()
        assert len(rows) == 1
    hits = _scan_sqlite_text(tmp_path / "m.db", [secret_uuid])
    assert any(h.get("table") == "memories" and h.get("column") == "value" for h in hits)


def test_truncated_and_malformed_provider_responses_degrade_safely(tmp_path):
    # structured_call performs at most 1 schema-repair call per invalid output; 503 has 0 transport retries.
    payloads = [
        httpx.Response(200, json={
            "model": "gemini-3.1-flash-lite-001",
            "choices": [{"message": {"content": '{"memories":[{"action":"add","key":"x"'}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12},
        }),
        httpx.Response(200, json={
            "model": "gemini-3.1-flash-lite-001",
            "choices": [{"message": {"content": '{"memories":[{"action":"add","key":"x"'}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 22, "completion_tokens": 12},
        }),
        httpx.Response(200, json={
            "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 2},
        }),
        httpx.Response(200, json={
            "choices": [{"message": {"content": "not valid json"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 22, "completion_tokens": 3},
        }),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(503, json={"error": {"message": "overloaded"}}),
    ]
    calls = 0

    def handler(_):
        nonlocal calls
        resp = payloads[calls]
        calls += 1
        return resp

    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="test-key",
        model="gemini-3.1-flash-lite",
        name="gemini",
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'deg.db'}",
        checkpoint_db_path=":memory:",
        llm_provider="gemini",
        extraction_mode="sync",
    )
    svc = build_services(cfg, llm=llm, embedder=HashingEmbedder(), in_memory_checkpoints=True)
    try:
        tid = svc.assistant.new_thread("u")
        for idx, expected_err in enumerate(["invalid_model_output", "invalid_model_output", "invalid_model_output", "provider_unavailable"]):
            m = svc.engine.record_message("u", tid, "user", f"Sample statement {idx}.")
            rep = svc.engine.process_messages("u", tid, [m["message_id"]])
            assert rep.error == expected_err
            assert rep.committed == []
        assert calls == 7  # 2 per invalid_model_output (1 primary + 1 schema repair) + 1 for 503 (0 transport retries)
        assert llm.usage.snapshot()["resolved_models"] == {"gemini-3.1-flash-lite-001": 2}
        assert svc.engine.list_memories("u") == []
    finally:
        svc.close()
