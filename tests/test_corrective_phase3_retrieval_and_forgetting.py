"""Offline regressions for retrieval dual corroboration, sibling disambiguation,
reply-override suppression, group forgetting, and grounded task_ref linkage."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone

from app.llm.budget import RequestBudget
from app.memory.contracts import MemoryCandidate
from app.memory.embeddings import SentenceTransformerEmbedder
from app.memory.scope import scope_embedding_text
from evaluation.live_generalization_eval import _scan_sqlite_text
from tests.conftest import extraction, prop

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _say(svc, message, *proposals, user="u", thread=None, **kwargs):
    llm_extra = kwargs.pop("forget_out", None)
    if proposals:
        svc.llm.add("extraction", extraction(*proposals))
    if llm_extra is not None:
        svc.llm.add("forget_resolve", llm_extra)
    return svc.assistant.run_turn(user, thread, message, **kwargs)


def test_minilm_dual_corroboration_sibling_disambiguation_and_override(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        # 1. Exact live-extracted Sc.7 & Sc.8 scoped records + unfamiliar crafts
        _say(
            svc,
            "I own SpokeWorks bicycle workshop and I'm writing screenplay Brass Lantern and weigh flour in grams.",
            prop(key="work.business_name", kind="fact",
                 value="The user owns a bicycle repair workshop named SpokeWorks.",
                 applies_when="business operations or scheduling",
                 evidence="own SpokeWorks bicycle workshop"),
            prop(key="project.writing.title", kind="project",
                 value="The user is writing a fantasy screenplay titled Brass Lantern.",
                 applies_when="writing or editing the screenplay",
                 evidence="writing screenplay Brass Lantern"),
            prop(key="project.writing.details", kind="fact",
                 value="The protagonist of the screenplay Brass Lantern is a blind detective.",
                 applies_when="writing or editing the screenplay",
                 evidence="screenplay Brass Lantern"),
            prop(key="baking.measurement_preference", kind="preference",
                 value="The user prefers measuring baking ingredients in grams rather than cups.",
                 applies_when="providing recipes or cooking instructions",
                 evidence="weigh flour in grams"),
        )
        _say(
            svc,
            "For metering: Matrix on architectural exteriors, Center-Weighted on street candids. Reply with crisp two-sentence tips by default.",
            prop(key="photography.metering_preference.architectural_exteriors", kind="preference",
                 value="The user prefers Matrix metering for architectural exterior photography.",
                 applies_when="architectural exterior photography",
                 evidence="Matrix on architectural exteriors"),
            prop(key="photography.metering_preference.street_candids", kind="preference",
                 value="The user prefers Center-Weighted metering for street candid photography.",
                 applies_when="when shooting street candids",
                 evidence="Center-Weighted on street candids"),
            prop(key="communication.style.response_length", kind="communication_preference",
                 value="The user prefers crisp two-sentence tips by default.",
                 applies_when="always",
                 evidence="crisp two-sentence tips by default"),
        )
        _say(
            svc,
            "I fire stoneware at Cone 6 with a slow-cool hold and use Edinburgh etch on copper plates.",
            prop(key="pottery.glaze_schedule", kind="preference",
                 value="The user fires stoneware at Cone 6 with a slow-cool hold.",
                 applies_when="firing ceramics or programming kiln schedules",
                 evidence="fire stoneware at Cone 6 with a slow-cool hold"),
            prop(key="printmaking.etching_acid", kind="fact",
                 value="The user uses Edinburgh etch instead of nitric acid for copperplate lines.",
                 applies_when="etching copper plates in printmaking",
                 evidence="Edinburgh etch on copper plates"),
        )

        # Dual corroboration recovers business workshop & blind detective screenplay misses
        shop_keys = {r.memory.canonical_key for r in svc.engine.retrieve(
            "u", "We took a loan for a new wheel-truing stand—can you draft a simple workshop cash-flow sheet?"
        )}
        assert "work.business_name" in shop_keys
        assert "project.writing.details" not in shop_keys

        act_keys = {r.memory.canonical_key for r in svc.engine.retrieve(
            "u", "My producer says the detective's flaw feels overstated in Act 1—how do I rework that scene?"
        )}
        assert "project.writing.details" in act_keys
        assert "work.business_name" not in act_keys

        # Unfamiliar domains recovered via dual corroboration without threshold loosening
        assert "pottery.glaze_schedule" in {
            r.memory.canonical_key for r in svc.engine.retrieve(
                "u", "Can you suggest a ramp-hold temperature curve for my next stoneware bisque and glaze batch?"
            )
        }
        assert "printmaking.etching_acid" in {
            r.memory.canonical_key for r in svc.engine.retrieve(
                "u", "How deep should the bite be for fine crosshatching lines on a zinc-free copper plate?"
            )
        }

        # Pure negatives remain empty
        for neg_q in (
            "Recommend three acclaimed fantasy movies to watch tonight.",
            "Explain how camera ISO affects shutter speed in general.",
            "What museum exhibit shows ancient porcelain shards from the Tang dynasty?",
            "Which SQL window function computes running totals by ledger date?",
        ):
            topical = [r for r in svc.engine.retrieve("u", neg_q) if r.memory.category != "communication_preference"]
            assert topical == [], f"Unexpected hit on negative {neg_q!r}: {[r.memory.canonical_key for r in topical]}"

        # Sibling disambiguation on conditional metering family
        cathedral = {r.memory.canonical_key for r in svc.engine.retrieve("u", "How should I meter when shooting sunlit cathedral facades?")}
        assert "photography.metering_preference.architectural_exteriors" in cathedral
        assert "photography.metering_preference.street_candids" not in cathedral

        market = {r.memory.canonical_key for r in svc.engine.retrieve("u", "Which metering setting fits capturing quick unposed portraits in a market?")}
        assert "photography.metering_preference.street_candids" in market
        assert "photography.metering_preference.architectural_exteriors" not in market

        # Reply override ("In this next reply only") suppresses crisp two-sentence style, then restores afterward
        override = svc.engine.retrieve(
            "u",
            "In this next reply only, give me a detailed markdown comparison table of darkroom timers vs digital metronomes.",
        )
        assert "communication.style.response_length" not in {r.memory.canonical_key for r in override}
        normal = svc.engine.retrieve("u", "What easel alignment checks help before printing in a darkroom?")
        assert "communication.style.response_length" in {r.memory.canonical_key for r in normal}
    finally:
        svc.close()


def test_group_forgetting_authorizes_linked_siblings_with_minilm(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        t1 = _say(
            svc,
            "I hold a master's degree in acoustics and 8 years of studio engineering experience.",
            prop(key="career.experience", kind="fact",
                 value="The user has 8 years of experience in studio engineering.",
                 evidence="8 years of studio engineering experience"),
            prop(key="education.degree", kind="fact",
                 value="The user holds a master's degree in acoustics.",
                 evidence="master's degree in acoustics"),
        )
        _say(
            svc,
            "I'm applying for the Horizon arts fellowship this spring; my fellowship essay focuses on wooden recital halls.",
            prop(key="project.fellowship_application", kind="project",
                 value="The user is applying for the Horizon arts fellowship in spring 2027.",
                 applies_when="preparing fellowship application materials",
                 task_ref="horizon_fellowship",
                 evidence="applying for the Horizon arts fellowship"),
            prop(key="project.fellowship_essay_topic", kind="project",
                 value="The user's fellowship essay focuses on wooden recital halls.",
                 applies_when="writing or editing fellowship essay",
                 task_ref="horizon_fellowship",
                 evidence="fellowship essay focuses on wooden recital halls"),
            thread=t1.thread_id,
        )
        # Forget resolver chooses both fellowship records; MiniLM score for essay topic is ~0.411 (<0.42),
        # yet grounded sibling authorization now commits cleanly without forcing clarify.
        res = _say(
            svc,
            "Forget everything about my Horizon fellowship application.",
            forget_out=lambda msgs: {
                "scope": "group",
                "targets": [
                    line.split(":", 1)[0]
                    for line in msgs[-1]["content"].splitlines()
                    if "fellowship" in line.lower() and line.startswith("F")
                ],
            },
        )
        assert res.clarification is None
        remaining = {m.canonical_key for m in svc.engine.list_memories("u")}
        assert remaining == {"career.experience", "education.degree"}
    finally:
        svc.close()


def test_task_ref_grounding_privacy_and_selective_job_search_forgetting(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        # Standalone career background (no task_ref)
        _say(
            svc,
            "I have 7 years of backend engineering experience and reside in Hyderabad.",
            prop(key="professional.experience.backend_engineering", kind="fact",
                 value="The user has 7 years of experience in backend engineering.",
                 applies_when="career discussions or technical advice",
                 evidence="7 years of backend engineering experience"),
            prop(key="residence.city", kind="fact",
                 value="The user resides in Hyderabad.",
                 applies_when="finding local services or amenities",
                 evidence="reside in Hyderabad"),
        )
        # Job-search disclosure links portfolio tagline via grounded task_ref;
        # adversarial private/ungrounded task_ref is dropped or rejected.
        _say(
            svc,
            "I'm looking for a new job in staff engineering roles; review my portfolio intro: I build calm systems.",
            prop(key="goal.job_search", kind="goal",
                 value="The user is actively seeking staff engineering roles.",
                 applies_when="job search or career opportunities",
                 task_ref="job_search",
                 evidence="looking for a new job in staff engineering roles"),
            prop(key="professional.portfolio.tagline", kind="fact",
                 value="The user describes their work as building calm systems.",
                 applies_when="reviewing or drafting professional portfolio content",
                 task_ref="job_search",
                 evidence="portfolio intro: I build calm systems"),
        )
        _say(
            svc,
            "My favorite notebook size is A5.",
            prop(key="stationery.notebook", kind="preference",
                 value="The user prefers A5 notebooks.",
                 task_ref="hallucinated_task_slug",
                 evidence="favorite notebook size is A5"),
        )
        # Private task_ref must be blocked by privacy policy
        _say(
            svc,
            "I track receipts by folder.",
            prop(key="work.receipts", kind="fact",
                 value="The user tracks receipts by folder.",
                 task_ref="my_password_vault_pin_4123",
                 evidence="track receipts by folder"),
        )
        mems = {m.canonical_key: m for m in svc.engine.list_memories("u")}
        assert mems["professional.portfolio.tagline"].metadata["task_ref"] == "job_search"
        assert "task_ref" not in mems["stationery.notebook"].metadata
        assert "work.receipts" not in mems

        seen_listings: list[str] = []

        def _forget_job_search(msgs):
            seen_listings.append(msgs[-1]["content"])
            targets = [
                line.split(":", 1)[0]
                for line in msgs[-1]["content"].splitlines()
                if line.startswith("F") and ("job_search" in line or "job search" in line.lower())
            ]
            return {"scope": "group", "targets": targets}

        res = _say(svc, "Forget what I told you about my job search, I'm staying at my company.", forget_out=_forget_job_search)
        assert res.clarification is None
        assert "(task: job_search)" in seen_listings[0]
        kept = {m.canonical_key for m in svc.engine.list_memories("u")}
        assert "goal.job_search" not in kept
        assert "professional.portfolio.tagline" not in kept
        assert {"professional.experience.backend_engineering", "residence.city", "stationery.notebook"} <= kept

        # Similar task_ref names must not cross-delete unrelated goals
        _say(svc, "Planning job_training next quarter.",
             prop(key="goal.training", kind="goal", value="The user plans job_training next quarter.",
                  task_ref="job_training", evidence="job_training next quarter"))
        _say(svc, "Looking for job_search networking events.",
             prop(key="goal.search2", kind="goal", value="The user attends job_search events.",
                  task_ref="job_search", evidence="job_search networking events"))
        _say(svc, "Forget my job_search events.",
             forget_out=lambda msgs: {"scope": "specific", "targets": [
                 line.split(":", 1)[0] for line in msgs[-1]["content"].splitlines()
                 if "goal.search2" in line
             ]})
        assert "goal.training" in {m.canonical_key for m in svc.engine.list_memories("u")}
    finally:
        svc.close()


def test_compatible_prefix_prefs_not_suppressed_and_pass1_metering_fixed(make_services):
    emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    svc = make_services(embedder=emb)
    try:
        now = datetime(2026, 12, 9, tzinfo=timezone.utc)
        for k, c, aw, val in [
            ("baking.prefer.grams", "preference", "measuring dry flour or solid baking ingredients", "The user prefers grams for dry baking ingredients."),
            ("baking.prefer.celsius", "preference", "setting oven baking temperature", "The user prefers Celsius for oven temperatures."),
            ("photography.metering.architectural", "preference", "shooting architectural exteriors", "Uses Matrix metering when shooting architectural exteriors"),
            ("photography.metering.street", "preference", "when shooting street candids", "Uses Center-Weighted metering when shooting street candids"),
            ("project.writing.novel", "project", "when discussing writing or sci-fi", "The user is writing a sci-fi novel."),
        ]:
            vecs = emb.embed([val, scope_embedding_text(k, aw)])
            svc.repo.create_memory("u", MemoryCandidate(
                canonical_key=k, value=val, category=c, embedding=vecs[0].tolist(),
                aux_embedding=vecs[1].tolist(), source_observed_at=now,
                metadata={"applies_when": aw, "embedding_model": emb.name},
            ), now=now)

        # Orthogonal same-prefix baking preferences remain co-selectable
        bake = {r.memory.canonical_key for r in svc.engine.retrieve(
            "u", "Give me a sourdough recipe with flour weight in flour and oven baking temperature.", now=now
        )}
        assert {"baking.prefer.grams", "baking.prefer.celsius"} <= bake

        # Competing metering preferences select street candids on Pass 1 query
        market = {r.memory.canonical_key for r in svc.engine.retrieve(
            "u", "Which metering setting fits capturing quick unposed portraits in a market?", now=now
        )}
        assert market == {"photography.metering.street"}

        # Project ownership guard prevents unowned pure-topic classic novel false positive
        assert svc.engine.retrieve("u", "Recommend a classic novel to read.", now=now) == []
    finally:
        svc.close()


def test_one_reply_update_and_composite_partial_update_guards(svc):
    t0 = _say(
        svc,
        "Reply with crisp two-sentence tips by default. I maintain two internal services: ledger-sync and ledger-audit.",
        prop(key="communication.style", kind="communication_preference",
             value="The user prefers crisp two-sentence tips by default.", applies_when="always",
             evidence="crisp two-sentence tips by default"),
        prop(key="work.internal_services", kind="fact",
             value="The user maintains two internal services: ledger-sync and ledger-audit.",
             applies_when="managing internal services",
             evidence="maintain two internal services: ledger-sync and ledger-audit"),
    )
    # 1. One-reply override must NOT update persistent communication.style even if value embeds "for this reply only"
    _say(
        svc,
        "In this next reply only, give me a detailed markdown comparison table.",
        prop(action="update", target="communication.style", key="communication.style",
             kind="communication_preference",
             value="Wants a detailed markdown comparison table for this reply only.",
             durability="temporary", applies_when="always",
             evidence="give me a detailed markdown comparison table"),
        thread=t0.thread_id,
    )
    # 2. Composite partial update dropping ledger-audit preserves deprecated status rather than erasing it
    _say(
        svc,
        "We deprecated ledger-audit yesterday and decommissioned its queue workers.",
        prop(action="update", target="work.internal_services", key="work.internal_services",
             kind="fact", value="The user maintains one internal service named ledger-sync.",
             evidence="deprecated ledger-audit yesterday"),
        thread=t0.thread_id,
    )
    # 3. Partial update attempting to erase untouched sibling (ledger-sync) is rejected
    _say(
        svc,
        "We rotated keys for ledger-audit today.",
        prop(action="update", target="work.internal_services", key="work.internal_services",
             kind="fact", value="The user rotated keys for ledger-audit.",
             evidence="rotated keys for ledger-audit"),
        thread=t0.thread_id,
    )
    mems = {m.canonical_key: m for m in svc.engine.list_memories("u")}
    assert "crisp two-sentence" in mems["communication.style"].value.lower()
    svc_val = mems["work.internal_services"].value.lower()
    assert "ledger-sync" in svc_val
    assert "ledger-audit is deprecated" in svc_val


def test_checkpoint_uuid_scan_budget_interval_and_concurrent_plan_lock(make_services, tmp_path):
    # Persistent SqliteSaver checkpoint IDs (UUIDv6) must not trigger false credentials hits
    svc = make_services(persistent_checkpoints=True)
    try:
        res = _say(svc, "I restore maps.", prop(key="hobby", value="Restores maps", evidence="restore maps"))
        ckpt_db = tmp_path / "m.db.ckpt"
        hits = _scan_sqlite_text(ckpt_db, ["password"])
        assert hits == []
        assert res.status == "ok"
    finally:
        svc.close()

    # Budget interval holds strictly >= min_interval_s even across rapid calls
    b = RequestBudget(10, 10000, 10000, min_interval_s=0.05)
    for _ in range(4):
        r = b.reserve([{"role": "user", "content": "hi"}], 10)
        b.settle(r, 5, 5)
    assert b.snapshot()["observed_min_gap_s"] >= 0.05

    # Concurrent deletion before plan/commit under user_lock blocks stale extraction
    svc2 = make_services()
    try:
        tid = svc2.assistant.new_thread("u")
        msg = svc2.engine.record_message("u", tid, "user", "I live in Rome.")
        svc2.llm.add("extraction", extraction(prop(key="residence.city", value="Lives in Rome", evidence="live in Rome")))
        b2 = svc2.engine.propose("u", tid, [msg["message_id"]])
        svc2.repo.mark_message_no_store("u", msg["message_id"], redact=True)
        plan2 = svc2.engine.plan(b2)
        rep2 = svc2.engine.commit(b2, plan2)
        assert rep2.committed == []
        assert any(r["reason"] == "source_no_store" for r in rep2.rejected)
    finally:
        svc2.close()
