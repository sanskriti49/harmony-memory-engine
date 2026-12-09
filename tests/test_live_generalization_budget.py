"""Offline tests verifying live Gemini ceiling enforcement and thinking-token accounting."""

from __future__ import annotations

import json
import httpx
import pytest

from app.llm.base import LLMUnavailableError, structured_call
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory.extraction import ExtractionResult
from evaluation.live_generalization_eval import CostGuardedBudget, PLAN_PATH, _stage_token_summary

PROMPT = [{"role": "system", "content": "json"}, {"role": "user", "content": "hi"}]


def test_frozen_live_plan_ceilings_match_requirements():
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    lim = plan["limits"]
    assert lim["max_requests"] == 44
    assert lim["max_input_tokens"] == 55000
    assert lim["max_output_tokens"] == 12000
    assert lim["max_cost_usd"] == 0.0465
    assert lim["min_interval_s"] >= 5.0
    assert lim["retries"] == 0
    assert lim["validation_retries"] == 0


def test_cost_guarded_budget_stops_before_exceeding_remaining_caps():
    b = CostGuardedBudget(max_requests=44, max_input_tokens=55000, max_output_tokens=12000,
                          max_cost_usd=0.0465, min_interval_s=0.0)
    # Simulate nearly exhausted output cap (remaining 300 < 900 max_tokens).
    r1 = b.reserve(PROMPT, max_tokens=11700)
    b.settle(r1, 500, 11700)
    with pytest.raises(LLMUnavailableError, match="output_token_budget|cost_budget"):
        b.reserve(PROMPT, max_tokens=900)
    assert b.attempts == 1
    assert b.stop_reason in ("output_token_budget", "cost_budget")

    # Separate cost cap check: even if tokens fit individually, cost > $0.0465 stops safely.
    b2 = CostGuardedBudget(max_requests=44, max_input_tokens=55000, max_output_tokens=12000,
                           max_cost_usd=0.0100, min_interval_s=0.0)
    with pytest.raises(LLMUnavailableError, match="cost_budget"):
        b2.reserve(PROMPT, max_tokens=5000)
    assert b2.attempts == 0


def test_cost_guarded_budget_settles_gemini_thinking_tokens_and_stages():
    payloads = [
        {
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 600,
                "completion_tokens": 80,
                "total_tokens": 730,
                "completion_tokens_details": {"reasoning_tokens": 50},
            },
        },
        {
            "choices": [{"message": {"content": "Reply ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 400,
                "completion_tokens": 120,
                "total_tokens": 520,
                "completion_tokens_details": {"reasoning_tokens": 40},
            },
        },
    ]

    def handler(_):
        return httpx.Response(200, json=payloads.pop(0))

    budget = CostGuardedBudget(max_requests=44, max_input_tokens=55000, max_output_tokens=12000,
                               max_cost_usd=0.0465, min_interval_s=0.0)
    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        name="gemini",
        max_retries=0,
        validation_retries=0,
        budget=budget,
        transport=httpx.MockTransport(handler),
    )
    try:
        structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=500)
        llm.complete(PROMPT, purpose="response", max_tokens=400)
        summary = _stage_token_summary(llm.usage.snapshot(), 0.30, 2.50)
        assert summary["by_stage"]["extraction"]["input_tokens"] == 600
        assert summary["by_stage"]["extraction"]["output_tokens_including_thinking"] == 130
        assert summary["by_stage"]["extraction"]["thinking_tokens"] == 50
        assert summary["by_stage"]["response"]["thinking_tokens"] == 40
        assert summary["totals"]["output_tokens_including_thinking"] == 250
        assert budget.snapshot()["settled_calls"] == 2
        assert budget.snapshot()["actual_input_tokens"] == 1000
        assert budget.snapshot()["actual_output_tokens"] == 250
    finally:
        llm.close()


def test_runner_halts_cleanly_on_provider_error_and_marks_incomplete(monkeypatch):
    from evaluation import live_generalization_eval as runner

    calls = 0

    def handler(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520},
            })
        return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})

    orig_build = runner.build_services

    def fake_build(cfg, **kwargs):
        budget = kwargs["budget"]
        budget.min_interval_s = 0.0
        llm = OpenAICompatibleProvider(
            base_url="https://provider.invalid/v1beta/openai",
            api_key="AIzaFakeKey1234567890",
            model=cfg.llm_model,
            name="gemini",
            max_retries=cfg.llm_max_retries,
            validation_retries=cfg.llm_validation_retries,
            budget=budget,
            transport=httpx.MockTransport(handler),
        )
        return orig_build(cfg, llm=llm, in_memory_checkpoints=False)

    monkeypatch.setattr(runner, "build_services", fake_build)
    report = runner.run_live_evaluation(authorize_inference=True)
    assert calls == 2
    assert report["budget"]["attempts"] == 2
    assert any(s["incomplete"] and not s["passed"] for s in report["scenarios"])
    assert not any(s["incomplete"] and s["passed"] for s in report["scenarios"])


def test_runner_full_plan_dry_run_exercises_all_stages_without_errors(monkeypatch):
    from evaluation import live_generalization_eval as runner

    def handler(req):
        body = json.loads(req.content)
        fmt = body.get("response_format", {}).get("type", "")
        user_txt = body["messages"][-1]["content"]
        if fmt == "json_schema" and "SpokeWorks" in user_txt and "9am to 6pm" in user_txt:
            content = json.dumps({"memories": [
                {"action": "add", "target": None, "key": "profession.workshop",
                 "value": "Owns a bicycle repair workshop called SpokeWorks open 9am to 6pm Wednesday to Sunday.",
                 "kind": "fact", "durability": "persistent", "valid_until": None,
                 "applies_when": "budgeting, equipment, and operations for the bicycle workshop",
                 "sensitive": [], "evidence": "bicycle repair workshop called SpokeWorks"},
            ]})
        elif fmt == "json_schema":
            name = body["response_format"]["json_schema"]["name"]
            if name == "forget_resolve":
                content = '{"scope":"specific","targets":["F1"]}'
            else:
                content = '{"memories":[]}'
        else:
            content = "| Option | Timer |\n|---|---|\n| Mechanical | Analog |\n"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 40,
                "total_tokens": 560,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        })

    orig_build = runner.build_services

    def fake_build(cfg, **kwargs):
        if "budget" not in kwargs or kwargs["budget"] is None:
            return orig_build(cfg, **kwargs)
        budget = kwargs["budget"]
        budget.min_interval_s = 0.0
        llm = OpenAICompatibleProvider(
            base_url="https://provider.invalid/v1beta/openai",
            api_key="AIzaFakeKey1234567890",
            model=cfg.llm_model,
            name="gemini",
            max_retries=cfg.llm_max_retries,
            validation_retries=cfg.llm_validation_retries,
            budget=budget,
            transport=httpx.MockTransport(handler),
        )
        return orig_build(cfg, llm=llm, in_memory_checkpoints=False)

    monkeypatch.setattr(runner, "build_services", fake_build)
    report = runner.run_live_evaluation(authorize_inference=True)
    assert len(report["scenarios"]) == 9
    assert not any(s["incomplete"] for s in report["scenarios"])
    assert report["budget"]["attempts"] <= 44
    assert report["token_summary"]["totals"]["thinking_tokens"] > 0
    bw = next(s for s in report["scenarios"] if s["id"] == "fresh_business_writing_and_reversals")
    assert len(bw["counterfactual_unscoped"]) == 3


def test_adversarial_exact_id_reservation_accounting_and_timeout_isolation(monkeypatch):
    from app.llm.budget import RequestBudget
    from evaluation import live_generalization_eval as runner

    b = RequestBudget(
        max_requests=44,
        max_input_tokens=55000,
        max_output_tokens=12000,
        max_cost_usd=0.0465,
        min_interval_s=0.0,
        input_rate_per_1m=0.10,
        output_rate_per_1m=0.40,
    )
    # 1. Identical (estimated_in, reserved_out) reservations at different model prices + out-of-order settlement
    b.set_active_pricing(0.10, 0.40)  # model A (cheaper)
    r_cheap = b.reserve(PROMPT, max_tokens=1200, model="gemini-2.5-flash-lite")
    b.set_active_pricing(1.50, 7.50)  # model B (more expensive)
    r_expensive = b.reserve(PROMPT, max_tokens=1200, model="gemini-3.6-flash")
    assert r_cheap.reservation_id != r_expensive.reservation_id
    assert (r_cheap.estimated_input_tokens, r_cheap.reserved_output_tokens) == (
        r_expensive.estimated_input_tokens, r_expensive.reserved_output_tokens
    )

    # Mark cheaper reservation failed (timeout/404): its conservative exposure MUST stay reserved!
    b.mark_failed(r_cheap, "http_404")
    # Settle expensive reservation SECOND: must settle at $1.50/$7.50, NOT consume $0.10/$0.40 entry!
    b.settle(r_expensive, prompt=400, completion=200, thinking_tokens=50)

    # Duplicate settlement attempt raises loudly and never double-counts
    with pytest.raises(ValueError, match="already finalized"):
        b.settle(r_expensive, prompt=400, completion=200)

    snap = b.snapshot()
    expected_settled = 400 * 1.50 / 1e6 + 200 * 7.50 / 1e6
    expected_unsettled = r_cheap.estimated_input_tokens * 0.10 / 1e6 + 1200 * 0.40 / 1e6
    assert snap["settled_calls"] == 1
    assert snap["unsettled_calls"] == 1
    assert snap["failed_calls"] == 1
    assert snap["actual_thinking_tokens"] == 50
    assert snap["settled_list_price_cost_usd"] == pytest.approx(expected_settled, abs=1e-6)
    assert snap["unsettled_cost_exposure_usd"] == pytest.approx(expected_unsettled, abs=1e-6)
    assert snap["total_accounted_exposure_usd"] == pytest.approx(expected_settled + expected_unsettled, abs=1e-6)
    assert snap["confirmed_billing_usd"] is None

    # 2. Out-of-order settlement between two live models + unknown_usage holding exposure
    r_a = b.reserve(PROMPT, max_tokens=500, model="gemini-3.1-flash-lite", input_rate_per_1m=0.25, output_rate_per_1m=1.50)
    r_b = b.reserve(PROMPT, max_tokens=500, model="gemini-3.6-flash", input_rate_per_1m=1.50, output_rate_per_1m=7.50)
    r_unk = b.reserve(PROMPT, max_tokens=500, model="gemini-3.1-flash-lite", input_rate_per_1m=0.25, output_rate_per_1m=1.50)
    b.mark_unknown_usage(r_unk)
    b.settle(r_b, prompt=100, completion=50)
    b.settle(r_a, prompt=100, completion=50)
    snap2 = b.snapshot()
    assert snap2["unknown_usage_calls"] == 1
    assert {r["state"] for r in snap2["reservations"]} == {"failed", "settled", "unknown_usage"}

    # 3. Verify evaluation runner uses ~60s timeout cleanly while production Settings default stays 30s
    from app.config import Settings
    assert Settings(llm_provider="mock").llm_timeout_s == 30.0
    captured_cfgs = []
    orig_build = runner.build_services

    def spy_build(cfg, **kwargs):
        captured_cfgs.append(cfg)
        if not kwargs.get("budget"):
            return orig_build(cfg, **kwargs)
        kwargs["budget"].min_interval_s = 0.0
        llm = OpenAICompatibleProvider(
            base_url="https://x.invalid/v1", api_key="k", model=cfg.llm_model, name="gemini",
            max_retries=cfg.llm_max_retries, validation_retries=cfg.llm_validation_retries,
            budget=kwargs["budget"],
            transport=httpx.MockTransport(lambda _: httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})),
        )
        return orig_build(cfg, llm=llm, in_memory_checkpoints=False)

    monkeypatch.setattr(runner, "build_services", spy_build)
    runner.run_live_evaluation(authorize_inference=True, model="gemini-3.1-flash-lite", timeout_s=60.0)
    assert captured_cfgs[0].llm_timeout_s == 60.0
    assert captured_cfgs[0].llm_max_retries == 0
    assert captured_cfgs[0].llm_validation_retries == 0
