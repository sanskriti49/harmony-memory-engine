import json

import httpx
import pytest

from app.config import Settings
from app.llm.base import LLMInvalidOutputError, LLMUnavailableError, strict_json_schema, structured_call
from app.llm.budget import RequestBudget
from app.llm.factory import build_llm
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory.extraction import ExtractionResult
from scripts.smoke_gemini import run_gemini_smoke

PROMPT = [{"role": "user", "content": "Return an empty memories list as JSON."}]


@pytest.mark.parametrize(("provider", "model", "path", "cap"), [
    ("groq", "openai/gpt-oss-20b", "/openai/v1/chat/completions", "max_completion_tokens"),
    ("groq", "qwen/qwen3.8-27b", "/openai/v1/chat/completions", "max_completion_tokens"),
    ("gemini", "gemini-3.1-flash-lite", "/v1beta/openai/chat/completions", "max_tokens"),
    ("gemini", "gemini-3.8-flash", "/v1beta/openai/chat/completions", "max_tokens"),
    ("ollama", "qwen3:4b", "/v1/chat/completions", "max_tokens"),
    ("openai_compatible", "example", "/v1/chat/completions", "max_tokens"),
])
def test_provider_contract_without_network(provider, model, path, cap):
    def handler(req):
        body = json.loads(req.content)
        assert req.url.path == path
        assert body["model"] == model
        assert body[cap] == 100
        if model == "gemini-3.8-flash":
            assert body["reasoning_effort"] == "low"
        assert body["response_format"]["type"] == ("json_schema" if provider == "gemini" else "json_object")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 6},
        })

    llm = OpenAICompatibleProvider(base_url=f"https://provider.invalid{path.removesuffix('/chat/completions')}",
                                   api_key="not-a-real-key", model=model, name=provider,
                                   transport=httpx.MockTransport(handler))
    try:
        assert structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=100).memories == []
        assert llm.usage.snapshot()["prompt_tokens"]["extraction"] == 30
    finally:
        llm.close()


def test_quota_stops_all_subsequent_attempts():
    budget = RequestBudget(3, 3000, 500)
    llm = OpenAICompatibleProvider(base_url="https://provider.invalid/v1", api_key="", model="example", budget=budget,
                                   transport=httpx.MockTransport(lambda _: httpx.Response(429)))
    try:
        for _ in range(2):
            with pytest.raises(LLMUnavailableError):
                llm.complete(PROMPT, purpose="extraction", max_tokens=100)
        assert budget.attempts == 1
        assert budget.stop_reason == "provider_quota_or_rate_limit"
    finally:
        llm.close()


def test_validation_retry_counts_against_budget_and_invalid_payload_is_sanitized():
    def handler(_):
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"unknown_key":"PRIVATE"}'}}]})

    llm = OpenAICompatibleProvider(base_url="https://example.invalid/v1", api_key="", model="m",
                                   budget=RequestBudget(2, 1000, 250), transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMInvalidOutputError) as err:
            structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=100)
        assert "PRIVATE" not in str(err.value)
        assert llm.budget.attempts == 2
        assert llm.budget.output_tokens == 200
        with pytest.raises(LLMUnavailableError, match="request_budget"):
            llm.complete(PROMPT, purpose="response", max_tokens=50)
    finally:
        llm.close()


def test_budget_refuses_before_transmission():
    llm = OpenAICompatibleProvider(base_url="https://example.invalid/v1", api_key="", model="m",
                                   budget=RequestBudget(2, 16, 250),
                                   transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP attempt")))
    try:
        with pytest.raises(LLMUnavailableError, match="input_token_budget"):
            llm.complete(PROMPT, purpose="response", max_tokens=50)
        assert llm.budget.attempts == 0
    finally:
        llm.close()


def test_real_inference_has_explicit_opt_in():
    with pytest.raises(ValueError, match="Inference is disabled"):
        build_llm(Settings(llm_provider="ollama", llm_model="qwen3:4b", llm_allow_inference=False))


def test_json_request_adds_explicit_instruction_and_evaluation_stops_on_bad_request():
    def handler(req):
        body = json.loads(req.content)
        assert body["response_format"]["type"] == "json_object"
        assert any("json" in message["content"].lower() for message in body["messages"])
        return httpx.Response(400, json={"error": {"message": "do not log this payload"}})

    budget = RequestBudget(3, 2000, 1000)
    llm = OpenAICompatibleProvider(base_url="https://example.invalid/v1", api_key="", model="m", name="groq",
                                   budget=budget, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMUnavailableError, match="http_400"):
            llm.complete([{"role": "user", "content": "List any memories."}],
                         purpose="extraction", json_mode=True, max_tokens=100)
        assert budget.stop_reason == "http_400"
        assert budget.attempts == 1
    finally:
        llm.close()


def test_gemini_schema_sanitization_and_thinking_effort():
    schema = strict_json_schema(ExtractionResult)
    assert "$defs" not in schema
    item_schema = schema["properties"]["memories"]["items"]
    assert item_schema["type"] == "object"
    assert item_schema["additionalProperties"] is False
    assert set(item_schema["required"]) == set(item_schema["properties"].keys())
    assert "default" not in item_schema["properties"]["key"]

    observed: list[dict] = []

    def handler(req):
        body = json.loads(req.content)
        observed.append(body)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        })

    for model, expected_effort in [
        ("gemini-3.5-flash-lite", "minimal"),
        ("gemini-2.5-flash-lite", "none"),
    ]:
        llm = OpenAICompatibleProvider(
            base_url="https://provider.invalid/v1beta/openai",
            api_key="test-key",
            model=model,
            name="gemini",
            transport=httpx.MockTransport(handler),
        )
        try:
            assert structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200).memories == []
        finally:
            llm.close()

    assert observed[0]["reasoning_effort"] == "minimal"
    assert observed[0]["response_format"]["json_schema"]["strict"] is True
    assert observed[1]["reasoning_effort"] == "none"


def test_gemini_thinking_token_accounting_excludes_or_includes_completion():
    responses = [
        {
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 15,
                "total_tokens": 160,
                "completion_tokens_details": {"reasoning_tokens": 45},
            },
        },
        {
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 55,
                "total_tokens": 155,
                "completion_tokens_details": {"reasoning_tokens": 40},
            },
        },
    ]

    def handler(_):
        return httpx.Response(200, json=responses.pop(0))

    budget = RequestBudget(5, 5000, 1000)
    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        name="gemini",
        budget=budget,
        transport=httpx.MockTransport(handler),
    )
    try:
        structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200)
        structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200)
        snap = llm.usage.snapshot()
        assert snap["completion_tokens"]["extraction"] == 60 + 55
        assert snap["reasoning_tokens"]["extraction"] == 45 + 40
        assert budget.output_tokens == 115
    finally:
        llm.close()


def test_gemini_list_error_payload_and_length_truncation():
    def err_handler(_):
        return httpx.Response(400, json=[{
            "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Invalid JSON schema field"}
        }])

    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        name="gemini",
        validation_retries=0,
        transport=httpx.MockTransport(err_handler),
    )
    try:
        with pytest.raises(LLMInvalidOutputError):
            structured_call(llm, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200)
        assert llm.usage.snapshot()["errors"]["provider_rejected_structured_output"] == 1
    finally:
        llm.close()

    def trunc_handler(_):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"memories":['}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 200},
        })

    llm2 = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        name="gemini",
        validation_retries=0,
        transport=httpx.MockTransport(trunc_handler),
    )
    try:
        with pytest.raises(LLMInvalidOutputError):
            structured_call(llm2, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200)
    finally:
        llm2.close()


def test_gemini_config_reads_gemini_api_key_and_smoke_pipeline_mocked():
    cfg = Settings(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_allow_inference=True,
        llm_api_key="leftover-other-provider-key",
        gemini_api_key="fake-gemini-key",
    )
    built = build_llm(cfg)
    assert built.name == "gemini"
    assert built.model == "gemini-3.5-flash-lite"
    assert built._client.headers["authorization"] == "Bearer fake-gemini-key"
    built.close()

    replies = [
        {
            "memories": [
                {
                    "action": "add",
                    "target": None,
                    "key": "residence.city",
                    "value": "Lives in Bengaluru",
                    "kind": "fact",
                    "durability": "persistent",
                    "valid_until": None,
                    "applies_when": "local recommendations, weather, travel",
                    "sensitive": [],
                    "evidence": "I live in Bengaluru",
                    "reason": "home city",
                },
                {
                    "action": "add",
                    "target": None,
                    "key": "preference.units.distance",
                    "value": "Prefers kilometres for running distances",
                    "kind": "preference",
                    "durability": "persistent",
                    "valid_until": None,
                    "applies_when": "running and distance measurements",
                    "sensitive": [],
                    "evidence": "prefer kilometres for running distances",
                    "reason": "distance units",
                },
            ]
        },
        {
            "memories": [
                {
                    "action": "update",
                    "target": "E1",
                    "key": "residence.city",
                    "value": "Lives in Pune",
                    "kind": "fact",
                    "durability": "persistent",
                    "valid_until": None,
                    "applies_when": "local recommendations, weather, travel",
                    "sensitive": [],
                    "evidence": "I moved to Pune",
                    "reason": "city updated",
                }
            ]
        },
    ]

    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == "gemini-3.5-flash-lite"
        assert body["reasoning_effort"] == "minimal"
        reply = replies.pop(0)
        if reply["memories"][0]["action"] == "update":
            import re

            user_prompt = body["messages"][-1]["content"]
            match = re.search(r"(E\d+)\s+\[residence\.city\]", user_prompt)
            assert match is not None
            reply["memories"][0]["target"] = match.group(1)
        payload = json.dumps(reply)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": payload}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 950,
                "completion_tokens": 110,
                "total_tokens": 1090,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        })

    smoke_budget = RequestBudget(2, 8000, 2500)
    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="fake-gemini-key",
        model="gemini-3.5-flash-lite",
        name="gemini",
        max_retries=0,
        validation_retries=0,
        budget=smoke_budget,
        transport=httpx.MockTransport(handler),
    )
    res = run_gemini_smoke(model="gemini-3.5-flash-lite", llm=llm)
    mems = {m["key"]: m for m in res["step2_memories"]}
    assert mems["residence.city"]["value"] == "Lives in Pune"
    assert mems["residence.city"]["revision"] == 2
    assert mems["preference.units.distance"]["value"] == "Prefers kilometres for running distances"
    assert res["usage"]["calls"]["extraction"] == 2
    assert res["usage"]["reasoning_tokens"]["extraction"] == 60
    assert smoke_budget.snapshot()["settled_calls"] == 2
    assert smoke_budget.snapshot()["unsettled_calls"] == 0
    assert smoke_budget.snapshot()["actual_input_tokens"] == 1900
    assert smoke_budget.snapshot()["actual_output_tokens"] == 280


def test_sanitized_error_detail_and_unknown_vs_reserved_usage():
    def err_503(_):
        return httpx.Response(503, json={
            "error": {"code": 503, "status": "UNAVAILABLE", "message": "Overloaded Bearer secret-tok"}
        })

    budget = RequestBudget(3, 5000, 1000)
    llm = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="AIzaFakeKey1234567890",
        model="gemini-3.5-flash-lite",
        name="gemini",
        max_retries=0,
        budget=budget,
        transport=httpx.MockTransport(err_503),
    )
    try:
        with pytest.raises(LLMUnavailableError) as exc:
            llm.complete(PROMPT, purpose="extraction", max_tokens=200)
        assert "UNAVAILABLE" in str(exc.value)
        assert "secret-tok" not in str(exc.value)
        snap_u = llm.usage.snapshot()
        snap_b = budget.snapshot()
        assert "UNAVAILABLE" in snap_u["last_error_detail"]
        assert snap_b["settled_calls"] == 0
        assert snap_b["unsettled_calls"] == 1
        assert snap_b["reserved_input_tokens"] > 0
        assert snap_b["actual_input_tokens"] == 0
    finally:
        llm.close()

    def missing_usage(_):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"memories":[]}'}, "finish_reason": "stop"}],
        })

    b2 = RequestBudget(2, 5000, 1000)
    llm2 = OpenAICompatibleProvider(
        base_url="https://provider.invalid/v1beta/openai",
        api_key="AIzaFakeKey1234567890",
        model="gemini-3.5-flash-lite",
        name="gemini",
        budget=b2,
        transport=httpx.MockTransport(missing_usage),
    )
    try:
        structured_call(llm2, PROMPT, ExtractionResult, purpose="extraction", max_tokens=200)
        assert llm2.usage.snapshot()["unknown_usage_calls"]["extraction"] == 1
        assert b2.snapshot()["unknown_usage_calls"] == 1
        assert b2.snapshot()["unsettled_calls"] == 1
    finally:
        llm2.close()
