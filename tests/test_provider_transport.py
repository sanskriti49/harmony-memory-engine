import json

import httpx
import pytest

from app.config import Settings
from app.llm.base import LLMInvalidOutputError, LLMUnavailableError, structured_call
from app.llm.budget import RequestBudget
from app.llm.factory import build_llm
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory.extraction import ExtractionResult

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
