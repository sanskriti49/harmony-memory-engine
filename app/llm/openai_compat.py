"""OpenAI-compatible chat-completions client (OpenAI, Groq, Ollama, vLLM, ...)."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from app.llm.base import LLMInvalidOutputError, LLMUnavailableError, LLMUsage, ToolTurn
from app.llm.budget import RequestBudget
from app.llm.live import live_text, read_stream

_KEY_SECRET_RX = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|gsk_[0-9A-Za-z_-]{8,}|sk-[0-9A-Za-z_-]{8,}|xai-\w{8,}|csk-\w{8,}|AQ\.[0-9A-Za-z_.-]{8,}|Bearer\s+\S+)")


def _extract_error_obj(resp: httpx.Response) -> dict | None:
    try:
        payload = resp.json()
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            err = payload[0].get("error")
            return err if isinstance(err, dict) else None
        if isinstance(payload, dict):
            err = payload.get("error")
            return err if isinstance(err, dict) else None
    except (ValueError, AttributeError):
        return None
    return None


def _sanitize_error_detail(resp: httpx.Response, err_obj: dict | None) -> str:
    parts: list[str] = []
    if isinstance(err_obj, dict):
        status = err_obj.get("status")
        code = err_obj.get("code")
        msg = err_obj.get("message")
        if status:
            parts.append(str(status))
        elif code is not None:
            parts.append(str(code))
        if msg:
            parts.append(str(msg))
    elif resp.text:
        parts.append(resp.text)
    raw = " - ".join(parts)
    cleaned = _KEY_SECRET_RX.sub("[REDACTED]", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:160]


def _ran_out_thinking(response: httpx.Response) -> bool:
    """The whole allowance went on hidden reasoning, leaving no answer."""
    try:
        choice = response.json()["choices"][0]
        return choice.get("finish_reason") == "length" and not (choice["message"].get("content") or "").strip()
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


def _parse_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Validate tool calls but keep provider extras, which some APIs require echoed back."""
    if not raw:
        return []
    if not isinstance(raw, list) or not all(
        isinstance(call, dict) and isinstance(call.get("function"), dict) and call["function"].get("name")
        for call in raw
    ):
        raise ValueError("malformed tool calls")
    return raw


_REFUSED = re.compile(r"unsupported|not support|unknown|unrecogni[sz]ed|not allowed|not permitted|deprecated|extra inputs|only accepts|only the default|must be|should be|may only|omit")
_REASONS = re.compile(r"(?:gpt-(?:[5-9]|\d\d)|o\d)(?!.*chat)")
_ROOMY = 6  # models that think first need space for it on top of the answer


class OpenAICompatibleProvider:
    generative = True

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        name: str = "openai_compatible",
        max_retry_wait_s: float = 30.0,
        validation_retries: int = 1,
        budget: RequestBudget | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not model:
            raise ValueError("LLM model must be configured (LLM_MODEL).")
        self.name = name
        self.model = model
        self._key = api_key
        self.max_retries = max_retries
        self.max_retry_wait_s = max_retry_wait_s
        self.validation_retries = validation_retries
        self.budget = budget
        self.supports_json_schema = name == "gemini"
        self.usage = LLMUsage()
        self._dropped: dict[str, set[str]] = {}  # settings each model has refused
        self._roomy: set[str] = set()
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
            transport=transport,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        purpose: str,
        json_mode: bool = False,
        max_tokens: int = 800,
        temperature: float = 0.0,
        model: str | None = None,
        response_schema: dict | None = None,
    ) -> str:
        return self._chat(messages, purpose=purpose, json_mode=json_mode, max_tokens=max_tokens,
                          temperature=temperature, model=model, response_schema=response_schema).text

    def tool_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        purpose: str,
        max_tokens: int = 900,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> ToolTurn:
        """One turn in which the model may answer or call tools."""
        return self._chat(messages, purpose=purpose, max_tokens=max_tokens, temperature=temperature,
                          model=model, tools=tools)

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        """Send a request, adjusting it when the model refuses a setting. Budgeted runs are sent exactly as planned."""
        if self.budget is not None:
            return self._client.post("/chat/completions", json=body)
        model, dropped = body["model"], self._dropped.setdefault(body["model"], set())
        for name in dropped:
            self._drop(body, name)
        if model in self._roomy:
            self._make_room(body)
        response = self._send(body)
        for _ in range(4):
            if response.status_code in (400, 422) and (name := self._refused_setting(body, response)):
                dropped.add(name)
                self._drop(body, name)
            elif response.status_code == 200 and model not in self._roomy and _ran_out_thinking(response):
                self._roomy.add(model)
                self._make_room(body)
            else:
                break
            response = self._send(body)
        return response

    def _send(self, body: dict[str, Any]) -> httpx.Response:
        live = live_text()
        if live is None or not body.get("stream"):
            return self._client.post("/chat/completions", json=body)
        with self._client.stream("POST", "/chat/completions", json=body) as response:
            if response.status_code != 200 or "json" in response.headers.get("content-type", ""):
                response.read()
                return response
            return read_stream(response.iter_lines(), live)

    @staticmethod
    def _refused_setting(body: dict[str, Any], response: httpx.Response) -> str:
        said = response.text[:4000].lower()
        if not _REFUSED.search(said):
            return ""
        return next((name for name in ("reasoning_effort", "temperature", "max_completion_tokens", "max_tokens", "response_format", "stream_options", "stream")
                     if name in body and re.search(rf"\b{name}\b", said)), "")

    @staticmethod
    def _drop(body: dict[str, Any], name: str) -> None:
        value = body.pop(name, None)
        if name == "stream":  # OpenAI streams some models only to verified organisations
            body.pop("stream_options", None)
        if value is not None and name.startswith("max_"):
            body["max_tokens" if name == "max_completion_tokens" else "max_completion_tokens"] = value

    @staticmethod
    def _make_room(body: dict[str, Any]) -> None:
        for name in ("max_tokens", "max_completion_tokens"):
            if name in body:
                body[name] = min(8000, body[name] * _ROOMY)

    def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        json_mode: bool = False,
        max_tokens: int,
        temperature: float,
        model: str | None,
        response_schema: dict | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ToolTurn:
        body: dict = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
        }
        cap_name = "max_completion_tokens" if self.name in ("groq", "openai", "xai", "cerebras") else "max_tokens"
        body[cap_name] = max_tokens
        if tools:
            body["tools"] = tools
        if live_text() is not None and self.budget is None and not json_mode and response_schema is None:
            body |= {"stream": True, "stream_options": {"include_usage": True}}
        if response_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": purpose, "strict": True, "schema": response_schema,
            }}
        elif json_mode:
            body["response_format"] = {"type": "json_object"}
            if not any("json" in m["content"].lower() for m in messages):
                body["messages"] = [{"role": "system", "content": "Output a valid JSON object."}, *messages]
        model_l = body["model"].lower()
        if self.name == "groq" and "gpt-oss" in model_l:
            body["reasoning_effort"] = "low"
        if self.name == "groq" and model_l.startswith("qwen/"):
            body["reasoning_effort"] = "none"
        if self.name == "gemini":
            if model_l.startswith(("gemini-3", "gemini-4")):
                body["reasoning_effort"] = "minimal" if "flash-lite" in model_l else "low"
            elif model_l.startswith("gemini-2.5"):
                body["reasoning_effort"] = "none"
        if self.name == "openai" and self.budget is None and _REASONS.match(model_l):
            body["reasoning_effort"] = "low"
        if self.name == "anthropic":  # takes neither a low temperature nor plain JSON mode; the prompt asks for JSON
            body.pop("temperature", None)
            if response_schema is None:
                body.pop("response_format", None)
        error = "provider_unavailable"
        error_detail = ""
        for attempt in range(self.max_retries + 1):
            reserved = (
                self.budget.reserve(body["messages"], max_tokens, response_schema or ({"tools": tools} if tools else None),
                                    model=body["model"])
                if self.budget else None
            )
            self.usage.record_attempt(purpose)
            t0 = time.perf_counter()
            settled = False
            try:
                resp = self._post(body)
            except httpx.TimeoutException:
                error = "timeout"
                if reserved is not None:
                    self.budget.mark_failed(reserved, error)
            except httpx.RequestError as exc:
                error = "connection_error"
                error_detail = type(exc).__name__
                if reserved is not None:
                    self.budget.mark_failed(reserved, error)
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                        usage = data.get("usage") or {}
                        prompt = usage.get("prompt_tokens")
                        completion = usage.get("completion_tokens")
                        total = usage.get("total_tokens")
                        details = usage.get("completion_tokens_details")
                        reasoning = details.get("reasoning_tokens", 0) if isinstance(details, dict) else 0
                        if not isinstance(reasoning, int) or reasoning < 0:
                            reasoning = 0
                        if isinstance(prompt, int) and isinstance(completion, int) and min(prompt, completion) >= 0:
                            if isinstance(total, int) and total > prompt + completion:
                                billed_completion = total - prompt
                                if reasoning == 0:
                                    reasoning = billed_completion - completion
                            else:
                                billed_completion = completion
                            if reserved is not None:
                                self.budget.settle(reserved, prompt, billed_completion, thinking_tokens=reasoning)
                                settled = True
                        else:
                            prompt = billed_completion = 0
                            self.usage.record_unknown_usage(purpose)
                            if reserved is not None:
                                self.budget.mark_unknown_usage(reserved)
                        self.usage.record(
                            purpose,
                            prompt,
                            billed_completion,
                            (time.perf_counter() - t0) * 1000,
                            reasoning=reasoning,
                            resolved_model=str(data.get("model") or ""),
                        )
                        choice = data["choices"][0]
                        content = choice["message"].get("content")
                        calls = _parse_tool_calls(choice["message"].get("tool_calls")) if tools else []
                        # Half a reply is still worth reading. Half a JSON object is not.
                        cut_short = choice.get("finish_reason") == "length" and not calls
                        if not calls and (not isinstance(content, str) or not content.strip()
                                          or choice.get("finish_reason") in ("content_filter", "tool_calls")
                                          or cut_short and (json_mode or response_schema is not None)):
                            raise ValueError("missing or truncated completion")
                        if self.budget and self.budget.stop_reason:
                            raise LLMUnavailableError(self.budget.stop_reason)
                        return ToolTurn(content if isinstance(content, str) else "", calls, truncated=cut_short)
                    except LLMUnavailableError:
                        raise
                    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                        if reserved is not None and not settled:
                            try:
                                self.budget.mark_failed(reserved, "invalid_provider_response")
                            except ValueError:
                                pass
                        self.usage.record_failure(purpose, "invalid_provider_response")
                        raise LLMInvalidOutputError(f"{purpose}: invalid or truncated provider response") from None
                error = f"http_{resp.status_code}"
                err_obj = _extract_error_obj(resp)
                error_detail = _sanitize_error_detail(resp, err_obj)
                if self._key:
                    error_detail = error_detail.replace(self._key, "[REDACTED]")
                if reserved is not None:
                    self.budget.mark_failed(reserved, error)
                if resp.status_code in (400, 422) and json_mode:
                    code = err_obj.get("code") if isinstance(err_obj, dict) else None
                    status = err_obj.get("status") if isinstance(err_obj, dict) else None
                    msg = str(err_obj.get("message") or "").lower() if isinstance(err_obj, dict) else ""
                    if code in ("json_validate_failed", "schema_validation_failed") or (
                        self.name == "gemini"
                        and status == "INVALID_ARGUMENT"
                        and ("schema" in msg or "response_format" in msg or "json" in msg)
                    ):
                        self.usage.record_failure(purpose, "provider_rejected_structured_output", detail=error_detail)
                        raise LLMInvalidOutputError(
                            f"{purpose}: provider rejected structured output"
                            + (f" ({error_detail})" if error_detail else "")
                        )
                if self.budget and resp.status_code in (400, 401, 402, 403, 404, 422):
                    self.budget.stop(error)
                    break
                if resp.status_code == 429 and self.budget:
                    self.budget.stop("provider_quota_or_rate_limit")
                    break
                if resp.status_code == 429:
                    try:
                        wait = float(resp.headers.get("retry-after", "2"))
                    except ValueError:
                        wait = 2.0
                    if not 0 <= wait <= self.max_retry_wait_s or attempt >= self.max_retries:
                        break
                    time.sleep(wait)
                    continue
                if resp.status_code < 500 and resp.status_code not in (408,):
                    break
            if attempt < self.max_retries:
                time.sleep(min(8.0, 1.5 * (2**attempt)))
        self.usage.record_failure(purpose, error, detail=error_detail)
        raise LLMUnavailableError(f"{purpose}: {error}" + (f" ({error_detail})" if error_detail else ""))

    def close(self) -> None:
        self._client.close()
