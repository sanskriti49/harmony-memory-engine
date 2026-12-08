"""OpenAI-compatible chat-completions client (OpenAI, Groq, Ollama, vLLM, ...)."""

from __future__ import annotations

import time

import httpx

from app.llm.base import LLMUnavailableError, LLMUsage


class OpenAICompatibleProvider:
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
    ) -> None:
        if not model:
            raise ValueError("LLM model must be configured (LLM_MODEL).")
        self.name = name
        self.model = model
        self.max_retries = max_retries
        self.max_retry_wait_s = max_retry_wait_s
        self.usage = LLMUsage()
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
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
    ) -> str:
        body: dict = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in body["model"]:
            # Reasoning models: keep hidden reasoning short to bound latency/cost.
            body["reasoning_effort"] = "low"
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:  # timeouts, connection errors
                last = exc
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    self.usage.record(
                        purpose,
                        int(usage.get("prompt_tokens", 0)),
                        int(usage.get("completion_tokens", 0)),
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    content = data["choices"][0]["message"].get("content") or ""
                    return content
                last = LLMUnavailableError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code in (400, 401, 403, 404):
                    break  # not retryable
                if resp.status_code == 429 and attempt < self.max_retries:
                    try:
                        wait = float(resp.headers.get("retry-after", "2"))
                    except ValueError:
                        wait = 2.0
                    if wait > self.max_retry_wait_s:
                        break  # do not block a request for longer than the budget
                    time.sleep(wait + 0.25)
                    continue
            if attempt < self.max_retries:
                time.sleep(min(8.0, 1.5 * (2**attempt)))
        self.usage.record_failure(purpose)
        raise LLMUnavailableError(f"{purpose}: provider call failed: {last}")
