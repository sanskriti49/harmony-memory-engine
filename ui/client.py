"""HTTP/TestClient wrapper and session-state helpers for the Harmony Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote

import httpx


@dataclass
class UserSessionState:
    """Per-UI session state; cleared cleanly whenever switching users."""

    user_id: str = "alice"
    thread_id: Optional[str] = None
    guest_mode: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_clarification: Optional[dict[str, Any]] = None
    selected_trace_id: Optional[str] = None
    trace_ids: list[str] = field(default_factory=list)
    saving_enabled: bool = True
    connection: str = ""
    conversation_generation: int = 0

    def switch_user(self, new_user_id: str) -> None:
        """Discard previous user's visible messages, pending question, and trace selection."""
        cleaned = new_user_id.strip() or "alice"
        if cleaned == self.user_id:
            return
        self.user_id = cleaned
        self.start_new_thread()

    def switch_connection(self, connection: str) -> None:
        if connection != self.connection:
            self.connection = connection
            self.start_new_thread()

    def start_new_thread(self, new_thread_id: Optional[str] = None) -> None:
        """Start a fresh conversation thread for the current user."""
        self.thread_id = new_thread_id
        self.guest_mode = False
        self.saving_enabled = True
        self.conversation_generation += 1
        self.clear_history()

    def clear_history(self) -> None:
        self.messages.clear()
        self.pending_clarification = None
        self.selected_trace_id = None
        self.trace_ids.clear()


class BackendClient:
    """Thin API client supporting both live HTTP (`httpx.Client`) and `TestClient`."""

    def __init__(self, http_client: Any) -> None:
        self._client = http_client

    @classmethod
    def from_url(cls, base_url: str, timeout: float = 30.0) -> "BackendClient":
        url = httpx.URL(base_url.strip())
        if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Enter an HTTP or HTTPS backend URL without credentials, query, or fragment.")
        return cls(httpx.Client(base_url=url, timeout=timeout))

    def _request(self, method: str, path: str, **kwargs) -> Any:
        resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_config(self) -> dict[str, Any]:
        return self._request("GET", "/config")

    def new_thread(self, user_id: str) -> str:
        return self._request("POST", "/threads", json={"user_id": user_id})["thread_id"]

    def chat(
        self,
        user_id: str,
        thread_id: Optional[str],
        message: str,
        *,
        guest: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id, "message": message, "guest": guest}
        if thread_id:
            payload["thread_id"] = thread_id
        return self._request("POST", "/chat", json=payload)

    def pending_clarification(self, user_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        data = self._request(
            "GET",
            f"/threads/{quote(thread_id, safe='')}/clarification",
            params={"user_id": user_id},
        )
        return data.get("clarification")

    def opt_out_thread(self, user_id: str, thread_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/threads/{quote(thread_id, safe='')}/memory-opt-out",
            json={"user_id": user_id},
        )

    def list_memories(self, user_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/users/{quote(user_id, safe='')}/memories")

    def delete_memory(self, user_id: str, memory_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/users/{quote(user_id, safe='')}/memories/{quote(memory_id, safe='')}")

    def delete_all_memories(self, user_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/users/{quote(user_id, safe='')}/memories")

    def get_trace(self, user_id: str, trace_id: str) -> dict[str, Any]:
        return self._request("GET", f"/users/{quote(user_id, safe='')}/traces/{quote(trace_id, safe='')}")

    def list_jobs(self, user_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/users/{quote(user_id, safe='')}/jobs")

    def flush(self) -> dict[str, Any]:
        return self._request("POST", "/admin/flush")

    def retry_failed(self) -> dict[str, Any]:
        return self._request("POST", "/admin/retry-failed")

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if close_fn is not None:
            close_fn()
