"""Keep other websites away from a Harmony running on someone's own computer.

Harmony has no sign-in there, so a page open in the same browser must not be able to reach it.
Two checks cover that: a request must address the server by a name we expect (this stops
DNS rebinding), and a change must not come from another site (this stops forged requests).
"""

from __future__ import annotations

from ipaddress import ip_address

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

_LOCAL_NAMES = {"localhost", "testserver"}


def _hostname(value: str) -> str:
    if value.startswith("["):
        return value[1:].partition("]")[0]
    return value.rpartition(":")[0] if ":" in value else value


def expected_host(value: str, allowed: set[str]) -> bool:
    name = _hostname(value.strip().lower())
    if name in _LOCAL_NAMES or name in allowed:
        return True
    try:
        ip_address(name)  # a rebinding attack needs a domain name, so plain addresses are safe
        return True
    except ValueError:
        return False


class SameSiteGuard:
    def __init__(self, app, allowed_hosts: str = "") -> None:
        self.app = app
        self.allowed = {h.strip().lower() for h in allowed_hosts.split(",") if h.strip()}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            problem = ""
            if "*" not in self.allowed and not expected_host(headers.get("host", ""), self.allowed):
                problem = "This address isn't allowed. Add its name to ALLOWED_HOSTS to use it."
            elif scope["method"] not in ("GET", "HEAD", "OPTIONS") and headers.get("sec-fetch-site") == "cross-site":
                problem = "Requests from other websites aren't allowed."
            if problem:
                await JSONResponse({"detail": problem}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)
