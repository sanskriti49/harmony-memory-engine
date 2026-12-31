"""Start Harmony with `python -m app` and open it in a browser."""

from __future__ import annotations

import argparse
import getpass
import threading
import urllib.request
import webbrowser

import uvicorn

from app.config import settings


def _open_when_ready(url: str) -> None:
    for _ in range(600):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1):
                break
        except OSError:
            threading.Event().wait(0.5)
    webbrowser.open(url)


def _reset_password(username: str) -> None:
    from app.accounts import AccountError, Accounts
    from app.storage.sqlite_repo import open_repository
    repo = open_repository(settings)
    try:
        Accounts(repo).reset_password(username, getpass.getpass("New password: "))
    except AccountError as exc:
        raise SystemExit(str(exc)) from None
    finally:
        repo.close()
    print("Password changed. They'll need to sign in again on every device.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app", description="Run Harmony.")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    parser.add_argument("--reset-password", metavar="USERNAME", help="give an account a new password, then exit")
    args = parser.parse_args()
    if args.reset_password:
        return _reset_password(args.reset_password)
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{args.port}"
    print(f"Starting Harmony at {url} (the first start downloads a small language model, about 90 MB)")
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info" if settings.debug else "warning")


if __name__ == "__main__":
    main()
