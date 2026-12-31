"""Signing up, in and out. `DemoWorkspaces` has already worked out who is asking and which workspace is theirs."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr, StringConstraints

from app.accounts import SESSION_DAYS, Account, AccountError, Accounts
from app.api.demo import COOKIE, erase_workspace
from app.service import Services, get_services

router = APIRouter(prefix="/session")

ProfileName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Profiles = Annotated[list[ProfileName], Field(max_length=12)]
Password = Annotated[SecretStr, Field(min_length=1, max_length=200)]


def _accounts(svc: Services = Depends(get_services)) -> Accounts:
    if svc.accounts is None:
        raise HTTPException(404, "This server doesn't use accounts.")
    return svc.accounts


def _me(request: Request, _: Accounts = Depends(_accounts)) -> Account:
    if (account := getattr(request.state, "account", None)) is None:
        raise HTTPException(401, "Sign in first.")
    return account


def _keep(request: Request, response: Response, token: str) -> None:
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").startswith("https")
    response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, secure=secure, samesite="strict", path="/")


def _refused(exc: AccountError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


def _view(account: Optional[Account]) -> Optional[dict[str, Any]]:
    return {"username": account.username, "profiles": account.profiles} if account else None


@router.get("")
def who_am_i(request: Request, response: Response, svc: Services = Depends(get_services)) -> dict:
    account = getattr(request.state, "account", None)
    expired = svc.accounts is not None and account is None and COOKIE in request.cookies
    if expired:
        response.delete_cookie(COOKIE, path="/")
    return {"accounts": svc.accounts is not None, "account": _view(account), "guest": svc.cfg.demo_mode and account is None,
            "expired": expired, "new_visitor": getattr(request.state, "claimed", False)}


class SignIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: Password


class SignUp(SignIn):
    profiles: Profiles = []


@router.post("")
def sign_in(body: SignIn, request: Request, response: Response, accounts: Accounts = Depends(_accounts)) -> dict:
    try:
        token = accounts.sign_in(body.username, body.password.get_secret_value())
    except AccountError as exc:
        raise _refused(exc) from None
    _keep(request, response, token)
    return {"account": _view(accounts.signed_in(token))}


@router.post("/sign-up", status_code=201)
def sign_up(body: SignUp, request: Request, response: Response, accounts: Accounts = Depends(_accounts)) -> dict:
    """The guest's own workspace becomes the account's, with everything already in it."""
    if getattr(request.state, "account", None) is not None:
        raise HTTPException(409, "You're already signed in.")
    try:
        token = accounts.sign_up(body.username, body.password.get_secret_value(), getattr(request.state, "visitor", ""), body.profiles)
    except AccountError as exc:
        raise _refused(exc) from None
    _keep(request, response, token)
    return {"account": _view(accounts.signed_in(token))}


@router.delete("")
def sign_out(request: Request, response: Response, accounts: Accounts = Depends(_accounts)) -> dict:
    accounts.sign_out(request.cookies.get(COOKIE, ""))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


class ProfilesIn(BaseModel):
    profiles: Profiles


@router.put("/profiles")
def save_profiles(body: ProfilesIn, me: Account = Depends(_me), accounts: Accounts = Depends(_accounts)) -> dict:
    """Keep the list of profiles with the account, so every device shows the same ones."""
    accounts.save_profiles(me, body.profiles)
    return {"ok": True}


class NewPassword(BaseModel):
    current: Password
    new: Password


@router.post("/password")
def change_password(body: NewPassword, request: Request, response: Response, me: Account = Depends(_me),
                    accounts: Accounts = Depends(_accounts)) -> dict:
    try:
        token = accounts.change_password(me, body.current.get_secret_value(), body.new.get_secret_value())
    except AccountError as exc:
        raise _refused(exc) from None
    _keep(request, response, token)
    return {"ok": True}


class Goodbye(BaseModel):
    password: Password


@router.post("/close")
def close_account(body: Goodbye, response: Response, me: Account = Depends(_me), accounts: Accounts = Depends(_accounts),
                  svc: Services = Depends(get_services)) -> dict:
    """Delete the account and everything in its workspace."""
    try:
        accounts.close_account(me, body.password.get_secret_value())
    except AccountError as exc:
        raise _refused(exc) from None
    erase_workspace(svc, me.workspace)
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}
