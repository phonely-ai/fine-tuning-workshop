"""Bearer-token authentication for the three kinds of caller: users, workers and admins."""

from __future__ import annotations

import hashlib
import hmac
from typing import Annotated

from fastapi import Depends, Request

from .errors import APIError
from .identity import User
from .services import Svc


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def _bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


async def current_user(request: Request, svc: Svc) -> User:
    """The attendee calling, from their user token."""
    user = svc.users.by_token(_bearer(request))
    if user is None:
        raise APIError(
            401,
            "unauthorized",
            "Your workshop token is missing or not recognised. Restart your server from the hub "
            "(File > Hub Control Panel) or ask an organiser.",
        )
    request.state.user = user.username
    return user


async def require_worker(request: Request, svc: Svc) -> None:
    """Only GPU workers (WORKER_TOKEN)."""
    if not _same(_bearer(request), svc.settings.worker_token):
        raise APIError(401, "unauthorized", "Worker token missing or wrong.")


ADMIN_COOKIE = "workshop_admin"


def admin_session_value(admin_token: str) -> str:
    """The admin cookie's value: derived from ADMIN_TOKEN, so the token itself is never stored in a cookie."""
    return hmac.new(admin_token.encode(), b"workshop-admin-session-v1", hashlib.sha256).hexdigest()


def admin_cookie_path(request: Request) -> str:
    """The admin page's own path as the browser sees it: ``/services/workshop/admin`` behind the hub,
    ``/admin`` on the API's own port. The login cookie is scoped to it, so a browser never sends it to
    attendee servers (``/user/<name>/`` on the same hub address)."""
    return f"{request.scope.get('workshop_prefix', '')}/admin"


def has_admin_bearer(request: Request, admin_token: str) -> bool:
    """True if the request carries ADMIN_TOKEN as a Bearer header."""
    token = _bearer(request)
    return bool(token) and _same(token, admin_token)


def is_admin(request: Request, admin_token: str) -> bool:
    """For the admin HTML page only: the admin token (Bearer header or ?token=), or the login cookie
    when the browser is loading the page itself (not a script's fetch or a frame: Sec-Fetch-Dest is
    "document" or absent)."""
    token = _bearer(request) or request.query_params.get("token", "")
    if token and _same(token, admin_token):
        return True
    cookie = request.cookies.get(ADMIN_COOKIE, "")
    if request.headers.get("sec-fetch-dest", "document") != "document":
        return False
    return bool(cookie) and _same(cookie, admin_session_value(admin_token))


async def require_admin(request: Request, svc: Svc) -> None:
    """Only organisers and the hub: ADMIN_TOKEN as a Bearer header. Every /admin/... route (minting
    tokens, shared adapters, the room's design space, the state) needs it; the login cookie only opens
    the HTML dashboard."""
    if not has_admin_bearer(request, svc.settings.admin_token):
        raise APIError(401, "unauthorized", "Admin token missing or wrong (send it as 'Authorization: Bearer ...').")


CurrentUser = Annotated[User, Depends(current_user)]
