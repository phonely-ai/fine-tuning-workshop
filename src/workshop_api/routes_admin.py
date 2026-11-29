"""Admin routes (Bearer ADMIN_TOKEN; the HTML dashboard also takes ?token= or its login cookie) and public routes."""

from __future__ import annotations

import asyncio
import hmac
import os
import shutil
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel

from .adapters import archive_path, file_sha256, stage_upload
from .auth import ADMIN_COOKIE, admin_cookie_path, admin_session_value, is_admin, require_admin
from .db import dumps
from .errors import APIError
from .identity import SHARED_OWNER, validate_adapter_name
from .leaderboard import GROUP_KEYS
from .pages import PREDICTED_PREFIXES, admin_html, admin_login_html, leaderboard_html
from .services import Svc
from .timeutil import now_iso

admin = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
public = APIRouter()


class UserRequest(BaseModel):
    username: str


@admin.post("/users")
async def create_user(req: UserRequest, svc: Svc) -> dict[str, Any]:
    user, token = svc.users.mint(req.username.strip().lower(), svc.settings.max_users)
    return {"user": user.username, "table": user.table, "token": token}


def _register_shared(svc: Any, adapter_id: str, dest: Any, recipe: str, metrics: str = "{}",
                     archive_sha256: str | None = None, parent: str | None = None) -> bool:
    """Record a shared adapter. Returns True when its archive is the one already published (same sha256):
    then the workers keep the copy they hold, and nothing is unloaded or downloaded again. A changed archive
    makes every worker holding the old copy drop it, and the next request loads the new one (a worker still
    downloading the old copy at that moment keeps it, so the RUNBOOK says not to do this during the event).

    ``archive_sha256`` names its weights in the training-cache key of runs that continue from it."""
    old = svc.db.one("SELECT archive_sha256 FROM adapters WHERE id = ?", (adapter_id,))
    unchanged = old is not None and archive_sha256 is not None and old["archive_sha256"] == archive_sha256
    svc.db.run(
        """INSERT OR REPLACE INTO adapters(id, owner, table_no, job_id, recipe, metrics, path, created_at,
                                           archive_sha256, parent)
           VALUES (?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?)""",
        (adapter_id, SHARED_OWNER, recipe, metrics, str(dest), now_iso(), archive_sha256, parent),
    )
    svc.preload_changed()
    if old is not None and not unchanged:
        # Workers holding the old version must drop it; the next request loads the new one.
        for worker in svc.workers.workers.values():
            if adapter_id in worker.loaded_adapters:
                worker.pending_unloads.add(adapter_id)
                worker.loaded_adapters.discard(adapter_id)
    return unchanged


@admin.post("/adapters")
async def upload_shared_adapter(
    adapter: UploadFile, name: Annotated[str, Form()], svc: Svc
) -> dict[str, Any]:
    name = validate_adapter_name(name)
    adapter_id = f"{SHARED_OWNER}/{name}"
    dest = archive_path(svc.settings.adapters_dir, adapter_id)
    staged = await asyncio.to_thread(stage_upload, adapter.file, dest)
    digest = await asyncio.to_thread(file_sha256, staged)
    os.replace(staged, dest)
    unchanged = _register_shared(svc, adapter_id, dest, dumps({"name": name}), archive_sha256=digest)
    return {"id": adapter_id, "unchanged": unchanged}


class PromoteRequest(BaseModel):
    source: str
    name: str


@admin.post("/adapters/promote")
async def promote_adapter(req: PromoteRequest, svc: Svc) -> dict[str, Any]:
    """Publish an adapter someone trained (e.g. an organiser) as ``shared/<name>`` for everyone."""
    name = validate_adapter_name(req.name)
    row = svc.db.one("SELECT recipe, metrics, path, parent FROM adapters WHERE id = ?", (req.source,))
    if row is None or not row["path"] or not os.path.isfile(row["path"]):
        raise APIError(404, "not_found", f"No trained adapter called {req.source!r}.")
    adapter_id = f"{SHARED_OWNER}/{name}"
    dest = archive_path(svc.settings.adapters_dir, adapter_id)
    tmp = f"{dest}.promote-{os.getpid()}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    await asyncio.to_thread(shutil.copyfile, row["path"], tmp)
    digest = await asyncio.to_thread(file_sha256, tmp)
    os.replace(tmp, dest)
    unchanged = _register_shared(svc, adapter_id, dest, row["recipe"] or dumps({"name": name}),
                                 row["metrics"] or "{}", archive_sha256=digest, parent=row.get("parent"))
    return {"id": adapter_id, "source": req.source, "unchanged": unchanged}


@admin.get("/state")
async def state(svc: Svc) -> dict[str, Any]:
    return svc.admin_state()


@admin.post("/room/design-space")
async def post_design_space(request: Request, svc: Svc) -> dict[str, Any]:
    """The design-space summary for the room view (``make_baselines --post-room``; replaces the last one)."""
    try:
        body = await request.json()
    except ValueError:
        raise APIError(400, "invalid_request", "The request body must be JSON.") from None
    if not isinstance(body, dict):
        raise APIError(400, "invalid_request", "The request body must be a JSON object.")
    result = svc.leaderboard.set_design_space(body)
    svc.room_cache.clear()  # the organisers' table shows at once (attendees' posts within ROOM_VIEW_CACHE_S)
    return result


def _set_admin_cookie(response: Response, request: Request, admin_token: str) -> None:
    """The login cookie: scoped to the admin page's own path (never sent to attendee servers on the same
    hub address), HttpOnly, SameSite=Strict, and Secure behind HTTPS."""
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "") == "https"
    response.set_cookie(ADMIN_COOKIE, admin_session_value(admin_token), max_age=12 * 3600,
                        path=admin_cookie_path(request), httponly=True, samesite="strict", secure=secure)


# The dashboard is never shown inside a frame (a page on the same hub address could read it there).
_NO_FRAMES = {"X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'",
              "Cache-Control": "no-store"}


@public.get("/admin", response_class=HTMLResponse, response_model=None)
async def admin_page(request: Request, svc: Svc) -> Response:
    """The dashboard for an admin (Bearer header, login cookie or ?token=); otherwise a login form."""
    if not is_admin(request, svc.settings.admin_token):
        return HTMLResponse(admin_login_html(), status_code=401, headers=_NO_FRAMES)
    if "token" in request.query_params:
        # Swap the token in the URL for the login cookie, so it does not stay in the address bar.
        redirect = RedirectResponse("admin", status_code=303)
        _set_admin_cookie(redirect, request, svc.settings.admin_token)
        return redirect
    return HTMLResponse(admin_html(svc.admin_state()), headers=_NO_FRAMES)


@public.post("/admin/login", response_model=None)
async def admin_login(request: Request, svc: Svc, token: Annotated[str, Form()] = "") -> Response:
    """The login form posts the admin token here; a correct token sets the admin cookie."""
    if not token or not hmac.compare_digest(token.encode(), svc.settings.admin_token.encode()):
        return HTMLResponse(admin_login_html("That token is not right.", action="login"), status_code=401)
    redirect = RedirectResponse("../admin", status_code=303)
    _set_admin_cookie(redirect, request, svc.settings.admin_token)
    return redirect


@public.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}


ROOM_VIEW_CACHE_S = 2.0  # the page refreshes every 5 s; a render of a full room takes tens of ms


@public.get("/leaderboard", response_class=HTMLResponse)
async def leaderboard_page(svc: Svc, by: str = "design") -> HTMLResponse:
    """The room view for the projector. ``?by=design|keep|labels|rules|size`` picks the grouping.

    Anyone with the hub URL may keep it open, so a rendered page is reused for ROOM_VIEW_CACHE_S: the cost
    stays one render per grouping every two seconds however many people watch."""
    by = by if by in GROUP_KEYS else "design"
    now = time.monotonic()
    cached = svc.room_cache.get(by)
    if cached is None or now - cached[0] >= ROOM_VIEW_CACHE_S:
        versus = svc.leaderboard.predicted_vs_actual(svc.predictions.answers(PREDICTED_PREFIXES))
        html = leaderboard_html(svc.leaderboard.summary(by), svc.predictions.all(), versus,
                                fixes=svc.leaderboard.fixes(), design_space=svc.leaderboard.design_space())
        cached = svc.room_cache[by] = (time.monotonic(), html)
    return HTMLResponse(cached[1])
