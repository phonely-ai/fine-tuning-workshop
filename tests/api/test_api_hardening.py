"""Hardening: job attempts and stale reports, request size limits and quotas, MAX_USERS, the admin login."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test_helpers import ADMIN, WORKER, ApiHarness, adapter_tar, example, jsonl, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app
from workshop_api.db import SCHEMA, Database


@pytest.fixture
def api(tmp_path: Path) -> Iterator[ApiHarness]:
    settings = make_settings(tmp_path, reaper_interval_s=1000)
    with TestClient(create_app(settings)) as client:
        yield ApiHarness(client)


def kill_worker(api: ApiHarness, worker_id: str) -> None:
    svc = api.svc
    svc.workers.get(worker_id).last_seen -= 1000
    for worker in svc.workers.remove_dead():
        svc.jobs.on_worker_removed(worker)


# ----- attempts -----------------------------------------------------------------------------


def test_each_claim_is_a_new_attempt_and_stale_reports_get_409(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    assert api.claim("w1")["attempt"] == 1
    kill_worker(api, "w1")  # requeued
    api.register("w2")
    assert api.claim("w2")["attempt"] == 2

    old = {"worker_id": "w1", "attempt": 1}
    for resp in (api.progress(job["id"], step=1, **old), api.fail(job["id"], error="boom", **old),
                 api.complete(job["id"], **old)):
        assert resp.status_code == 409 and resp.json()["error"]["code"] == "stale_attempt"
    # Right worker, wrong attempt, and wrong worker, right attempt, are both stale too.
    assert api.progress(job["id"], step=1, worker_id="w2", attempt=1).status_code == 409
    assert api.progress(job["id"], step=1, worker_id="w1", attempt=2).status_code == 409
    current = api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()
    assert current["status"] == "running" and current["worker"] == "w2" and current["error"] is None

    assert api.progress(job["id"], step=2, total_steps=4).json() == {"ok": True, "cancel": False}
    assert api.complete(job["id"]).json() == {"ok": True}


def test_stale_completion_never_touches_the_accepted_archive(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    kill_worker(api, "w1")
    api.register("w2")
    api.claim("w2")
    good = adapter_tar({"which.txt": b"attempt 2"})
    assert api.complete(job["id"], good).status_code == 200
    archive = api.svc.settings.adapters_dir / "07-maria" / "x.tar.gz"
    assert archive.read_bytes() == good
    late = api.complete(job["id"], adapter_tar({"which.txt": b"attempt 1"}), worker_id="w1", attempt=1)
    assert late.status_code == 409
    assert archive.read_bytes() == good
    assert [p.name for p in archive.parent.iterdir()] == ["x.tar.gz"]  # no staged leftovers


def test_completion_refused_after_cancel_leaves_no_files(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    api.c.post(f"/v1/training/jobs/{job['id']}/cancel", headers=h)
    assert api.complete(job["id"]).status_code == 409
    folder = api.svc.settings.adapters_dir / "07-maria"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_reports_without_worker_and_attempt_are_rejected(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    assert api.c.post(f"/worker/jobs/{job['id']}/progress", headers=WORKER, json={"step": 1}).status_code == 400
    assert api.c.post(f"/worker/jobs/{job['id']}/fail", headers=WORKER, json={"error": "x"}).status_code == 400
    resp = api.c.post(f"/worker/jobs/{job['id']}/complete", headers=WORKER,
                      files={"adapter": ("a.tar.gz", adapter_tar(), "application/gzip")}, data={"metrics": "{}"})
    assert resp.status_code == 400


def test_old_database_gets_the_attempt_column(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    old_schema = "\n".join(line for line in SCHEMA.splitlines() if not line.strip().startswith("attempt "))
    conn.executescript(old_schema)
    conn.execute("INSERT INTO jobs(id, name, owner, table_no, status, file_id, recipe, progress, created_at,"
                 " log_tail, updated_at) VALUES ('job-1', 'x', '07-a1', 7, 'queued', 'f', '{}', '{}', 'now', '[]', 0)")
    conn.commit()
    conn.close()
    db = Database(path)
    assert db.one("SELECT attempt FROM jobs WHERE id = 'job-1'") == {"attempt": 0}


# ----- size limits and quota ----------------------------------------------------------------


def test_oversized_json_is_refused_before_parsing(api: ApiHarness) -> None:
    h = api.user("07-maria")
    big = b'{"model": "claude", "messages": [{"role": "user", "content": "' + b"x" * (2 * 1024 * 1024) + b'"}]}'
    resp = api.c.post("/v1/chat/completions", headers={**h, "Content-Type": "application/json"}, content=big)
    assert resp.status_code == 413 and resp.json()["error"]["code"] == "request_too_large"
    assert "2 MB" in resp.json()["error"]["message"]


def test_oversized_body_without_content_length_is_cut_off(api: ApiHarness) -> None:
    h = api.user("07-maria")

    def chunks() -> Iterator[bytes]:
        yield b'{"model": "claude", "messages": [{"role": "user", "content": "'
        for _ in range(3):
            yield b"x" * (1024 * 1024)
        yield b'"}]}'

    resp = api.c.post("/v1/chat/completions", headers={**h, "Content-Type": "application/json"}, content=chunks())
    assert resp.status_code == 413


def test_oversized_upload_is_refused(api: ApiHarness) -> None:
    h = api.user("07-maria")
    resp = api.c.post("/v1/files", headers=h, files={"file": ("d.jsonl", b"{}\n" * (9 * 1024 * 1024))})
    assert resp.status_code == 413 and "25 MB" in resp.json()["error"]["message"]


def test_upload_quota_per_person(api: ApiHarness) -> None:
    h = api.user("07-maria")
    data = jsonl([example(i) for i in range(50)])
    api.svc.settings.upload_quota_bytes = int(len(data) * 2.5)
    api.upload(h, [example(i) for i in range(50)])
    api.upload(h, [example(i) for i in range(50)])
    resp = api.c.post("/v1/files", headers=h, files={"file": ("d.jsonl", data)})
    assert resp.status_code == 413 and resp.json()["error"]["code"] == "upload_quota"
    assert "Reuse an earlier file id" in resp.json()["error"]["message"]
    api.upload(api.user("07-bob"), [example(i) for i in range(50)])  # the quota is per person


def test_adapter_archives_are_not_limited_to_2mb(api: ApiHarness) -> None:
    import os

    blob = adapter_tar({"adapter_model.safetensors": os.urandom(3 * 1024 * 1024)})
    resp = api.c.post("/admin/adapters", headers=ADMIN, data={"name": "big"},
                      files={"adapter": ("a.tar.gz", blob, "application/gzip")})
    assert resp.status_code == 200, resp.text


# ----- MAX_USERS ----------------------------------------------------------------------------


def test_max_users(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path, max_users=2))) as client:
        api = ApiHarness(client)
        api.user("01-ann")
        api.user("01-bob")
        full = api.c.post("/admin/users", headers=ADMIN, json={"username": "01-cyd"})
        assert full.status_code == 403 and full.json()["error"]["message"] == "The event is full."
        assert api.c.post("/admin/users", headers=ADMIN, json={"username": "01-ann"}).status_code == 200


# ----- admin login --------------------------------------------------------------------------


def test_admin_page_shows_login_form_without_credentials(api: ApiHarness) -> None:
    page = api.c.get("/admin")
    assert page.status_code == 401 and "<form method='post' action='admin/login'>" in page.text
    assert "Workers" not in page.text


def test_admin_page_accepts_bearer_header(api: ApiHarness) -> None:
    page = api.c.get("/admin", headers=ADMIN)
    assert page.status_code == 200 and "Workers" in page.text


def test_admin_login_sets_cookie_without_the_token(api: ApiHarness) -> None:
    bad = api.c.post("/admin/login", data={"token": "nope"})
    assert bad.status_code == 401 and "action='login'" in bad.text
    ok = api.c.post("/admin/login", data={"token": "test-admin-token"}, follow_redirects=False)
    assert ok.status_code == 303 and ok.headers["location"] == "../admin"
    cookie = ok.headers["set-cookie"]
    assert "workshop_admin=" in cookie and "HttpOnly" in cookie and "test-admin-token" not in cookie
    assert "Path=/admin;" in cookie  # the admin page's own path, nothing wider
    assert api.c.get("/admin").status_code == 200  # the client now holds the cookie
    api.c.cookies.clear()
    api.c.cookies.set("workshop_admin", "forged")
    assert api.c.get("/admin").status_code == 401


def test_token_in_url_is_swapped_for_cookie(api: ApiHarness) -> None:
    resp = api.c.get("/services/workshop/admin?token=test-admin-token", follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"] == "admin"
    assert "workshop_admin" in resp.cookies


def test_the_admin_cookie_never_reaches_attendee_servers_and_opens_only_the_dashboard(api: ApiHarness) -> None:
    # Behind the hub the page is /services/workshop/admin; attendee servers are /user/<name>/ on the
    # same address. The cookie is scoped to the admin page's path, so the browser never sends it there.
    ok = api.c.post("/services/workshop/admin/login", data={"token": "test-admin-token"}, follow_redirects=False)
    cookie = ok.headers["set-cookie"]
    assert "Path=/services/workshop/admin;" in cookie and "SameSite=strict" in cookie and "HttpOnly" in cookie
    session = ok.cookies["workshop_admin"]
    api.c.cookies.clear()
    api.c.cookies.set("workshop_admin", session)  # as if sent everywhere: the routes themselves must refuse it
    page = api.c.get("/services/workshop/admin")
    assert page.status_code == 200 and "Workers" in page.text
    assert page.headers["x-frame-options"] == "DENY"
    # A script's fetch or a frame on the same address does not get the dashboard with the cookie.
    assert api.c.get("/services/workshop/admin", headers={"Sec-Fetch-Dest": "empty"}).status_code == 401
    assert api.c.get("/services/workshop/admin", headers={"Sec-Fetch-Dest": "iframe"}).status_code == 401
    # Every privileged route needs the bearer token: the cookie (or ?token=) is not enough.
    for method, path, kw in (("post", "/admin/users", {"json": {"username": "00-organiser"}}),
                             ("post", "/admin/room/design-space", {"json": {"designs": []}}),
                             ("post", "/admin/adapters/promote", {"json": {"source": "x", "name": "live"}}),
                             ("get", "/admin/state", {})):
        for prefix in ("", "/services/workshop"):
            resp = getattr(api.c, method)(prefix + path, **kw)
            assert resp.status_code == 401, (method, prefix + path)
        assert getattr(api.c, method)(path + "?token=test-admin-token", **kw).status_code == 401
    assert api.c.post("/admin/users", headers=ADMIN, json={"username": "07-maria"}).status_code == 200


def test_leaderboard_route_requires_metric(api: ApiHarness) -> None:
    h = api.user("07-maria")
    resp = api.c.post("/v1/leaderboard", headers=h, json={"model": "claude", "recipe": "prompt",
                                                          "metrics": {"accuracy": 0.9}})
    assert resp.status_code == 400 and "dollars_per_call" in resp.json()["error"]["message"]
    for value in (1.0, 3.0, 2.0):
        api.c.post("/v1/leaderboard", headers=h, json={"model": "claude", "recipe": "prompt",
                                                       "metrics": {"dollars_per_call": value}})
    rows = api.c.get("/v1/leaderboard", headers=h).json()["data"]
    assert [r["metrics"]["dollars_per_call"] for r in rows] == [3.0, 2.0, 1.0]


# ----- archive uploads: authenticate first, cap the stream, bound what an archive unpacks to ----------


async def _drive(middleware, path: str, headers: list[tuple[bytes, bytes]], body: bytes = b"") -> tuple[int, int]:
    """Run one POST through the middleware; returns (status, body chunks the app read)."""
    reads, sent = [0], {}

    async def receive():
        reads[0] += 1
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(msg):
        if msg["type"] == "http.response.start":
            sent["status"] = msg["status"]

    scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
    await middleware(scope, receive, send)
    return sent.get("status", 0), reads[0]


async def test_archive_uploads_are_authenticated_before_any_byte_is_read(tmp_path: Path) -> None:
    from workshop_api.app import BodyLimitMiddleware

    async def app(scope, receive, send):  # the route: reads the body, answers 200
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    mw = BodyLimitMiddleware(app, make_settings(tmp_path))
    admin = [(b"authorization", b"Bearer test-admin-token")]
    worker = [(b"authorization", b"Bearer test-worker-token")]
    assert await _drive(mw, "/admin/adapters", []) == (401, 0)
    assert await _drive(mw, "/admin/adapters", worker) == (401, 0)  # the worker token is not the admin's
    assert await _drive(mw, "/worker/jobs/job-1/complete", admin) == (401, 0)
    assert await _drive(mw, "/admin/adapters", admin, b"x") == (200, 1)
    assert await _drive(mw, "/worker/jobs/job-1/complete", worker, b"x") == (200, 1)
    # The stream is capped too (here at a few bytes): a body past the cap is cut off with 413.
    mw.limit_for = lambda path: 4
    assert (await _drive(mw, "/admin/adapters", admin, b"x" * 10))[0] == 413


def test_archive_routes_refuse_uploads_without_a_token(api: ApiHarness) -> None:
    resp = api.c.post("/admin/adapters", data={"name": "live"},
                      files={"adapter": ("a.tar.gz", adapter_tar(), "application/gzip")})
    assert resp.status_code == 401 and resp.json()["error"]["code"] == "unauthorized"


def test_archives_are_bounded_while_they_are_read(tmp_path: Path, monkeypatch) -> None:
    import io
    import tarfile

    from workshop_api import adapters
    from workshop_api.errors import APIError

    def archive(n: int, size: int = 1) -> Path:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for i in range(n):
                data = (b"{}" if i == 0 else b"x" * size)
                info = tarfile.TarInfo("adapter_config.json" if i == 0 else f"f{i}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        path = tmp_path / f"a{n}-{size}.tar.gz"
        path.write_bytes(buf.getvalue())
        return path

    adapters.check_archive(archive(3))
    with pytest.raises(APIError, match="more than 256 entries"):
        adapters.check_archive(archive(adapters.MAX_MEMBERS + 1))
    monkeypatch.setattr(adapters, "MAX_EXPANDED_BYTES", 1000)
    with pytest.raises(APIError, match="unpacks to more than"):
        adapters.check_archive(archive(3, size=600))


def test_the_upload_quota_is_checked_and_reserved_in_one_step(api: ApiHarness) -> None:
    from workshop_api.errors import APIError

    files = api.svc.files
    quota = 100
    with files.reserve("07-maria", 60, quota):
        # A second upload of the same person while the first is still being checked.
        with pytest.raises(APIError) as err, files.reserve("07-maria", 60, quota):
            pass
        assert err.value.code == "upload_quota"
        with files.reserve("07-ana", 60, quota):  # other people are not affected
            pass
    with files.reserve("07-maria", 60, quota):  # released once the first upload ended
        pass
