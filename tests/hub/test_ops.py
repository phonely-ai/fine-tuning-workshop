"""The on-hub operator commands (status, smoke, export, prepare, release) against a fake API."""

import io
import json
import os
import sqlite3
import tarfile
from pathlib import Path

import httpx

from workshop_hub import ops
from workshop_hub.settings import HubSettings

NOTEBOOK_MODELS = ["shared/live", "shared/e10-r-s2", "shared/e10-rh-s2"]


def fake_api(train_status="succeeded", healthy=True, models=tuple(NOTEBOOK_MODELS), uploads=None, status=None):
    """``status``: a function returning the body of each GET /v1/status in turn (one healthy worker otherwise)."""
    jobs = {}
    uploads = {} if uploads is None else uploads

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True})
        if path == "/admin/adapters":
            assert request.headers["authorization"] == "Bearer admin"
            body = request.read()
            name = body.split(b'name="name"\r\n\r\n', 1)[1].split(b"\r\n", 1)[0].decode()
            unchanged = name in uploads  # the same checked archive again
            uploads[name] = body  # a second upload of the same name replaces the first, as the API does
            return httpx.Response(200, json={"id": f"shared/{name}", "unchanged": unchanged})
        if path == "/v1/models":
            ids = ["base", "claude", *models, *[f"shared/{n}" for n in uploads]]
            return httpx.Response(200, json={"data": [{"id": m} for m in dict.fromkeys(ids)]})
        if path == "/admin/users":
            assert request.headers["authorization"] == "Bearer admin"
            return httpx.Response(200, json={"user": "x", "table": 0, "token": "usertok"})
        assert request.headers.get("authorization") in ("Bearer usertok", None) or path == "/leaderboard"
        if path == "/v1/status" and status is not None:
            body = status()
            return body if isinstance(body, httpx.Response) else httpx.Response(200, json=body)
        if path == "/v1/status":
            return httpx.Response(
                200,
                json={
                    "workers": [{"id": "w1", "gpu": "L40S", "healthy": healthy, "state": "idle",
                                 "loaded_adapters": ["shared/live"], "inflight": 0}],
                    "preload_adapters": ["shared/live"],
                    "queue_length": 0, "running_jobs": 0, "base_model": "Qwen", "claude": {"available": True},
                },
            )
        if path == "/v1/files":
            return httpx.Response(200, json={"id": "file-1"})
        if path == "/v1/training/jobs":
            jobs["job-1"] = json.loads(request.content)
            return httpx.Response(200, json={"id": "job-1", "status": "queued"})
        if path == "/v1/training/jobs/job-1":
            return httpx.Response(200, json={"id": "job-1", "status": train_status, "adapter": "99-smoke/smoke1"})
        if path == "/v1/chat/completions":
            model = json.loads(request.content)["model"]
            return httpx.Response(200, json={"choices": [{"message": {"content": f"OK from {model}"}}]})
        if path == "/v1/leaderboard":
            return httpx.Response(200, json={"data": []})
        if path == "/leaderboard":
            return httpx.Response(200, text="<html>board</html>")
        return httpx.Response(404)

    return httpx.MockTransport(handler), jobs


def test_smoke_all_pass(capsys):
    transport, jobs = fake_api()
    fails = ops.cmd_smoke(HubSettings(admin_token="admin"), poll_s=0, transport=transport)
    out = capsys.readouterr().out
    assert fails == 0, out
    for step in ("api", "user", "workers", "upload", "train-submit", "train", "chat-base", "chat-adapter", "chat-claude",
                 "notebook-models"):
        assert f"PASS {step}:" in out
    assert jobs["job-1"]["recipe"]["max_steps"] == 5


def test_smoke_reports_failures(capsys):
    transport, _ = fake_api(train_status="failed", healthy=False)
    fails = ops.cmd_smoke(HubSettings(admin_token="admin"), poll_s=0, transport=transport)
    out = capsys.readouterr().out
    assert fails == 3  # workers, train, chat-adapter
    assert "FAIL workers" in out and "FAIL train:" in out and "FAIL chat-adapter" in out
    # Before prepare the notebooks' organiser adapters are missing, and smoke says so.
    transport, _ = fake_api(models=())
    assert ops.cmd_smoke(HubSettings(admin_token="admin"), quick=True, poll_s=0, transport=transport) == 1
    assert "FAIL notebook-models: missing shared/live, shared/e10-r-s2, shared/e10-rh-s2" in capsys.readouterr().out


def test_status_prints_pool(capsys):
    transport, _ = fake_api()
    assert ops.cmd_status(HubSettings(admin_token="admin"), transport=transport) == 0
    out = capsys.readouterr().out
    assert "workers: 1 registered, 1 healthy" in out and "claude: available" in out


def make_api_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE users (username TEXT, table_no INT, name TEXT, token TEXT, created_at TEXT);
        CREATE TABLE claude_cache (key TEXT, response TEXT, created_at TEXT);
        CREATE TABLE leaderboard (id INTEGER, user TEXT, table_no INT, name TEXT, model TEXT, recipe TEXT,
                                  metrics TEXT, notes TEXT, created_at TEXT);
        CREATE TABLE jobs (id TEXT, name TEXT, owner TEXT, table_no INT, status TEXT, file_id TEXT, recipe TEXT,
                           progress TEXT, log_tail TEXT, adapter TEXT, created_at TEXT);
        CREATE TABLE adapters (id TEXT, owner TEXT, table_no INT, job_id TEXT, recipe TEXT, metrics TEXT,
                               path TEXT, created_at TEXT);
        CREATE TABLE claude_usage (user TEXT, requests INT, cache_hits INT, input_tokens INT,
                                   output_tokens INT, errors INT);
        INSERT INTO users VALUES ('07-maria', 7, 'maria', 'SECRET-USER-TOKEN', 't');
        INSERT INTO claude_cache VALUES ('k', 'CACHED-RESPONSE', 't');
        INSERT INTO leaderboard VALUES (1, '07-maria', 7, 'maria', '07-maria/h', 'hindsight', '{"dollars_per_call": 3.5}', '', 't');
        INSERT INTO jobs VALUES ('job-1', 'h', '07-maria', 7, 'succeeded', 'file-1', '{}', '{}', '[]', '07-maria/h', 't');
        INSERT INTO adapters VALUES ('07-maria/h', '07-maria', 7, 'job-1', '{}', '{}', '/x', 't');
        INSERT INTO claude_usage VALUES ('07-maria', 10, 2, 1000, 200, 0), ('08-li', 5, 0, 500, 100, 1);
        """)


def test_export_writes_results_not_secrets(tmp_path):
    data = tmp_path / "data"
    (data / "adapters" / "07-maria").mkdir(parents=True)
    (data / "adapters" / "07-maria" / "h.tar.gz").write_text("adapter-bytes")
    (data / "hub-users.json").write_text('{"07-maria": {"hash": "PASSWORD-HASH"}}')
    make_api_db(data / "workshop.db")
    transport, _ = fake_api()
    ops.cmd_export(HubSettings(admin_token="admin", state_dir=str(data)), str(tmp_path / "out"), transport=transport)
    archive = tmp_path / "out" / "export.tar.gz"
    assert oct(archive.stat().st_mode)[-3:] == "600"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        blob = b"".join(tar.extractfile(m).read() for m in tar.getmembers() if m.isfile())
    for name in ("leaderboard.json", "jobs.json", "adapters.json", "claude_usage.json", "leaderboard.html",
                 "adapters/07-maria/h.tar.gz"):
        assert f"export/{name}" in names, name
    assert not any(n.endswith((".db", ".sqlite")) or "hub-users" in n for n in names)
    for secret in (b"SECRET-USER-TOKEN", b"CACHED-RESPONSE", b"PASSWORD-HASH", b"log_tail"):
        assert secret not in blob
    with tarfile.open(archive) as tar:
        usage = json.load(tar.extractfile("export/claude_usage.json"))
        board = json.load(tar.extractfile("export/leaderboard.json"))
    assert usage["totals"]["requests"] == 15 and usage["totals"]["input_tokens"] == 1500
    assert board[0]["metrics"] == {"dollars_per_call": 3.5}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["export.tar.gz"]  # temp dir removed


def test_status_expect_names_missing_instances(capsys):
    transport, _ = fake_api()
    settings = HubSettings(admin_token="admin")
    assert ops.cmd_status(settings, expect=1, instances=["w1"], transport=transport) == 0
    assert ops.cmd_status(settings, expect=2, instances=["w1", "i-0late"], transport=transport) == 1
    out = capsys.readouterr().out
    assert "not registered yet: i-0late" in out and "1 healthy of 2 wanted" in out
    transport, _ = fake_api(healthy=False)
    assert ops.cmd_status(settings, expect=1, instances=["w1"], transport=transport) == 1


def test_reset_password(tmp_path, monkeypatch, capsys):
    from workshop_hub.auth import PasswordStore, hash_password

    users = tmp_path / "u.json"
    PasswordStore(str(users)).set_if_absent("07-maria", hash_password("x"))
    monkeypatch.setenv("HUB_USERS_FILE", str(users))
    assert ops.main(["reset-password", "07-maria"]) == 0
    assert ops.main(["reset-password", "07-maria"]) == 1


def _archives(tmp_path, names=("e10-r-s2", "e10-rh-s2")):
    """Small adapter archives and the manifest entries that name them, with their true sha256."""
    folder = tmp_path / "archives"
    folder.mkdir()
    entries = []
    for i, name in enumerate(names):
        path = folder / f"{name}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            data = json.dumps({"r": 16, "marker": name}).encode()
            info = tarfile.TarInfo("adapter_config.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        entries.append({"name": name, "file": path.name, "required": i < 2, "sha256": ops.file_sha256(path)})
    return folder, entries


def test_the_shipped_manifest_names_the_notebooks_adapters_with_a_sha256_each():
    entries = ops.event_adapters()
    required = [e["name"] for e in entries if e["required"]]
    assert required == ["e10-r-s2", "e10-rh-s2"] and all(len(e["sha256"]) == 64 for e in entries)
    models = json.loads((Path(__file__).resolve().parents[2] / "content/data/cached/models.json").read_text())
    assert {models["baseline"]["adapter"], models["fix"]["adapter"]} == {f"shared/{n}" for n in required}


def test_prepare_publishes_the_adapters_from_checked_archives_trains_live_and_checks_the_models(tmp_path, capsys,
                                                                                                monkeypatch):
    folder, entries = _archives(tmp_path)
    monkeypatch.setattr(ops, "event_adapters", lambda *a, **k: entries)
    uploads, calls = {}, []
    transport, _ = fake_api(models=("shared/live",), uploads=uploads)
    content = tmp_path / "content" / "v1"
    (content / "data").mkdir(parents=True)
    settings = HubSettings(admin_token="admin", content_dir=str(content), api_url="http://api", event_id="ev1")

    def run(cmd, env):
        calls.append((cmd, env))
        return 0

    assert ops.cmd_prepare(settings, str(folder), run=run, transport=transport) == 0
    assert sorted(uploads) == ["e10-r-s2", "e10-rh-s2"]
    assert [c[c.index("-m") + 1] for c, _ in calls] == ["bankdesk.make_shared_adapters"] and calls[0][0][-1] == "--live"
    assert calls[0][1]["BANKDESK_DATA"] == str(content / "data") and calls[0][1]["WORKSHOP_EVENT_ID"] == "ev1"
    out = capsys.readouterr().out
    assert "Step 1 of 4: publish the organisers' adapters" in out and "Step 3 of 4" in out
    assert "PASS shared/e10-r-s2: answers" in out and "Step 4 of 4: wait until every healthy GPU" in out
    assert "PASS preloads: all 1 healthy workers hold shared/live" in out and "Done." in out
    assert "keep their copy" not in out
    # Run again: each shared adapter is republished from the same archive, which the GPUs already hold.
    before = dict(uploads)
    assert ops.cmd_prepare(settings, str(folder), run=run, transport=transport) == 0
    assert set(uploads) == set(before)
    assert "checked; the archive already published, so the GPUs keep their copy" in capsys.readouterr().out


def test_prepare_refuses_an_archive_whose_sha256_does_not_match_and_publishes_nothing(tmp_path, capsys, monkeypatch):
    folder, entries = _archives(tmp_path)
    entries[1] = {**entries[1], "sha256": "0" * 64}
    monkeypatch.setattr(ops, "event_adapters", lambda *a, **k: entries)
    uploads, calls = {}, []
    transport, _ = fake_api(uploads=uploads)
    settings = HubSettings(admin_token="admin", api_url="http://api")
    rc = ops.cmd_prepare(settings, str(folder), run=lambda cmd, env: calls.append(cmd) or 0, transport=transport)
    assert rc == 1 and uploads == {} and calls == []  # checked before anything is published or trained
    assert "refused, and nothing was published" in capsys.readouterr().out
    # A missing required archive stops too; a missing optional one is skipped and said.
    (folder / "e10-rh-s2.tar.gz").unlink()
    entries[1] = {**entries[1], "required": False}
    assert ops.cmd_prepare(settings, str(folder), run=lambda cmd, env: 0, transport=transport) == 0
    assert "skipped shared/e10-rh-s2" in capsys.readouterr().out and list(uploads) == ["e10-r-s2"]
    entries[0] = {**entries[0], "file": "nowhere.tar.gz"}
    assert ops.cmd_prepare(settings, str(folder), run=lambda cmd, env: 0, transport=transport) == 1


def test_prepare_copies_the_archives_from_the_bucket(tmp_path, monkeypatch):
    folder, entries = _archives(tmp_path)
    monkeypatch.setattr(ops, "event_adapters", lambda *a, **k: entries)
    copied = []

    def run(cmd, env):
        if cmd[:3] == ["aws", "s3", "cp"]:
            copied.append(cmd[-2])
            Path(cmd[-1]).write_bytes((folder / Path(cmd[-2]).name).read_bytes())
        return 0

    transport, _ = fake_api()
    settings = HubSettings(admin_token="admin", api_url="http://api", adapters_source="s3://ev-bucket/adapters/")
    assert ops.cmd_prepare(settings, run=run, transport=transport) == 0
    assert copied == ["s3://ev-bucket/adapters/e10-r-s2.tar.gz", "s3://ev-bucket/adapters/e10-rh-s2.tar.gz"]


def test_prepare_command_line_takes_the_adapters_source_and_the_preload_timeout(monkeypatch):
    seen = {}
    monkeypatch.setattr(ops, "cmd_prepare", lambda settings, adapters, **kw: seen.update(adapters=adapters, **kw) or 0)
    monkeypatch.setenv("ADMIN_TOKEN", "admin")
    ops.main(["prepare", "--adapters", "s3://b/adapters/"])
    assert seen == {"adapters": "s3://b/adapters/", "preload_timeout_s": 600}  # ten minutes unless said
    ops.main(["prepare", "--preload-timeout", "900"])
    assert seen == {"adapters": "", "preload_timeout_s": 900}


PRELOADS = ["shared/live", "shared/e10-r-s2", "shared/e10-rh-s2"]


def _pool(*workers, preload=tuple(PRELOADS)):
    """A /v1/status body: each worker is (id, healthy, the adapters it reports loaded)."""
    return {"workers": [{"id": wid, "healthy": ok, "loaded_adapters": list(held)} for wid, ok, held in workers],
            "preload_adapters": list(preload)}


def _statuses(*bodies):
    """GET /v1/status answers each body in turn, then the last one again; counts the polls."""
    polls = []

    def status():
        polls.append(1)
        return bodies[min(len(polls), len(bodies)) - 1]

    return status, polls


def test_prepare_waits_until_every_healthy_worker_holds_the_preloaded_adapters(capsys):
    status, polls = _statuses(
        _pool(("w1", True, PRELOADS), ("w2", True, []), ("w3", False, [])),
        httpx.Response(503),  # a hiccup on the way is waited out
        _pool(("w1", True, PRELOADS), ("w2", True, ["shared/live"]), ("w3", False, [])),
        _pool(("w1", True, PRELOADS), ("w2", True, PRELOADS), ("w3", False, [])),  # w3 is not healthy: not waited for
    )
    transport, _ = fake_api(status=status)
    api = ops.Api("http://api", "admin", transport)
    assert ops.wait_for_preloads(api, "usertok", timeout_s=60, poll_s=0) == 0
    out = capsys.readouterr().out
    assert len(polls) == 4
    assert "1 of 2 healthy workers still miss a preloaded adapter: w2 (shared/live, shared/e10-r-s2, shared/e10-rh-s2)" \
        in out
    assert "PASS preloads: all 2 healthy workers hold shared/live, shared/e10-r-s2, shared/e10-rh-s2" in out


def test_prepare_fails_after_the_preload_timeout_and_names_each_worker_still_missing_one(tmp_path, capsys,
                                                                                        monkeypatch):
    folder, entries = _archives(tmp_path)
    monkeypatch.setattr(ops, "event_adapters", lambda *a, **k: entries)
    status, _ = _statuses(_pool(("w1", True, PRELOADS), ("w2", True, ["shared/live"]), ("w4", True, [])))
    transport, _ = fake_api(status=status)
    settings = HubSettings(admin_token="admin", api_url="http://api")
    rc = ops.cmd_prepare(settings, str(folder), run=lambda cmd, env: 0, transport=transport, preload_timeout_s=0,
                         poll_s=0)
    out = capsys.readouterr().out
    assert rc == 1 and "Done." not in out
    assert "FAIL preloads: after 0 s, 2 of 3 healthy workers still miss a preloaded adapter." in out
    assert "  w2 lacks shared/e10-r-s2, shared/e10-rh-s2\n  w4 lacks shared/live, shared/e10-r-s2" in out
    # No healthy worker at all is not ready either; an API without the list is a clear FAIL.
    api = ops.Api("http://api", "admin", fake_api(status=lambda: _pool(("w1", False, PRELOADS)))[0])
    assert ops.wait_for_preloads(api, "usertok", timeout_s=0, poll_s=0) == 1
    assert "FAIL preloads: after 0 s, no healthy worker yet." in capsys.readouterr().out
    api = ops.Api("http://api", "admin", fake_api(status=lambda: {"workers": []})[0])
    assert ops.wait_for_preloads(api, "usertok", timeout_s=60, poll_s=0) == 1
    assert "does not report preload_adapters" in capsys.readouterr().out
    # Nothing to preload (PRELOAD_ADAPTERS empty): ready once a worker is healthy.
    api = ops.Api("http://api", "admin", fake_api(status=lambda: _pool(("w1", True, []), preload=()))[0])
    assert ops.wait_for_preloads(api, "usertok", timeout_s=0, poll_s=0) == 0
    assert "PASS preloads: nothing to preload" in capsys.readouterr().out


def _content_version(root, name="20261205T180000Z"):
    """A hub content layout: <root>/<version>/ (live), <root>/<version>.held/ and <root>/current."""
    live = root / name
    (live / "notebooks").mkdir(parents=True)
    (live / "notebooks" / "00_start_here.ipynb").write_text("{}")
    held = root / f"{name}.held" / "notebooks"
    held.mkdir(parents=True)
    (held / "03_the_rule_changes.ipynb").write_text('{"nb": 3}')
    os.symlink(name, root / "current")
    return live


def test_release_publishes_the_held_notebooks_into_the_live_content(tmp_path, capsys):
    from workshop.notebooks import update_notebooks

    live = _content_version(tmp_path)
    home = tmp_path / "home"
    settings = HubSettings(admin_token="admin", content_dir=str(tmp_path / "current"))
    assert update_notebooks(settings.content_dir, home, quiet=True) == ["notebooks/00_start_here.ipynb"]

    assert ops.cmd_release(settings) == 0
    assert (live / "notebooks" / "03_the_rule_changes.ipynb").read_text() == '{"nb": 3}'
    assert oct((live / "notebooks" / "03_the_rule_changes.ipynb").stat().st_mode)[-3:] == "644"
    assert (tmp_path / "20261205T180000Z.held" / ops.RELEASED_MARKER).exists()  # install.sh keeps it released
    assert "Published: notebooks/03_the_rule_changes.ipynb" in capsys.readouterr().out
    # Attendees get it with ws.update_notebooks(); releasing again changes nothing for them.
    assert update_notebooks(settings.content_dir, home, quiet=True) == ["notebooks/03_the_rule_changes.ipynb"]
    assert ops.cmd_release(settings) == 0
    assert update_notebooks(settings.content_dir, home, quiet=True) == []


def test_release_without_held_notebooks_says_so(tmp_path, capsys):
    (tmp_path / "v1").mkdir()
    os.symlink("v1", tmp_path / "current")
    assert ops.cmd_release(HubSettings(admin_token="admin", content_dir=str(tmp_path / "current"))) == 1
    assert "Nothing is held back" in capsys.readouterr().out


def test_a_model_that_answers_without_a_message_fails_the_check(capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "shared/live"}]})
        return httpx.Response(200, json={"choices": []})  # HTTP 200, but nothing the simulator can use

    api = ops.Api("http://api", "admin", transport=httpx.MockTransport(handler))
    assert ops.notebook_models_check(api, "tok", ["shared/live", "shared/e10-r-s2"]) == 2
    out = capsys.readouterr().out
    assert "FAIL shared/live: answered without an assistant message" in out and "FAIL shared/e10-r-s2: not listed" in out
