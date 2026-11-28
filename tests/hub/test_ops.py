"""The on-hub operator commands (status, smoke, export, prepare, release) against a fake API."""

import json
import os
import sqlite3
import sys
import tarfile
from pathlib import Path

import httpx

from bankdesk import make_baselines
from workshop_hub import ops
from workshop_hub.settings import HubSettings


def fake_api(train_status="succeeded", healthy=True):
    jobs = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True})
        if path == "/admin/users":
            assert request.headers["authorization"] == "Bearer admin"
            return httpx.Response(200, json={"user": "x", "table": 0, "token": "usertok"})
        assert request.headers.get("authorization") in ("Bearer usertok", None) or path == "/leaderboard"
        if path == "/v1/status":
            return httpx.Response(
                200,
                json={
                    "workers": [{"id": "w1", "gpu": "L40S", "healthy": healthy, "state": "idle",
                                 "loaded_adapters": [], "inflight": 0}],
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
    for step in ("api", "user", "workers", "upload", "train-submit", "train", "chat-base", "chat-adapter", "chat-claude"):
        assert f"PASS {step}:" in out
    assert jobs["job-1"]["recipe"]["max_steps"] == 5


def test_smoke_reports_failures(capsys):
    transport, _ = fake_api(train_status="failed", healthy=False)
    fails = ops.cmd_smoke(HubSettings(admin_token="admin"), poll_s=0, transport=transport)
    out = capsys.readouterr().out
    assert fails == 3  # workers, train, chat-adapter
    assert "FAIL workers" in out and "FAIL train:" in out and "FAIL chat-adapter" in out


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


def _fake_results(models=("shared/live",), backend="real models", event="ev1", base="Qwen"):
    return {"backend": backend, "event": event, "base_model": base,
            "models": {m: {"standard": {"calls": []}} for m in models}}


def _prepare_run(calls, verify_rc=0, write=True):
    """A fake subprocess runner: make_baselines writes its --out file (as the real one does), and
    --verify answers `verify_rc`."""
    counter = iter(range(1000))

    def run(cmd, env):
        calls.append((cmd, env))
        if "bankdesk.make_baselines" in cmd and "--out" in cmd:
            out = cmd[cmd.index("--out") + 1]
            if "--verify" in cmd:
                return verify_rc
            if write:
                merge = "--merge" in cmd and os.path.exists(out)
                old = json.loads(Path(out).read_text()) if merge else {"models": {}}
                new = _fake_results()
                new["models"] = {**old.get("models", {}), **new["models"], f"m{next(counter)}": {}}
                with open(out, "w") as f:
                    json.dump(new, f)
        return 0
    return run


def test_prepare_trains_the_live_model_first_then_the_design_space_baselines_and_claude(tmp_path, capsys):
    content = tmp_path / "content" / "v1"
    (content / "data").mkdir(parents=True)
    shipped = content / "data" / "baselines.json"
    shipped.write_text(json.dumps(_fake_results(backend="scripted models (laptop mode and tests)")))
    results = tmp_path / "results"
    calls = []
    run = _prepare_run(calls)
    transport, _ = fake_api()
    settings = HubSettings(admin_token="admin", content_dir=str(content), api_url="http://api",
                           results_dir=str(results), event_id="ev1")
    work = str(results / "baselines.partial.json")
    # The whole event: the live model (trained, then scored on its failures' test calls), the obvious
    # fixes (trained from it, then scored), the design space, its baselines merged in, checked, published
    # and sent to the room view, then Claude.
    assert ops.cmd_prepare(settings, None, run=run, transport=transport) == 0
    modules = [c[c.index("-m") + 1] for c, _ in calls]
    assert modules == ["bankdesk.make_shared_adapters", "bankdesk.make_baselines", "bankdesk.make_shared_adapters",
                       "bankdesk.make_baselines", "bankdesk.make_shared_adapters", "bankdesk.make_baselines",
                       "bankdesk.make_baselines", "bankdesk.make_baselines"]
    live, live_scores, obvious, obvious_scores, train, baselines, check, warm = (c for c, _ in calls)
    assert live[-1] == "--live" and "--sizes" not in train and "--seeds" not in train
    assert live_scores[-2:] == ["--models", "shared/live"] and work in live_scores  # a fresh work file
    assert obvious[-1] == "--obvious" and work in obvious_scores and obvious_scores[-1] == "--merge"
    assert [m for m in obvious_scores if m.startswith("shared/")] == make_baselines.obvious_models()
    assert work in baselines and baselines[-2:] == ["--no-live", "--merge"]
    assert "--verify" in check and work in check and check[-1] == "--post-room"
    assert "--warm-claude" in warm
    env = calls[1][1]
    assert env["BANKDESK_DATA"] == str(content / "data") and env["WORKSHOP_TOKEN"] == "usertok"
    assert env["WORKSHOP_EVENT_ID"] == "ev1"
    printed = capsys.readouterr().out
    assert "Step 1 of 6: train the live model" in printed and "Step 6 of 6" in printed
    # Published to the event's results folder and the live content; the shipped sample is gone.
    published = json.loads((results / "baselines.json").read_text())
    assert published["backend"] == "real models" and json.loads(shipped.read_text()) == published
    assert not os.path.exists(work)

    # A subset of the seeds without 0 skips the live model and merges into the event's published
    # results (never into the content's file).
    calls.clear()
    assert ops.cmd_prepare(settings, [150, 300], run=run, transport=transport, seeds=[1]) == 0
    modules = [c[c.index("-m") + 1] for c, _ in calls]
    assert modules == ["bankdesk.make_shared_adapters", "bankdesk.make_baselines", "bankdesk.make_baselines",
                       "bankdesk.make_baselines"]
    train, baselines, check, warm = (c for c, _ in calls)
    assert train[0] == sys.executable and train[-5:] == ["--sizes", "150", "300", "--seeds", "1"]
    assert baselines[-7:] == ["--sizes", "150", "300", "--seeds", "1", "--no-live", "--merge"]
    assert set(published["models"]) < set(json.loads((results / "baselines.json").read_text())["models"])
    assert "Step 3 of 3" in capsys.readouterr().out
    # Seed 0 includes the live model; its scores merge too.
    calls.clear()
    assert ops.cmd_prepare(settings, None, run=run, transport=transport, seeds=[0]) == 0
    assert calls[0][0][-1] == "--live" and calls[1][0][-3:] == ["--models", "shared/live", "--merge"]

    # A failed step stops the rest.
    calls.clear()
    assert ops.cmd_prepare(settings, None, run=lambda cmd, env: calls.append(cmd) or 3, transport=transport) == 3
    assert len(calls) == 1 and calls[0][-1] == "--live"


def test_prepare_publishes_nothing_when_an_evaluation_is_incomplete(tmp_path, capsys):
    content = tmp_path / "content" / "v1"
    (content / "data").mkdir(parents=True)
    shipped = content / "data" / "baselines.json"
    shipped.write_text("shipped")
    results = tmp_path / "results"
    results.mkdir()
    (results / "baselines.json").write_text("earlier real results")
    calls = []
    transport, _ = fake_api()
    settings = HubSettings(admin_token="admin", content_dir=str(content), api_url="http://api",
                           results_dir=str(results))
    assert ops.cmd_prepare(settings, None, run=_prepare_run(calls, verify_rc=1), transport=transport) == 1
    assert "no results were published" in capsys.readouterr().out
    assert shipped.read_text() == "shipped" and (results / "baselines.json").read_text() == "earlier real results"
    assert not any("--warm-claude" in c for c, _ in calls)  # stops before the Claude warm-up


def test_prepare_command_line_accepts_commas(monkeypatch):
    seen = {}
    monkeypatch.setattr(ops, "cmd_prepare", lambda settings, sizes, seeds: seen.update(sizes=sizes, seeds=seeds))
    monkeypatch.setenv("ADMIN_TOKEN", "admin")
    ops.main(["prepare", "--sizes", "150,300", "--seeds", "0,2"])
    assert seen == {"sizes": [150, 300], "seeds": [0, 2]}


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
