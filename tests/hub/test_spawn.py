"""pre_spawn_hook: Unix user, first-start content copy, token from the API, environment."""

import json
import logging
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from workshop_hub.settings import HubSettings
from workshop_hub.spawn import SpawnError, UnixUser, copy_content_once, make_pre_spawn_hook


@pytest.fixture
def content(tmp_path):
    src = tmp_path / "content" / "v1"
    (src / "notebooks").mkdir(parents=True)
    (src / "notebooks" / "00_start_here.ipynb").write_text("{}")
    (src / "data").mkdir()
    (src / "data" / "eval.jsonl").write_text("{}\n")
    current = tmp_path / "content" / "current"
    current.symlink_to(src)
    return current


def api_transport(calls, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        body = json.loads(request.content)
        if status != 200:
            return httpx.Response(status, json={"error": {"code": "x", "message": "nope"}})
        return httpx.Response(200, json={"user": body["username"], "table": 7, "token": "tok-" + body["username"]})

    return httpx.MockTransport(handler)


def fake_spawner(name, home_dir=None, admin=False):
    return SimpleNamespace(
        user=SimpleNamespace(name=name, admin=admin),
        environment={"PATH": "/x"},
        home_dir=home_dir,
        log=logging.getLogger("test"),
    )


async def test_systemd_hook_creates_user_copies_content_and_sets_env(tmp_path, content):
    users: dict[str, UnixUser] = {}
    commands = []
    home = tmp_path / "home" / "ws-07-maria"

    def run(cmd, **kw):
        commands.append(cmd)
        home.mkdir(parents=True)
        users[cmd[-1]] = UnixUser(cmd[-1], str(home), None, None)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    calls = []
    settings = HubSettings(
        spawner="systemd", admin_token="admintok", content_dir=str(content), spawned_dir=str(tmp_path / "spawned")
    )
    hook = make_pre_spawn_hook(settings, run=run, lookup=users.get, transport=api_transport(calls))
    spawner = fake_spawner("07-maria")
    await hook(spawner)

    assert commands and commands[0][0] == "useradd" and commands[0][-1] == "ws-07-maria"
    assert (home / "notebooks" / "00_start_here.ipynb").exists()
    assert (tmp_path / "spawned" / "07-maria").read_text().strip() == "v1"
    assert not (home / ".workshop-content").exists()  # the marker is not in the person's home
    assert (home / ".workshop" / "content-manifest.json").exists()
    assert calls[0].url.path == "/admin/users"
    assert calls[0].headers["authorization"] == "Bearer admintok"
    assert json.loads(calls[0].content) == {"username": "07-maria"}
    env = spawner.environment
    assert env["WORKSHOP_TOKEN"] == "tok-07-maria"
    assert env["WORKSHOP_API_URL"] == "http://127.0.0.1:8090"
    assert env["WORKSHOP_USER"] == "07-maria"
    assert env["WORKSHOP_TABLE"] == "7"
    assert env["WORKSHOP_CONTENT_DIR"] == str(content)
    assert env["PATH"] == "/x"

    # Second start: user exists, content is not copied again, edits survive, and deleting
    # everything in the home does not make the hub copy again.
    (home / "notebooks" / "00_start_here.ipynb").write_text("edited")
    (home / "notebooks" / "mine.ipynb").write_text("mine")
    await hook(fake_spawner("07-maria"))
    assert len(commands) == 1
    assert (home / "notebooks" / "00_start_here.ipynb").read_text() == "edited"
    (home / "data" / "eval.jsonl").unlink()
    await hook(fake_spawner("07-maria"))
    assert not (home / "data" / "eval.jsonl").exists()


async def test_simple_hook_uses_spawner_home(tmp_path, content):
    calls = []
    settings = HubSettings(
        spawner="simple", admin_token="t", content_dir=str(content), spawned_dir=str(tmp_path / "spawned")
    )

    def no_useradd(*a, **k):
        raise AssertionError("simple mode must not create Unix users")

    hook = make_pre_spawn_hook(settings, run=no_useradd, transport=api_transport(calls))
    spawner = fake_spawner("12-li", home_dir=str(tmp_path / "homes" / "12-li"))
    await hook(spawner)
    assert (tmp_path / "homes" / "12-li" / "data" / "eval.jsonl").exists()
    assert spawner.environment["WORKSHOP_TABLE"] == "12"


async def test_hook_fails_clearly_when_api_down(tmp_path, content):
    def down(request):
        raise httpx.ConnectError("refused")

    settings = HubSettings(spawner="simple", admin_token="t", content_dir=str(content), spawned_dir=str(tmp_path / "spawned"))
    hook = make_pre_spawn_hook(settings, transport=httpx.MockTransport(down), backoff_s=0)
    with pytest.raises(SpawnError, match="not answering"):
        await hook(fake_spawner("01-al", home_dir=str(tmp_path / "h")))


async def test_hook_rejects_api_refusal_without_retry(tmp_path, content):
    calls = []
    settings = HubSettings(spawner="simple", admin_token="t", content_dir=str(content), spawned_dir=str(tmp_path / "spawned"))
    hook = make_pre_spawn_hook(settings, transport=api_transport(calls, status=401), backoff_s=0)
    with pytest.raises(SpawnError, match="HTTP 401"):
        await hook(fake_spawner("01-al", home_dir=str(tmp_path / "h")))
    assert len(calls) == 1


async def test_useradd_failure_is_reported(tmp_path, content):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "useradd: cannot lock /etc/passwd")

    settings = HubSettings(spawner="systemd", admin_token="t", content_dir=str(content), spawned_dir=str(tmp_path / "spawned"))
    hook = make_pre_spawn_hook(settings, run=run, lookup=lambda n: None, transport=api_transport([]))
    with pytest.raises(SpawnError, match="cannot lock"):
        await hook(fake_spawner("01-al"))


def test_copy_skips_missing_source(tmp_path):
    marker = tmp_path / "spawned" / "01-al"
    assert copy_content_once(str(tmp_path / "nothing"), str(tmp_path / "home"), str(marker))
    assert marker.exists()
    assert not copy_content_once(str(tmp_path / "nothing"), str(tmp_path / "home"), str(marker))


def test_copy_never_follows_symlinks(tmp_path, content):
    """A home that already holds planted links: nothing is written outside the home."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("keep")
    home = tmp_path / "home"
    home.mkdir()
    (home / "notebooks").symlink_to(outside)  # directory link
    (home / "data").mkdir()
    (home / "data" / "eval.jsonl").symlink_to(outside / "secret")  # file link
    (home / ".workshop").symlink_to(outside)  # manifest folder link
    assert copy_content_once(str(content), str(home), str(tmp_path / "spawned" / "01-al"))
    assert sorted(p.name for p in outside.iterdir()) == ["secret"]
    assert (outside / "secret").read_text() == "keep"
    assert (home / "data" / "eval.jsonl").is_symlink()


def test_copy_does_not_overwrite_existing_files(tmp_path, content):
    home = tmp_path / "home"
    (home / "notebooks").mkdir(parents=True)
    (home / "notebooks" / "00_start_here.ipynb").write_text("mine")
    copy_content_once(str(content), str(home), str(tmp_path / "m"))
    assert (home / "notebooks" / "00_start_here.ipynb").read_text() == "mine"
    assert (home / "data" / "eval.jsonl").exists()


async def test_hook_refuses_table_00_servers_except_for_admins(tmp_path, content):
    calls = []
    settings = HubSettings(spawner="simple", admin_token="t", content_dir=str(content), spawned_dir=str(tmp_path / "spawned"))
    hook = make_pre_spawn_hook(settings, transport=api_transport(calls), backoff_s=0)
    with pytest.raises(SpawnError, match="Table 00 is kept for the organisers"):
        await hook(fake_spawner("00-organiser", home_dir=str(tmp_path / "h1")))
    assert calls == []  # no token was minted for it
    admin = fake_spawner("00-host", home_dir=str(tmp_path / "h2"), admin=True)
    await hook(admin)
    assert admin.environment["WORKSHOP_USER"] == "00-host"
