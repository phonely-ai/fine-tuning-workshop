"""make_shared_adapters: the organisers upload exactly what a notebook would, so the training cache hits."""

from __future__ import annotations

import json
import re

import httpx
import pytest

import workshop
from bankdesk import data, make_shared_adapters, recipes
from workshop_api.identity import USERNAME_RE

DESIGNS = ("all-hindsight-varied", "successful-logged-fixed")
SIZE = 20


def _file_bytes(request: httpx.Request) -> bytes:
    boundary = re.search(r"boundary=([^;]+)", request.headers["content-type"]).group(1).encode()
    for part in request.content.split(b"--" + boundary):
        if b'name="file"' in part:
            return part.split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
    raise AssertionError("no file in the upload")


class FakeApi:
    """Just enough of the API for make_shared_adapters: users, status, uploads, jobs, adapters, promote."""

    def __init__(self, base_model: str = "Qwen/Qwen3-4B-Instruct-2507") -> None:
        self.base_model = base_model
        self.tokens: dict[str, str] = {}
        self.uploads: dict[str, bytes] = {}
        self.jobs: dict[str, dict] = {}
        self.adapters: dict[str, list[str]] = {}
        self.promoted: list[dict] = []
        self.shared: list[dict] = []  # promoted adapters, visible to everyone

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, auth = request.url.path, request.headers.get("authorization", "")
        user = next((u for u, t in self.tokens.items() if auth == f"Bearer {t}"), None)
        if path == "/admin/users":
            name = json.loads(request.content)["username"]
            assert USERNAME_RE.match(name), name
            self.tokens.setdefault(name, f"tok-{name}")
            return httpx.Response(200, json={"token": self.tokens[name]})
        if path == "/admin/adapters/promote":
            self.promoted.append(json.loads(request.content))
            name = self.promoted[-1]["name"]
            self.shared.append({"id": f"shared/{name}", "train_key": f"key-{name}", "created_at": "t"})
            return httpx.Response(200, json={"id": f"shared/{name}"})
        assert user is not None, path
        if path == "/v1/status":
            return httpx.Response(200, json={"base_model": self.base_model})
        if path == "/v1/adapters":
            return httpx.Response(200, json={"data": [{"id": a} for a in self.adapters.get(user, [])] + self.shared})
        if path == "/v1/files":
            fid = f"file-{len(self.uploads)}"
            self.uploads[fid] = _file_bytes(request)
            return httpx.Response(200, json={"id": fid})
        if path == "/v1/training/jobs":
            body = json.loads(request.content)
            jid = f"job-{len(self.jobs)}"
            self.jobs[jid] = {**body, "user": user}
            return httpx.Response(200, json={"id": jid, "status": "queued", "cached": False})
        if path.startswith("/v1/training/jobs/"):
            job = self.jobs[path.rsplit("/", 1)[1]]
            adapter = f"{job['user']}/{job['name']}"
            self.adapters.setdefault(job["user"], []).append(adapter)
            return httpx.Response(200, json={"id": "x", "status": "succeeded", "adapter": adapter})
        return httpx.Response(404)


@pytest.fixture
def api(monkeypatch) -> FakeApi:
    monkeypatch.setenv("ADMIN_TOKEN", "admin")
    return FakeApi()


def _run(api: FakeApi) -> int:
    return make_shared_adapters.main(["--api", "http://api", "--designs", *DESIGNS, "--sizes", str(SIZE),
                                      "--poll-s", "0"], transport=httpx.MockTransport(api.handler))


def test_organiser_uploads_are_byte_identical_to_the_notebooks(api: FakeApi) -> None:
    assert _run(api) == 0
    logs = data.load_logs()
    by_name = {j["name"]: j for j in api.jobs.values()}
    runs = sorted(f"{d}-{SIZE}-s{k}" for d in DESIGNS for k in recipes.SEEDS)
    assert sorted(by_name) == runs
    for design in DESIGNS:
        for seed in recipes.SEEDS:
            # What the design notebook does: ts = recipes.training_set(..., seed=SEED); ws.train(ts.name, ts.rows, recipe=ts.settings)
            ts = recipes.training_set(design, SIZE, logs, seed=seed)
            job = by_name[ts.name]
            assert api.uploads[job["file_id"]] == workshop._jsonl_bytes(ts.rows)  # the SDK's own serialization
            assert job["recipe"] == ts.settings == {**recipes.TRAINING, "seed": seed}
    assert sorted(p["name"] for p in api.promoted) == runs
    # One organiser user per run (one active run per person), each a valid NN-name.
    users = {j["user"] for j in api.jobs.values()}
    assert len(users) == len(runs) and all(u.startswith("00-d") for u in users)


def test_a_rerun_reuses_what_is_trained_and_still_publishes(api: FakeApi) -> None:
    assert _run(api) == 0
    jobs = len(api.jobs)
    assert _run(api) == 0
    assert len(api.jobs) == jobs  # nothing trained twice
    assert len(api.promoted) == 2 * len(DESIGNS) * len(recipes.SEEDS)


def test_seeds_split_the_work(api: FakeApi) -> None:
    assert make_shared_adapters.main(["--api", "http://api", "--designs", *DESIGNS, "--sizes", str(SIZE),
                                      "--seeds", "1,2", "--poll-s", "0"], transport=httpx.MockTransport(api.handler)) == 0
    assert sorted(j["recipe"]["seed"] for j in api.jobs.values()) == [1, 1, 2, 2]


def test_organiser_user_names_follow_the_username_rule() -> None:
    for run in recipes.standard_runs((150, 300, 1000, 20000), (0, 1, 2, 17)):
        design, size = recipes.split_run_name(run)
        assert USERNAME_RE.match(make_shared_adapters.organiser_user(design, size, "a1b2c3d4e5"))


def test_the_live_model_is_the_copy_everything_run_at_the_standard_size(monkeypatch) -> None:
    """--live trains one run, published as shared/live; the design space later reuses it (same user, same run)."""
    monkeypatch.setenv("ADMIN_TOKEN", "admin")
    for base, size in (("Qwen/Qwen3-4B-Instruct-2507", 300), ("Qwen/Qwen3-1.7B", 1000)):
        api = FakeApi(base)
        transport = httpx.MockTransport(api.handler)
        assert make_shared_adapters.main(["--api", "http://api", "--live", "--poll-s", "0"], transport=transport) == 0
        (job,) = api.jobs.values()
        assert job["name"] == f"all-logged-fixed-{size}-s0" and job["recipe"] == {**recipes.TRAINING, "seed": 0}
        assert api.promoted == [{"source": f"{job['user']}/{job['name']}", "name": "live"}]
        ts = recipes.training_set("all-logged-fixed", size, data.load_logs(), seed=0)
        assert api.uploads[job["file_id"]] == workshop._jsonl_bytes(ts.rows)
        # The design space at the standard size (from the API's base model) finds that run already trained.
        assert make_shared_adapters.main(["--api", "http://api", "--designs", "all-logged-fixed", "--seeds", "0",
                                          "--poll-s", "0"], transport=transport) == 0
        assert len(api.jobs) == 1 and api.promoted[-1]["name"] == f"all-logged-fixed-{size}-s0"


def test_obvious_fixes_continue_the_live_model_one_run_per_failure_type(api: FakeApi) -> None:
    """--obvious trains round 1 of notebook 02: the same examples a notebook shows, from shared/live."""
    from bankdesk import fixes

    transport = httpx.MockTransport(api.handler)
    with pytest.raises(SystemExit, match="shared/live does not exist yet"):
        make_shared_adapters.main(["--api", "http://api", "--obvious", "--poll-s", "0"], transport=transport)
    assert make_shared_adapters.main(["--api", "http://api", "--live", "--poll-s", "0"], transport=transport) == 0
    api.jobs.clear()
    api.promoted.clear()
    assert make_shared_adapters.main(["--api", "http://api", "--obvious", "--poll-s", "0"], transport=transport) == 0
    jobs = list(api.jobs.values())
    names = sorted(f"obvious-{f}" for f in fixes.CATALOG)
    assert sorted(j["name"] for j in jobs) == names and sorted(p["name"] for p in api.promoted) == names
    assert all(j["recipe"] == {**fixes.FIX_TRAINING, "init_adapter": fixes.LIVE} for j in jobs)
    assert len({j["user"] for j in jobs}) == len(jobs) and all(USERNAME_RE.match(j["user"]) for j in jobs)
    for j in jobs:
        rows = fixes.obvious_fix_data(j["name"].removeprefix("obvious-"))
        assert api.uploads[j["file_id"]] == workshop._jsonl_bytes(list(rows))
    # A rerun with the same content reuses the same organiser users and trains nothing.
    users = {j["user"] for j in jobs}
    assert make_shared_adapters.main(["--api", "http://api", "--obvious", "--poll-s", "0"], transport=transport) == 0
    assert len(api.jobs) == len(jobs) and {j["user"] for j in api.jobs.values()} == users
