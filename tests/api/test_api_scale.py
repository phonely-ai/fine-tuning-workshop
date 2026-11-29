"""What keeps the API working with a full room and anywhere from 12 to 150 GPU workers: waiting requests
woken one at a time and oldest first, a fair training queue with wait estimates, a room view whose cost
does not grow with its viewers, quiet logs, and the admin page's event-loop and database numbers."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from api_test_helpers import ADMIN, ApiHarness, make_settings

from workshop_api.app import RequestStats, request_kind
from workshop_api.db import Database
from workshop_api.errors import RecentErrors
from workshop_api.identity import User
from workshop_api.router import Router
from workshop_api.workers import WorkerRegistry

# ----- waiting for a free slot ---------------------------------------------------------------------


def _reply() -> bytes:
    return json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2}}).encode()


async def test_a_finished_request_wakes_one_waiter_and_the_oldest(tmp_path: Path) -> None:
    """With every slot taken, a finished request lets exactly one waiting request go, the one that has
    waited longest; the others do not wake up (with a full room, waking all of them on every finished
    request costs more than one event loop can do)."""
    settings = make_settings(tmp_path, worker_inflight_cap=1, capacity_wait_s=20.0)
    workers = WorkerRegistry(settings)
    router = Router(settings, Database(settings.db_path), workers, RecentErrors())
    worker, _ = workers.register({"worker_id": "w1", "vllm_url": "http://w1"})
    workers.heartbeat(worker, {"vllm_healthy": True})
    started: list[str] = []
    gate: asyncio.Queue[None] = asyncio.Queue()

    async def fake_post(url: str, payload: dict[str, Any]) -> tuple[int, bytes]:
        started.append(payload["messages"][0]["content"])
        await gate.get()
        return 200, _reply()

    waits = 0
    real_wait = router._wait

    async def counted_wait(*args: Any) -> None:
        nonlocal waits
        waits += 1
        await real_wait(*args)

    router._post = fake_post  # type: ignore[method-assign]
    router._wait = counted_wait  # type: ignore[method-assign]
    tasks = []
    for i in range(6):  # arrive in order 0..5; only 0 gets the slot
        user = User(f"0{i + 1}-u{i}", i + 1, f"u{i}")
        tasks.append(asyncio.create_task(router.forward(user, {"model": "base", "messages": [
            {"role": "user", "content": str(i)}]})))
        await asyncio.sleep(0)
    for _ in range(10):
        await asyncio.sleep(0)
    assert started == ["0"] and waits == 5

    for expected in ("1", "2", "3"):
        gate.put_nowait(None)  # the running request finishes
        for _ in range(20):
            await asyncio.sleep(0)
        assert started[-1] == expected
        assert waits == 5  # nobody else woke up and went back to waiting
    for _ in range(3):
        gate.put_nowait(None)
    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    assert started == ["0", "1", "2", "3", "4", "5"] and all(r[0]["model"] == "base" for r in results)
    assert not router._waiting


async def test_a_new_request_does_not_overtake_one_already_waiting(tmp_path: Path) -> None:
    """A slot frees and its oldest waiter is woken; a request arriving before that waiter runs queues behind
    it instead of taking the slot (otherwise, with a full room, old requests keep losing until they time out)."""
    from workshop_api.timing import Timing

    settings = make_settings(tmp_path, worker_inflight_cap=1, capacity_wait_s=20.0)
    workers = WorkerRegistry(settings)
    router = Router(settings, Database(settings.db_path), workers, RecentErrors())
    w, _ = workers.register({"worker_id": "w1", "vllm_url": "http://w1"})
    workers.heartbeat(w, {"vllm_healthy": True})
    w.inflight = 1
    order: list[str] = []

    async def pick(label: str) -> None:
        chosen = await router._pick("base", set(), Timing())
        order.append(label)
        chosen.inflight += 1  # holds the slot

    old = asyncio.create_task(pick("old"))
    for _ in range(5):
        await asyncio.sleep(0)
    w.inflight = 0  # the running request finishes ...
    router._wake_first(router._waiting, lambda m: True)  # ... and wakes the oldest waiter
    new = asyncio.create_task(pick("new"))  # arrives before the woken one has run
    for _ in range(10):
        await asyncio.sleep(0)
    assert order == ["old"]
    w.inflight = 0
    router._wake_first(router._waiting, lambda m: True)
    await asyncio.wait_for(asyncio.gather(old, new), timeout=5)
    assert order == ["old", "new"]


async def test_a_pool_change_wakes_waiters_oldest_first(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    router = Router(settings, Database(settings.db_path), WorkerRegistry(settings), RecentErrors())
    woken: list[int] = []

    async def wait(arrival: int, key: str) -> None:
        await router._wait(router._waiting, key, arrival, 10.0)
        woken.append(arrival)

    tasks = [asyncio.create_task(wait(a, k)) for a, k in ((3, "base"), (1, "07-a/x"), (2, "base"))]
    for _ in range(5):
        await asyncio.sleep(0)
    router.wake_all()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    assert woken == [1, 2, 3]


async def test_a_pool_change_wakes_every_waiter(tmp_path: Path) -> None:
    """A new worker (or one that loaded an adapter or became healthy) lets every waiting request look again."""
    settings = make_settings(tmp_path, worker_inflight_cap=1, capacity_wait_s=20.0)
    workers = WorkerRegistry(settings)
    router = Router(settings, Database(settings.db_path), workers, RecentErrors())
    w1, _ = workers.register({"worker_id": "w1", "vllm_url": "http://w1"})
    workers.heartbeat(w1, {"vllm_healthy": True})
    w1.inflight = 1  # full
    hosts: list[str] = []

    async def fake_post(url: str, payload: dict[str, Any]) -> tuple[int, bytes]:
        hosts.append(url.split("/")[2])
        return 200, _reply()

    router._post = fake_post  # type: ignore[method-assign]
    tasks = [asyncio.create_task(router.forward(User(f"0{i + 1}-u{i}", i + 1, f"u{i}"), {
        "model": "base", "messages": [{"role": "user", "content": "hi"}]})) for i in range(3)]
    for _ in range(10):
        await asyncio.sleep(0)
    assert not hosts
    for wid in ("w2", "w3", "w4"):
        w, _ = workers.register({"worker_id": wid, "vllm_url": f"http://{wid}"})
        workers.heartbeat(w, {"vllm_healthy": True})
    await workers.notify()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    assert len(hosts) == 3 and "w1" not in hosts  # all three woke at once and went to the new workers


def test_heartbeats_report_only_changes_that_matter_to_routing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    workers = WorkerRegistry(settings)
    calls: list[int] = []
    workers.on_change(lambda: calls.append(1))
    w, _ = workers.register({"worker_id": "w1", "vllm_url": "http://w1"})
    assert workers.heartbeat(w, {"vllm_healthy": True}) is True  # became healthy
    assert workers.heartbeat(w, {"vllm_healthy": True, "inflight": 3}) is False  # nothing that matters
    assert workers.heartbeat(w, {"vllm_healthy": True, "loaded_adapters": ["07-a/x"]}) is True
    assert workers.heartbeat(w, {"vllm_healthy": True, "loaded_adapters": ["07-a/x"]}) is False
    assert workers.heartbeat(w, {"vllm_healthy": False, "loaded_adapters": ["07-a/x"]}) is True


def test_heartbeat_route_wakes_waiters_only_on_a_change(api: ApiHarness) -> None:
    wakes: list[int] = []
    api.svc.workers.on_change(lambda: wakes.append(1))
    api.register("w1")
    before = len(wakes)
    api.heartbeat("w1")  # healthy now: a change
    api.heartbeat("w1")
    api.heartbeat("w1")
    assert len(wakes) - before == 1


# ----- shared adapters: spread when busy, preloaded everywhere -----------------------------------------


async def test_a_busy_shared_adapter_spreads_but_a_persons_adapter_stays(tmp_path: Path) -> None:
    """Everyone evaluates the shared adapters: once their holder is busy, another GPU loads them (the request
    does not wait). A person's own adapter stays on the GPU that trained it until that GPU is full."""
    from workshop_api.timing import Timing

    settings = make_settings(tmp_path)
    workers = WorkerRegistry(settings)
    router = Router(settings, Database(settings.db_path), workers, RecentErrors())
    pool = []
    for i in range(5):
        w, _ = workers.register({"worker_id": f"w{i}", "vllm_url": f"http://w{i}"})
        workers.heartbeat(w, {"vllm_healthy": True, "loaded_adapters": ["shared/live", "07-ana/fix"] if i == 0 else []})
        pool.append(w)
    pool[0].inflight = 12  # busy, still under the cap of 32
    chosen = await router._pick("shared/live", set(), Timing())
    assert chosen is pool[0]
    assert sum("shared/live" in w.pending_loads for w in pool[1:]) == 1
    router._spread_at.clear()
    chosen = await router._pick("07-ana/fix", set(), Timing())
    assert chosen is pool[0] and not any("07-ana/fix" in w.pending_loads for w in pool)
    pool[0].inflight = 5  # not busy: no new copy
    router._spread_at.clear()
    pending = sum("shared/live" in w.pending_loads for w in pool)
    await router._pick("shared/live", set(), Timing())
    assert sum("shared/live" in w.pending_loads for w in pool) == pending


def test_preloaded_adapters_go_to_every_healthy_worker_and_stay(api: ApiHarness) -> None:
    from api_test_helpers import adapter_tar

    api.svc.settings.preload_adapters = ("shared/live",)
    api.svc.workers.pinned = {"shared/live"}
    maria = api.user("07-maria")
    for w in ("w1", "w2"):
        api.register(w)
        assert api.heartbeat(w) == []  # nothing published yet
    assert api.c.get("/v1/status", headers=maria).json()["preload_adapters"] == []
    assert api.c.post("/admin/adapters", headers=ADMIN, data={"name": "live"},
                      files={"adapter": ("a.tar.gz", adapter_tar(), "application/gzip")}).status_code == 200
    # Publishing looks again at once (otherwise every 5 s), and /v1/status says what every worker should hold.
    assert api.c.get("/v1/status", headers=maria).json()["preload_adapters"] == ["shared/live"]
    assert api.heartbeat("w1") == [{"op": "load_adapter", "adapter": "shared/live"}]
    assert api.heartbeat("w2", loaded_adapters=["shared/live"]) == []  # already there
    api.register("w3")
    assert api.heartbeat("w3", vllm_healthy=False) == []  # not before its vLLM answers
    # Kept when a worker unloads adapters to make room.
    api.svc.settings.max_loaded_adapters = 1
    worker = api.svc.workers.get("w2")
    api.heartbeat("w2", loaded_adapters=["shared/live", "07-ana/fix"])
    worker.last_used["07-ana/fix"] = 1e12  # used more recently than shared/live
    assert api.heartbeat("w2", loaded_adapters=["shared/live", "07-ana/fix"]) == [
        {"op": "unload_adapter", "adapter": "07-ana/fix"}]


# ----- the training queue: fair order, wait estimates ------------------------------------------------


def test_first_runs_go_before_second_runs(api: ApiHarness) -> None:
    """Someone going again waits behind people who have not trained yet (FIFO within each group)."""
    anna, ben, cara = api.user("01-anna"), api.user("02-ben"), api.user("03-cara")
    api.register("w1")
    first = api.train(anna, "one").json()
    assert api.claim("w1")["id"] == first["id"]
    assert api.complete(first["id"]).status_code == 200
    again = api.train(anna, "two").json()  # anna's second run, queued first
    ben_job = api.train(ben, "one").json()
    cara_job = api.train(cara, "one").json()
    get = lambda h, j: api.c.get(f"/v1/training/jobs/{j['id']}", headers=h).json()
    assert [get(ben, ben_job)["position"], get(cara, cara_job)["position"], get(anna, again)["position"]] == [1, 2, 3]
    assert api.claim("w1")["id"] == ben_job["id"]
    assert get(anna, again)["position"] == 2


def test_a_requeued_run_goes_to_the_very_front(api: ApiHarness) -> None:
    anna, ben, cara = api.user("01-anna"), api.user("02-ben"), api.user("03-cara")
    api.register("w1")
    warmup = api.train(anna, "one").json()
    api.claim("w1")
    api.complete(warmup["id"])
    second = api.train(anna, "two").json()  # a second run...
    assert api.claim("w1")["id"] == second["id"]
    ben_job = api.train(ben, "one").json()  # ...while first runs queue behind it
    api.train(cara, "one")
    svc = api.svc
    svc.workers.get("w1").last_seen -= 1000  # its GPU disappears
    for worker in svc.workers.remove_dead():
        svc.jobs.on_worker_removed(worker)
    requeued = api.c.get(f"/v1/training/jobs/{second['id']}", headers=anna).json()
    assert requeued["status"] == "queued" and requeued["position"] == 1
    assert api.c.get(f"/v1/training/jobs/{ben_job['id']}", headers=ben).json()["position"] == 2


def test_queued_runs_say_about_how_long_until_they_start(api: ApiHarness) -> None:
    """Two GPUs busy with fresh runs, a typical run of 100 s: the queue starts at 100 s, 100 s, 200 s, and a
    run queued now would start at 200 s. With no GPU ready the estimate is unknown."""
    api.svc.settings.train_estimate_s = 100.0
    people = [api.user(f"0{i}-p{i}") for i in range(1, 7)]
    jobs = [api.train(h, "fix").json() for h in people[:5]]
    for w in ("w1", "w2"):
        api.register(w)
        api.heartbeat(w)
    assert api.claim("w1")["id"] == jobs[0]["id"] and api.claim("w2")["id"] == jobs[1]["id"]
    api.svc.jobs._starts = (0.0, None)  # recompute now
    queued = [api.c.get(f"/v1/training/jobs/{j['id']}", headers=h).json() for j, h in zip(jobs[2:], people[2:5])]
    assert [j["position"] for j in queued] == [1, 2, 3]
    etas = [j["eta_s"] for j in queued]
    assert 95 <= etas[0] <= 100 and 95 <= etas[1] <= 100 and 195 <= etas[2] <= 200
    status = api.c.get("/v1/status", headers=people[5]).json()
    assert 195 <= status["queue_wait_s"] <= 200 and status["queue_length"] == 3
    running = api.c.get(f"/v1/training/jobs/{jobs[0]['id']}", headers=people[0]).json()
    assert running["status"] == "running" and running["eta_s"] is None
    for w in ("w1", "w2"):
        api.heartbeat(w, vllm_healthy=False)
    api.svc.jobs._starts = (0.0, None)
    assert api.c.get(f"/v1/training/jobs/{jobs[2]['id']}", headers=people[2]).json()["eta_s"] is None


def test_a_burst_of_runs_gets_estimates_for_its_own_places(api: ApiHarness) -> None:
    """The schedule is cached for a second; a run queued at place 30 within that second still gets place
    30's estimate, not the end of the queue as it was a moment ago."""
    api.svc.settings.train_estimate_s = 100.0
    for w in ("w1", "w2"):
        api.register(w)
        api.heartbeat(w)
    api.svc.jobs.estimated_starts()  # cached with an empty queue
    people = [api.user(f"{1 + i // 4:02d}-p{i}") for i in range(30)]
    last = [api.train(h, "fix").json() for h in people][-1]
    assert last["position"] == 30 and 1300 <= last["eta_s"] <= 1500  # 29 runs ahead on 2 GPUs of 100 s


def test_running_jobs_on_silent_workers_do_not_hold_healthy_slots(api: ApiHarness) -> None:
    api.svc.settings.train_estimate_s = 100.0
    a, b = api.user("01-anna"), api.user("02-ben")
    api.register("w1")
    api.heartbeat("w1")
    running = api.train(a, "x").json()
    assert api.claim("w1")["id"] == running["id"]
    api.heartbeat("w1", vllm_healthy=False)  # its GPU stops answering
    api.register("w2")
    api.heartbeat("w2")
    api.svc.jobs._starts = (0.0, None)
    queued = api.train(b, "y").json()
    assert queued["eta_s"] == 0  # w2 is free


def test_repeated_requeues_each_keep_their_own_front_place(api: ApiHarness) -> None:
    svc = api.svc
    people = [api.user(f"0{i}-p{i}") for i in (1, 2, 3)]
    jobs = [api.train(h, "x").json() for h in people]
    api.register("w1")
    api.register("w2")
    assert api.claim("w1")["id"] == jobs[0]["id"] and api.claim("w2")["id"] == jobs[1]["id"]
    for job in jobs[:2]:  # both GPUs vanish, one after the other
        svc.jobs.requeue_or_fail(svc.jobs.get_row(job["id"]), "worker gone")
    positions = sorted(svc.jobs.public(svc.jobs.get_row(j["id"]))["position"] for j in jobs)
    assert positions == [1, 2, 3]


def test_a_run_put_back_and_cancelled_still_counts_as_a_turn(api: ApiHarness) -> None:
    anna, ben = api.user("01-anna"), api.user("02-ben")
    api.register("w1")
    first = api.train(anna, "one").json()
    api.claim("w1")
    api.svc.jobs.requeue_or_fail(api.svc.jobs.get_row(first["id"]), "worker gone")
    api.c.post(f"/v1/training/jobs/{first['id']}/cancel", headers=anna)
    ben_job = api.train(ben, "one").json()
    again = api.train(anna, "two").json()
    assert again["position"] == 2 and api.claim("w1")["id"] == ben_job["id"]


def test_upgrading_a_live_queue_keeps_its_order(tmp_path: Path) -> None:
    """A database from before the fair queue: its queued runs get the place they would have had."""
    import sqlite3

    path = tmp_path / "old.db"
    Database(path).close()
    conn = sqlite3.connect(path)
    conn.execute("DROP INDEX IF EXISTS jobs_queue")
    conn.execute("ALTER TABLE jobs DROP COLUMN prior_runs")
    rows = [("job-a", "01-a", "succeeded", None, 1, 0), ("job-b", "01-a", "queued", 5.0, 0, 0),
            ("job-c", "02-c", "queued", 1.0, 1, 1), ("job-d", "03-d", "queued", 6.0, 0, 0)]
    for jid, owner, status, seq, attempt, requeues in rows:
        conn.execute("INSERT INTO jobs(id, name, owner, table_no, status, queue_seq, file_id, recipe, progress,"
                     " created_at, log_tail, updated_at, attempt, requeues) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (jid, "x", owner, 1, status, seq, "f", "{}", "{}", "t", "[]", 0, attempt, requeues))
    conn.commit()
    conn.close()
    db = Database(path)
    prior = {r["id"]: r["prior_runs"] for r in db.all("SELECT id, prior_runs FROM jobs WHERE status = 'queued'")}
    assert prior == {"job-b": 1, "job-c": -1, "job-d": 0}


def test_wait_estimates_learn_the_typical_run_length(api: ApiHarness) -> None:
    api.svc.settings.train_estimate_s = 999.0
    db = api.svc.db
    for i in range(3):  # three finished runs of 60 s
        db.run("INSERT INTO jobs(id, name, owner, table_no, status, file_id, recipe, progress, created_at, started_at,"
               " finished_at, log_tail, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (f"job-old{i}", "x", "01-old", 1, "succeeded", "f", "{}", "{}", "2026-12-01T18:00:00Z",
                "2026-12-01T18:00:00Z", "2026-12-01T18:01:00Z", "[]", 0))
    assert api.svc.jobs.typical_run_s() == 60.0


# ----- the room view ---------------------------------------------------------------------------------


def test_room_view_is_rendered_at_most_every_two_seconds(api: ApiHarness) -> None:
    h = api.user("07-maria")
    page = api.c.get("/leaderboard").text
    entry = {"model": "claude", "recipe": "all-hindsight-varied-300",
             "metrics": {"dollars_per_call": 3.5, "calls": 50, "carried_out": 40}}
    assert api.c.post("/v1/leaderboard", headers=h, json=entry).status_code == 200
    assert api.c.get("/leaderboard").text == page  # the same render, however many viewers
    rendered_at, html = api.svc.room_cache["design"]
    api.svc.room_cache["design"] = (rendered_at - 10, html)
    assert "1 submissions" in api.c.get("/leaderboard").text  # older than two seconds: rendered again


def test_design_space_post_shows_at_once(api: ApiHarness) -> None:
    api.c.get("/leaderboard")
    body = {"designs": [{"design": "all-logged-fixed", "label": "copy every call"}], "references": []}
    assert api.c.post("/admin/room/design-space", headers=ADMIN, json=body).status_code == 200
    assert not api.svc.room_cache


# ----- logs and the admin page --------------------------------------------------------------------------


def test_routine_requests_are_summarised_not_logged_one_by_one(caplog: Any) -> None:
    assert request_kind("POST", "/v1/chat/completions") == "chat"
    assert request_kind("GET", "/v1/training/jobs/job-abc") == "job_poll"
    assert request_kind("POST", "/worker/jobs/job-abc/progress") == "progress"
    assert request_kind("POST", "/worker/heartbeat") == "heartbeat"
    assert request_kind("POST", "/v1/training/jobs") is None  # starting a run is logged every time
    stats = RequestStats(window_s=0.0, keep=3)
    for ms in (10.0, 20.0, 30.0, 40.0, 50.0):
        stats.add("chat", 200, ms)
    stats.add("chat", 503, 5.0)
    with caplog.at_level(logging.INFO, logger="workshop_api"):
        stats.flush_if_due()
    line = json.loads(caplog.records[-1].getMessage())
    assert line["event"] == "requests" and line["chat"]["n"] == 6 and line["chat"]["errors"] == 1
    assert not stats.count


def test_chat_is_logged_at_debug_and_failures_at_info(api: ApiHarness, caplog: Any) -> None:
    h = api.user("07-maria")
    with caplog.at_level(logging.DEBUG, logger="workshop_api"):
        api.c.post("/v1/chat/completions", headers=h, json={"model": "base", "messages": [
            {"role": "user", "content": "hi"}]})  # no worker: 503
        api.c.get("/v1/status", headers=h)
    by_path = {json.loads(r.getMessage())["path"]: r.levelno for r in caplog.records
               if r.getMessage().startswith('{"event": "request"')}
    assert by_path["/v1/chat/completions"] == logging.INFO  # it failed
    assert by_path["/v1/status"] == logging.DEBUG


def test_database_checkpoints_only_when_asked(tmp_path: Path) -> None:
    """The API's own writes never copy the WAL back (that waits for the disk); housekeeping does it in a thread."""
    db = Database(tmp_path / "w.db")
    assert db.scalar("PRAGMA wal_autocheckpoint") == 0
    for i in range(3000):  # about 3 MB: past SQLite's default automatic checkpoint (1,000 pages)
        db.run("INSERT INTO room_data(key, value, updated_at) VALUES (?, ?, ?)", (f"k{i}", "x" * 1000, "t"))
    before = (tmp_path / "w.db").stat().st_size
    assert (tmp_path / "w.db-wal").stat().st_size > 2_000_000 and before < 1_000_000
    db.checkpoint()
    assert (tmp_path / "w.db").stat().st_size > 2_000_000
    assert db.scalar("SELECT COUNT(*) FROM room_data") == 3000


def test_summary_keeps_the_exact_slowest_request() -> None:
    stats = RequestStats(window_s=1e9, keep=3)
    for ms in range(1, 1001):
        stats.add("chat", 200, float(ms))
    assert stats.max_ms["chat"] == 1000.0


def test_organiser_accounts_do_not_use_up_places(api: ApiHarness) -> None:
    api.svc.settings.max_users = 2
    for name in ("00-t01", "00-t02", "00-v01"):  # service accounts (pre-trained runs, design runs)
        assert api.c.post("/admin/users", json={"username": name}, headers=ADMIN).status_code == 200
    for name in ("01-ana", "01-bob"):
        assert api.c.post("/admin/users", json={"username": name}, headers=ADMIN).status_code == 200
    full = api.c.post("/admin/users", json={"username": "01-cy"}, headers=ADMIN)
    assert full.status_code == 403 and full.json()["error"]["code"] == "event_full"


def test_preload_needs_the_archive_on_disk(api: ApiHarness) -> None:
    from api_test_helpers import adapter_tar

    api.svc.settings.preload_adapters = ("shared/live",)
    api.c.post("/admin/adapters", headers=ADMIN, data={"name": "live"},
               files={"adapter": ("a.tar.gz", adapter_tar(), "application/gzip")})
    api.svc._preload = (-1e9, [])
    assert api.svc.preload_ready() == ["shared/live"]
    Path(api.svc.db.scalar("SELECT path FROM adapters WHERE id = 'shared/live'")).unlink()
    api.svc._preload = (-1e9, [])
    assert api.svc.preload_ready() == []


def test_admin_state_shows_event_loop_lag_and_database_times(api: ApiHarness) -> None:
    state = api.c.get("/admin/state", headers=ADMIN).json()
    assert set(state["db"]) >= {"statements", "mean_ms", "max_ms", "over_10ms", "over_100ms"}
    assert state["db"]["statements"] > 0
    assert set(state["loop"]) == {"lag_ms_p50", "lag_ms_p95", "lag_ms_max_recent", "lag_ms_max"}
    assert "Database max" in api.c.get("/admin", headers=ADMIN).text  # and on the organisers' page


def test_file_transfers_get_enough_threads(api: ApiHarness) -> None:
    """Uploads and downloads share anyio's thread pool: a small file must not wait behind a hundred archives."""
    import anyio.to_thread

    from workshop_api.app import FILE_THREADS

    async def tokens() -> float:
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert api.c.portal.call(tokens) == FILE_THREADS >= 64


def test_admin_page_positions_match_each_jobs_own(api: ApiHarness) -> None:
    """The admin page counts every active job's place in one pass; it must agree with the job's own view."""
    people = [api.user(f"{1 + i // 4:02d}-q{i}") for i in range(9)]
    api.register("w1")
    first = api.train(people[0], "a").json()
    api.claim("w1")
    api.complete(first["id"])
    jobs = [api.train(h, "b").json() for h in people]  # person 0 goes again: behind the first runs
    listed = {j["id"]: j["position"] for j in api.c.get("/admin/state", headers=ADMIN).json()["jobs"]["active"]}
    own = {j["id"]: api.c.get(f"/v1/training/jobs/{j['id']}", headers=h).json()["position"] for j, h in zip(jobs, people)}
    assert listed == own and sorted(own.values()) == list(range(1, 10)) and own[jobs[0]["id"]] == 9


def test_archives_go_out_a_few_at_a_time_and_whole(api: ApiHarness) -> None:
    from api_test_helpers import WORKER, adapter_tar

    from workshop_api.services import ARCHIVE_SENDS

    archive = adapter_tar({"adapter_model.safetensors": b"x" * 3_000_000})  # a few 1 MB chunks
    assert api.c.post("/admin/adapters", headers=ADMIN, data={"name": "live"},
                      files={"adapter": ("a.tar.gz", archive, "application/gzip")}).status_code == 200
    got = api.c.get("/worker/adapters/shared/live", headers=WORKER)
    assert got.status_code == 200 and got.content == archive
    assert api.svc.archive_slots._value == ARCHIVE_SENDS  # the slot was given back
