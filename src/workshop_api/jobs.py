"""Training jobs: the queue, claims, progress, completion, cancel, timeouts and requeues.

Rules (SPEC.md, "Scheduling"):
- At most one queued-or-running job per user.
- Fair order: everyone's first run before anyone's second, then FIFO. A run is ordered by how many of
  its owner's runs had already trained on a GPU when it was queued (`prior_runs`), then by arrival
  (`queue_seq`). With few GPUs and a full room, someone going again waits behind people who have not
  trained yet, instead of taking a GPU from them.
- A worker runs up to its max_jobs runs at once (MAX_CONCURRENT_JOBS, default 1), one per claim.
- A running job whose worker disappears goes back to the front of the queue, once.
- A running job older than JOB_TIMEOUT_S is failed and its worker told to cancel it.
- While queued, a job carries `eta_s`: about how many seconds until it starts (see `estimated_starts`).

Training cache (CACHE_TRAINING=1, the default). Every run has a key: sha256 of the base model, the
normalized recipe and the training file's content hash. A run that continues from an adapter
(``init_adapter`` in the recipe) has that adapter's identity in its key (its training key, or its
archive's checksum) in place of its id, so the same start, data and settings hit the cache and two
different starts never collide. Many people submit byte-identical data with identical settings, so:
- If an adapter with the same key already exists (anyone's), the new run succeeds at once
  (`cached`), and the person gets an adapter of their own name that points at the same archive.
- If an identical run is queued or running, the new run waits for it (internal status
  `following`; it shows that run's status, position and progress). When that run succeeds the
  follower gets its own adapter name; when it fails the follower fails with the same error.
- Cancelling a follower never touches the run it follows. If the owner of the followed run
  cancels it, the oldest follower takes its place in the queue and trains for real.
- Workers never see followers: they only claim `queued` jobs.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import statistics
import time
from datetime import UTC, datetime
from typing import Any

from .adapters import adapter_identity, archive_digest, lora_shape, starting_adapter
from .config import Settings
from .db import Database, dumps
from .errors import APIError
from .identity import User, validate_adapter_name
from .recipes import INIT_ADAPTER, normalize_recipe
from .timeutil import new_id, now_iso
from .workers import Worker, WorkerRegistry

ACTIVE = ("queued", "running", "following")
LOG_TAIL_LINES = 50
EMPTY_PROGRESS = {"step": 0, "total_steps": None, "loss": None, "epoch": None}
SHARED_NOTE = "trained once for everyone who chose the same data and settings"
FRONT = -1  # prior_runs of a run put back at the front of the queue (its GPU stopped responding)
QUEUE_ORDER = "prior_runs, queue_seq"  # the order runs are claimed in
ETA_CACHE_S = 1.0  # wait estimates are recomputed at most once a second (everyone polls their job)


def training_key(base_model: str, recipe: dict[str, Any], data_sha256: str) -> str:
    """The cache key of a training run: sha256 over the base model, normalized recipe and data hash."""
    payload = dumps({"base_model": base_model, "recipe": recipe, "data_sha256": data_sha256})
    return hashlib.sha256(payload.encode()).hexdigest()


def _parent(recipe_json: str) -> str | None:
    """The adapter a run's recipe continues from (its new adapter's lineage), or None."""
    try:
        recipe = json.loads(recipe_json or "{}")
    except ValueError:
        return None
    return recipe.get(INIT_ADAPTER) if isinstance(recipe, dict) else None


def _parse_iso(iso: str) -> datetime:
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _seconds_since(iso: str | None) -> float:
    if not iso:
        return 0.0
    return (datetime.now(UTC) - _parse_iso(iso)).total_seconds()


def _seconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return (_parse_iso(end) - _parse_iso(start)).total_seconds()
    except ValueError:
        return None


class JobService:
    """All job state lives in SQLite; this class holds the rules."""

    def __init__(self, db: Database, settings: Settings, workers: WorkerRegistry) -> None:
        self.db = db
        self.settings = settings
        self.workers = workers
        self.started = time.monotonic()
        self._starts: tuple[float, list[float] | None] = (0.0, None)  # (computed at, estimated_starts)
        self._schedule: tuple[list[float], float] = ([], 0.0)  # (slots' free times as a heap, typical run)

    # ----- reading -------------------------------------------------------------------------

    def get_row(self, job_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def position(self, row: dict[str, Any]) -> int | None:
        """1-based place in the queue while queued (the order workers claim in), else None."""
        if row["status"] != "queued":
            return None
        prior = int(row.get("prior_runs") or 0)
        ahead = self.db.scalar(
            "SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND (prior_runs < ? OR (prior_runs = ? AND queue_seq < ?))",
            (prior, prior, row["queue_seq"]),
        )
        return int(ahead or 0) + 1

    def prior_runs(self, owner: str) -> int:
        """How many of this person's runs a GPU has taken (a run put back in the queue counts; cached and shared
        runs, which never reach a GPU, do not)."""
        return int(self.db.scalar(
            "SELECT COUNT(*) FROM jobs WHERE owner = ? AND attempt > 0 AND cached = 0 AND follows IS NULL",
            (owner,)) or 0)

    def position_if_queued_now(self, owner: str) -> int:
        """The place a new run of this person's would take in the queue right now."""
        prior = self.prior_runs(owner)
        ahead = self.db.scalar("SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND prior_runs <= ?", (prior,))
        return int(ahead or 0) + 1

    def typical_run_s(self) -> float:
        """How long a run takes from claim to done: the median of the last 20 real runs once there are
        three, else TRAIN_ESTIMATE_S."""
        rows = self.db.all(
            "SELECT started_at, finished_at FROM jobs WHERE status = 'succeeded' AND cached = 0 AND follows IS NULL"
            " AND started_at IS NOT NULL ORDER BY finished_at DESC LIMIT 20"
        )
        spans = [_seconds_between(r["started_at"], r["finished_at"]) for r in rows]
        spans = [s for s in spans if s is not None and s > 0]
        return statistics.median(spans) if len(spans) >= 3 else self.settings.train_estimate_s

    def estimated_starts(self) -> list[float] | None:
        """Seconds until each queued run starts, in queue order (index 0 = position 1), followed by when
        the next slot frees up after them (a run queued now at the end); None when no GPU is healthy.

        Each training slot of a healthy worker frees up when its run ends (from the run's own speed so
        far), then takes the next run in the queue, which lasts a typical run. Recomputed once a second.
        """
        computed_at, cached = self._starts
        if time.monotonic() - computed_at < ETA_CACHE_S:
            return cached
        healthy = self.workers.healthy()
        slots = sum(max(1, w.max_jobs) for w in healthy)
        starts: list[float] | None = None
        if slots:
            typical = self.typical_run_s()
            ids = {w.id for w in healthy}  # a run on a worker that stopped answering frees no slot here
            free_at = sorted(self._remaining_s(r, typical) for r in self.db.all(
                "SELECT started_at, progress, worker FROM jobs WHERE status = 'running'") if r["worker"] in ids)
            free_at = (free_at + [0.0] * slots)[:slots]
            heapq.heapify(free_at)
            self._schedule = (free_at, typical)
            starts = []
            queued = int(self.db.scalar("SELECT COUNT(*) FROM jobs WHERE status = 'queued'") or 0)
            self._extend(starts, queued + 1)
        self._starts = (time.monotonic(), starts)
        return starts

    def _extend(self, starts: list[float], length: int) -> None:
        """Continue the schedule: each next run takes the earliest free slot and holds it for a typical run."""
        free_at, typical = self._schedule
        while len(starts) < length:
            start = heapq.heappop(free_at)
            starts.append(start)
            heapq.heappush(free_at, start + typical)

    def eta_s(self, position: int | None) -> int | None:
        """About how many seconds until the run at this queue position starts (None: unknown). A position past
        the schedule computed a moment ago (many runs queued within the second) extends it."""
        if position is None:
            return None
        starts = self.estimated_starts()
        if not starts:
            return None
        if position > len(starts):
            self._extend(starts, position)
        return round(starts[position - 1])

    @staticmethod
    def _remaining_s(row: dict[str, Any], typical: float) -> float:
        """How long a running run still needs: from its speed so far once it reports steps, else a
        typical run minus the time it has had (at least a tenth of a typical run)."""
        elapsed = _seconds_since(row["started_at"])
        try:
            progress = json.loads(row["progress"] or "{}")
        except ValueError:
            progress = {}
        step, total = progress.get("step") or 0, progress.get("total_steps") or 0
        if isinstance(step, int | float) and isinstance(total, int | float) and 0 < step <= total:
            return elapsed * (total - step) / step + 0.1 * typical
        return max(typical - elapsed, 0.1 * typical)

    def public(self, row: dict[str, Any], positions: dict[str, int] | None = None) -> dict[str, Any]:
        """The job object of SPEC.md. `positions` (job id -> place in the queue) saves one query per job when
        listing many (the admin page lists every active job every 5 s).

        A run that waits for an identical earlier run shows that run's status, queue position,
        progress and worker, with its own id, name, owner, log and (later) adapter.
        """
        live, status = row, row["status"]
        if status == "following":
            leader = self.get_row(row["follows"]) if row["follows"] else None
            if leader is not None and leader["status"] in ("queued", "running"):
                live, status = leader, leader["status"]
            else:
                status = "queued"  # settled at the next housekeeping pass
        position = positions.get(live["id"]) if positions is not None else self.position(live)
        return {
            "id": row["id"],
            "name": row["name"],
            "owner": row["owner"],
            "table": row["table_no"],
            "status": status,
            "position": position,
            "eta_s": self.eta_s(position),  # while queued: about how long until it starts (None: unknown)
            "file_id": row["file_id"],
            "recipe": json.loads(row["recipe"]),
            "progress": json.loads(live["progress"]),
            "worker": live["worker"],
            "created_at": row["created_at"],
            "started_at": live["started_at"],
            "finished_at": row["finished_at"],
            "adapter": row["adapter"],
            "error": row["error"],
            "log_tail": json.loads(row["log_tail"]),
            "cached": bool(row.get("cached")),
            "shared_run": row.get("follows") is not None,
            "train_key": row.get("train_key"),
        }

    def get_for(self, user: User, job_id: str) -> dict[str, Any]:
        """A job the user may see: their own or a tablemate's."""
        row = self.get_row(job_id)
        if row is None:
            raise APIError(404, "job_not_found", f"There is no training run with id {job_id}.")
        if row["table_no"] != user.table:
            raise APIError(403, "forbidden", "That training run belongs to another table.")
        return row

    def list_for(self, user: User) -> list[dict[str, Any]]:
        rows = self.db.all("SELECT * FROM jobs WHERE owner = ? ORDER BY created_at DESC, rowid DESC", (user.username,))
        return [self.public(r) for r in rows]

    def counts(self) -> dict[str, int]:
        rows = self.db.all("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        out = {s: 0 for s in ("queued", "running", "following", "succeeded", "failed", "cancelled")}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    def active_public(self) -> list[dict[str, Any]]:
        """Every queued and running job, positions counted in one pass over the queue."""
        rows = self.active_rows()
        queued = [r for r in rows if r["status"] == "queued"]  # active_rows lists them in claim order
        positions = {r["id"]: i for i, r in enumerate(queued, start=1)}
        return [self.public(r, positions) for r in rows]

    def active_rows(self) -> list[dict[str, Any]]:
        return self.db.all(
            f"SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY status DESC, {QUEUE_ORDER}, started_at"
        )

    # ----- users ---------------------------------------------------------------------------

    def create(self, user: User, name: str, file_row: dict[str, Any] | None, recipe: dict[str, Any] | None,
               data_sha256: str | None = None) -> dict:
        """Queue a training run, enforcing one active run per user and unique adapter names.

        `data_sha256` is the training file's content hash; with it (and CACHE_TRAINING on) an
        identical earlier run is reused instead of training again (see the module docstring).
        """
        name = validate_adapter_name(name)
        if file_row is None or file_row["owner"] != user.username:
            raise APIError(404, "file_not_found", "That file id was not found among your uploads.")
        if file_row["problem"]:
            raise APIError(400, "invalid_training_data", file_row["problem"])
        full_recipe = normalize_recipe(recipe)
        key_recipe = full_recipe
        first_lines: list[str] = []
        init_sha256 = None
        if INIT_ADAPTER in full_recipe:
            # Continue from an adapter: it must exist and be usable by this person; training keeps its
            # LoRA rank and alpha (whatever the request said), and the cache key names what it is.
            start = starting_adapter(self.db, user, full_recipe[INIT_ADAPTER])
            shape = lora_shape(start)
            if shape is None:
                raise APIError(400, "invalid_recipe", f"'{start['id']}' has no readable LoRA settings, so training "
                                                      "cannot continue from it.")
            full_recipe["lora_rank"], full_recipe["lora_alpha"] = shape
            try:  # its rank and alpha must fit the same caps, or no worker would ever take the run
                normalize_recipe({k: v for k, v in full_recipe.items() if k != INIT_ADAPTER})
            except APIError:
                raise APIError(400, "invalid_recipe", f"'{start['id']}' has LoRA rank {shape[0]} and alpha {shape[1]}; "
                                                      "continued training needs a rank from 4 to 64.") from None
            key_recipe = {**full_recipe, INIT_ADAPTER: adapter_identity(self.db, start)}
            # Pin the start: the worker checks the archive it downloads against this checksum, so a start
            # republished while the run waits fails the run instead of training from other weights.
            init_sha256 = archive_digest(self.db, start)
            first_lines.append(f"continues training {start['id']} (keeping its LoRA rank {shape[0]} and alpha "
                               f"{shape[1]})")

        existing = self.db.one(
            "SELECT * FROM jobs WHERE owner = ? AND status IN ('queued','running','following')"
            " ORDER BY created_at LIMIT 1",
            (user.username,),
        )
        if existing is not None:
            job = self.public(existing)
            if job["status"] == "queued":
                where = f"is still queued (position {job['position'] or '?'})"
            else:
                where = "is still running"
            raise APIError(
                409,
                "job_already_active",
                f"Your previous training run '{existing['name']}' {where}. Wait for it or cancel it with "
                "job.cancel().",
                extra={"job": job},
            )
        adapter_id = f"{user.username}/{name}"
        if self.db.one("SELECT id FROM adapters WHERE id = ?", (adapter_id,)):
            raise APIError(
                409,
                "name_taken",
                f"You already have an adapter called '{name}'. Pick a different name for this run.",
            )

        key = training_key(self.settings.base_model, key_recipe, data_sha256) if data_sha256 else None
        job_id = new_id("job-")
        fields = {
            "id": job_id,
            "name": name,
            "owner": user.username,
            "table_no": user.table,
            "status": "queued",
            "queue_seq": None,
            "file_id": file_row["id"],
            "recipe": dumps(full_recipe),
            "progress": dumps(EMPTY_PROGRESS),
            "created_at": now_iso(),
            "log_tail": dumps(first_lines),
            "updated_at": time.time(),
            "train_key": key,
            "init_sha256": init_sha256,
        }
        source = self._trained_adapter(key) if key and self.settings.cache_training else None
        leader = self._active_leader(key) if key and self.settings.cache_training and source is None else None
        if source is not None:
            # Already trained: done at once, under the person's own adapter name.
            source_job = self.get_row(source["job_id"]) if source["job_id"] else None
            fields.update(status="succeeded", cached=1, started_at=fields["created_at"],
                          finished_at=fields["created_at"], adapter=adapter_id,
                          progress=source_job["progress"] if source_job else fields["progress"],
                          log_tail=dumps([*first_lines,
                                          f"ready at once: this exact training set was already trained ({SHARED_NOTE})",
                                          f"done: {adapter_id}"]))
            self._insert_job(fields)
            self._register_alias(self.get_row(job_id), source)  # type: ignore[arg-type]
        elif leader is not None:
            # The same run is queued or running: wait for it instead of training it twice.
            fields.update(status="following", follows=leader["id"],
                          log_tail=dumps([*first_lines, (f"an identical run is already {leader['status']}; "
                                                         f"this run shares it ({SHARED_NOTE})")]))
            self._insert_job(fields)
        else:
            fields["queue_seq"] = float(self.db.scalar("SELECT COALESCE(MAX(queue_seq), 0) FROM jobs") or 0) + 1
            fields["prior_runs"] = self.prior_runs(user.username)
            self._insert_job(fields)
        return self.public(self.get_row(job_id))  # type: ignore[arg-type]

    def cancel(self, user: User, job_id: str) -> dict[str, Any]:
        """Cancel the user's own run. A running run's worker is told at its next heartbeat.

        Cancelling a run that only waits for an identical run leaves that run alone.
        """
        row = self.get_for(user, job_id)
        if row["owner"] != user.username:
            raise APIError(403, "forbidden", "You can only cancel your own training runs.")
        if row["status"] in ACTIVE:
            self._finish(row, "cancelled", error=None, line="cancelled by owner")
            if row["status"] == "running" and row["worker"]:
                worker = self.workers.get(row["worker"])
                if worker is not None:
                    worker.pending_cancels.add(job_id)
        return self.public(self.get_row(job_id))  # type: ignore[arg-type]

    # ----- training cache ------------------------------------------------------------------

    def _insert_job(self, fields: dict[str, Any]) -> None:
        columns = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        self.db.run(f"INSERT INTO jobs({columns}) VALUES ({marks})", tuple(fields.values()))

    def _trained_adapter(self, key: str) -> dict[str, Any] | None:
        """The oldest adapter trained with this key whose archive is still on disk, or None."""
        for row in self.db.all("SELECT * FROM adapters WHERE train_key = ? ORDER BY created_at, id", (key,)):
            if row["path"] and os.path.isfile(row["path"]):
                return row
        return None

    def _active_leader(self, key: str) -> dict[str, Any] | None:
        """The queued or running job (not itself a follower) training this key, or None."""
        return self.db.one(
            "SELECT * FROM jobs WHERE train_key = ? AND status IN ('queued','running') AND follows IS NULL"
            " ORDER BY created_at, rowid LIMIT 1",
            (key,),
        )

    def _register_alias(self, job: dict[str, Any], source: dict[str, Any]) -> str:
        """Give `job`'s owner an adapter of their own name that shares `source`'s archive (no copy).

        `serve_id` names the adapter vLLM actually loads, so every alias of one archive uses one
        LoRA slot on a GPU.
        """
        adapter_id = f"{job['owner']}/{job['name']}"
        self.db.run(
            """INSERT OR REPLACE INTO adapters(id, owner, table_no, job_id, recipe, metrics, path, created_at,
                                               train_key, serve_id, parent, archive_sha256)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (adapter_id, job["owner"], job["table_no"], job["id"], job["recipe"], source["metrics"], source["path"],
             now_iso(), job["train_key"], source["serve_id"] or source["id"], _parent(job["recipe"]),
             source.get("archive_sha256")),
        )
        return adapter_id

    def _after_leader_finished(self, leader_id: str, queue_seq: float | None = None,
                               prior_runs: int | None = None) -> None:
        """Settle the runs waiting for `leader_id` once it has finished (succeeded, failed or cancelled).

        `queue_seq` and `prior_runs` are the finished run's place in the queue if it was still queued.
        """
        leader = self.get_row(leader_id)
        followers = self.db.all(
            "SELECT * FROM jobs WHERE follows = ? AND status = 'following' ORDER BY created_at, rowid", (leader_id,)
        )
        if leader is None or not followers:
            return
        if leader["status"] == "cancelled":
            self._promote(followers, queue_seq, prior_runs)
            return
        source = self.db.one("SELECT * FROM adapters WHERE id = ?", (leader["adapter"],)) if leader["adapter"] else None
        for row in followers:
            self.db.run("UPDATE jobs SET worker=?, started_at=?, progress=? WHERE id=?",
                        (leader["worker"], leader["started_at"], leader["progress"], row["id"]))
            if leader["status"] == "succeeded" and source is not None:
                adapter_id = self._register_alias(row, source)
                self.db.run("UPDATE jobs SET adapter=? WHERE id=?", (adapter_id, row["id"]))
                self._finish(row, "succeeded", error=None, line=f"done: {adapter_id} ({SHARED_NOTE})")
            else:
                error = leader["error"] or "The identical run this one was sharing did not finish."
                self._finish(row, "failed", error=error, line=f"failed: {error}")

    def _promote(self, followers: list[dict[str, Any]], seq: float | None, prior: int | None = None) -> None:
        """The followed run was cancelled by its owner: the oldest follower takes over and trains for real.

        It keeps the cancelled run's place (`seq`, `prior`) if that was still queued, else goes to the front.
        """
        heir, rest = followers[0], followers[1:]
        if seq is None or prior is None:
            seq, prior = self._front_seq(), FRONT
        self.db.run("UPDATE jobs SET status='queued', queue_seq=?, prior_runs=?, follows=NULL, updated_at=? WHERE id=?",
                    (seq, prior, time.time(), heir["id"]))
        self._append_log(heir["id"], [("the identical run this one was sharing was cancelled by its owner; "
                                      "this run now trains on its own")])
        for row in rest:
            self.db.run("UPDATE jobs SET follows=? WHERE id=?", (heir["id"], row["id"]))

    def settle_followers(self) -> None:
        """Safety net for housekeeping: settle any follower whose run already finished."""
        rows = self.db.all(
            """SELECT DISTINCT l.id FROM jobs f JOIN jobs l ON l.id = f.follows
               WHERE f.status = 'following' AND l.status NOT IN ('queued','running')"""
        )
        for r in rows:
            self._after_leader_finished(r["id"])

    # ----- workers -------------------------------------------------------------------------

    def claim(self, worker: Worker, running: list[str] | None = None) -> dict[str, Any] | None:
        """Give the next queued job this worker can run to it, or None.

        `running` lists the jobs the worker says it is still training; None (a one-job worker that
        claims only when idle) means none. Any other job we think runs there was lost and goes back
        to the queue. A worker holds at most `worker.max_jobs` running jobs; one job per claim.
        """
        keep = set(running or [])
        for lost in self.db.all("SELECT * FROM jobs WHERE status = 'running' AND worker = ?", (worker.id,)):
            if lost["id"] not in keep:
                self.requeue_or_fail(lost, f"worker {worker.id} restarted")
        busy = self.db.scalar("SELECT COUNT(*) FROM jobs WHERE status = 'running' AND worker = ?", (worker.id,))
        if int(busy or 0) >= max(1, worker.max_jobs):
            return None
        # Only jobs this worker can serve, filtered before the LIMIT, so runs it cannot take (a LoRA rank
        # above its limit) never hide runnable ones behind them.
        rows = self.db.all(
            "SELECT * FROM jobs WHERE status = 'queued' AND CAST(json_extract(recipe, '$.lora_rank') AS INTEGER) <= ?"
            f" ORDER BY {QUEUE_ORDER} LIMIT 50",
            (int(worker.max_lora_rank),),
        )
        for row in rows:
            recipe = json.loads(row["recipe"])
            if recipe["lora_rank"] > worker.max_lora_rank:
                continue
            attempt = int(row["attempt"]) + 1
            self.db.run(
                """UPDATE jobs SET status='running', queue_seq=NULL, worker=?, started_at=?, updated_at=?,
                       attempt=? WHERE id=? AND status='queued'""",
                (worker.id, now_iso(), time.time(), attempt, row["id"]),
            )
            self._append_log(row["id"], [f"started on {worker.id} ({worker.gpu_name}), attempt {attempt}"])
            return {
                "id": row["id"],
                "name": row["name"],
                "owner": row["owner"],
                "adapter_id": f"{row['owner']}/{row['name']}",
                "file_id": row["file_id"],
                "recipe": recipe,
                "base_model": self.settings.base_model,
                "timeout_s": int(self.settings.job_timeout_s),
                "attempt": attempt,
                # sha256 of the starting adapter's archive when the run was queued (None: a new adapter).
                "init_adapter_sha256": row.get("init_sha256"),
            }
        return None

    def worker_row(self, job_id: str) -> dict[str, Any]:
        row = self.get_row(job_id)
        if row is None:
            raise APIError(404, "job_not_found", f"Unknown job {job_id}.")
        return row

    def current_attempt(self, job_id: str, worker_id: str, attempt: int) -> dict[str, Any]:
        """The job row if it is running on this worker with this attempt; else a 409 stale_attempt.

        A report from an earlier attempt (the job was requeued, cancelled, timed out or claimed
        again) must never change the job.
        """
        row = self.worker_row(job_id)
        if row["status"] != "running" or row["worker"] != worker_id or int(row["attempt"]) != int(attempt):
            raise APIError(
                409,
                "stale_attempt",
                f"Job {job_id} attempt {attempt} on {worker_id} is no longer current "
                f"(status {row['status']}, worker {row['worker']}, attempt {row['attempt']}). Stop working on it.",
            )
        return row

    def progress(self, job_id: str, worker_id: str, attempt: int, body: dict[str, Any]) -> bool:
        """Record progress of the current attempt. Returns False (no cancel; stale reports get a 409)."""
        self.current_attempt(job_id, worker_id, attempt)
        progress = {
            "step": body.get("step"),
            "total_steps": body.get("total_steps"),
            "loss": body.get("loss"),
            "epoch": body.get("epoch"),
        }
        self.db.run("UPDATE jobs SET progress=?, updated_at=? WHERE id=?", (dumps(progress), time.time(), job_id))
        lines = [str(x) for x in body.get("log_lines") or []]
        if lines:
            self._append_log(job_id, lines)
        return False

    def complete(self, row: dict[str, Any], adapter_path: str, metrics: dict[str, Any]) -> str:
        """Mark the (already checked) current attempt succeeded and register its adapter. Returns the adapter id."""
        job_id = row["id"]
        adapter_id = f"{row['owner']}/{row['name']}"
        self.db.run(
            """INSERT OR REPLACE INTO adapters(id, owner, table_no, job_id, recipe, metrics, path, created_at,
                                               train_key, parent)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (adapter_id, row["owner"], row["table_no"], job_id, row["recipe"], dumps(metrics), adapter_path, now_iso(),
             row.get("train_key"), _parent(row["recipe"])),
        )
        progress = json.loads(row["progress"])
        if progress.get("total_steps"):
            progress["step"] = progress["total_steps"]
        self.db.run("UPDATE jobs SET adapter=?, progress=? WHERE id=?", (adapter_id, dumps(progress), job_id))
        self._finish(row, "succeeded", error=None, line=f"done: {adapter_id}")
        return adapter_id

    def fail(self, job_id: str, worker_id: str, attempt: int, error: str, log_tail: list[str]) -> None:
        """Mark the current attempt failed with the worker's message (stale reports get a 409)."""
        row = self.current_attempt(job_id, worker_id, attempt)
        if log_tail:
            self._append_log(job_id, [str(x) for x in log_tail])
        message = (error or "Training failed.").strip().splitlines()[0][:300] if error else "Training failed."
        self._finish(row, "failed", error=message, line=f"failed: {message}")

    def expected_cancels(self, worker: Worker, reported_job: str | None) -> None:
        """If a worker reports running a job that is no longer its own running job, tell it to stop."""
        if not reported_job:
            return
        row = self.get_row(reported_job)
        if row is None or row["status"] != "running" or row["worker"] != worker.id:
            worker.pending_cancels.add(reported_job)

    # ----- housekeeping --------------------------------------------------------------------

    def requeue_or_fail(self, row: dict[str, Any], reason: str) -> None:
        """Put a running job back at the front of the queue, or fail it if that already happened once."""
        if row["requeues"] >= 1:
            self._finish(
                row,
                "failed",
                error="The GPU running this training run stopped responding twice. Please start it again.",
                line=f"failed: {reason} (second time)",
            )
            return
        self.db.run(
            """UPDATE jobs SET status='queued', queue_seq=?, prior_runs=?, worker=NULL, started_at=NULL,
                   requeues=requeues+1, progress=?, updated_at=? WHERE id=?""",
            (self._front_seq(), FRONT, dumps(EMPTY_PROGRESS), time.time(), row["id"]),
        )
        self._append_log(row["id"], [f"{reason}; back at the front of the queue"])

    def _front_seq(self) -> float:
        """A queue_seq before every queued run's (with prior_runs FRONT, the very front of the queue)."""
        return float(self.db.scalar("SELECT COALESCE(MIN(queue_seq), 1) FROM jobs WHERE status='queued'")) - 1

    def sweep(self) -> None:
        """Requeue jobs whose worker vanished and fail jobs that ran past the time limit."""
        known = set(self.workers.workers)
        grace = self.settings.worker_remove_s
        for row in self.db.all("SELECT * FROM jobs WHERE status = 'running'"):
            if _seconds_since(row["started_at"]) > self.settings.job_timeout_s:
                minutes = self.settings.job_timeout_s / 60
                self._finish(
                    row,
                    "failed",
                    error=f"Training took longer than the {minutes:g}-minute limit and was stopped.",
                    line="failed: time limit",
                )
                worker = self.workers.get(row["worker"] or "")
                if worker is not None:
                    worker.pending_cancels.add(row["id"])
                continue
            if row["worker"] not in known:
                # Unknown worker: removed, or the API restarted and it has not re-registered yet.
                silent = min(time.time() - row["updated_at"], time.monotonic() - self.started)
                if silent > grace:
                    self.requeue_or_fail(row, f"worker {row['worker']} stopped responding")
        self.settle_followers()

    def on_worker_removed(self, worker: Worker) -> None:
        for row in self.db.all("SELECT * FROM jobs WHERE status = 'running' AND worker = ?", (worker.id,)):
            self.requeue_or_fail(row, f"worker {worker.id} stopped responding")

    # ----- helpers -------------------------------------------------------------------------

    def _finish(self, row: dict[str, Any], status: str, *, error: str | None, line: str) -> None:
        self.db.run(
            "UPDATE jobs SET status=?, queue_seq=NULL, finished_at=?, error=?, updated_at=? WHERE id=?",
            (status, now_iso(), error, time.time(), row["id"]),
        )
        self._append_log(row["id"], [line])
        if row["status"] in ("queued", "running"):
            # Runs waiting for this one (training cache) finish with it, or take over if it was cancelled.
            queued = row["status"] == "queued"
            self._after_leader_finished(row["id"], row["queue_seq"] if queued else None,
                                        row.get("prior_runs") if queued else None)

    def _append_log(self, job_id: str, lines: list[str]) -> None:
        row = self.db.one("SELECT log_tail FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            return
        tail = json.loads(row["log_tail"]) + [ln[:500] for ln in lines]
        self.db.run("UPDATE jobs SET log_tail=? WHERE id=?", (dumps(tail[-LOG_TAIL_LINES:]), job_id))
