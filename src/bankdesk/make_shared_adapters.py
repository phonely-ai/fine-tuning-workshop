"""Pre-train the whole curation design space and publish each run as ``shared/<design>-<size>-s<seed>``.

Organisers run this once per event, on the hub (or anywhere that reaches the API), after the GPU
workers are up and before `make_baselines` (``./workshop prepare`` runs both):

    ADMIN_TOKEN=... python -m bankdesk.make_shared_adapters [--api URL] [--sizes 300] [--seeds 0 1 2] [--designs ...]
    ADMIN_TOKEN=... python -m bankdesk.make_shared_adapters --live    # only the live model, as shared/live
    ADMIN_TOKEN=... python -m bankdesk.make_shared_adapters --obvious # round 1: the obvious fixes

Eight designs (``<keep>-<labels>-<rules>``) at the base model's standard size
(``recipes.standard_size``, read from the API's ``/v1/status``) and every training seed in
``recipes.SEEDS``: 8 x 1 x 3 = 24 runs by default. ``--seeds`` and ``--designs`` split the work
across machines. Each run's training set comes from :func:`bankdesk.recipes.training_set`, the
function the design notebook calls, and is uploaded with the SDK's own serialization, so an attendee
who gets a standard design and seed uploads the same bytes with the same settings and the API's
training cache answers at once.

``--live`` trains only the bank's live model, the run notebook 02's fixes continue from: copy
everything (``all-logged-fixed``) at the standard size, seed 0, published as ``shared/live`` (the same
run as ``shared/all-logged-fixed-<size>-s0``, so the design space later gets it from the cache).

``--obvious`` trains round 1 of notebook 02: for every failure type, the obvious fix
(:func:`bankdesk.fixes.obvious_fix_data`, the logged calls of the failure corrected with hindsight),
continued from ``shared/live`` with the fix settings, published as ``shared/obvious-<failure>``.

One organiser user per run (the API allows one active run per person), named after the design, size
and training key (``00-dahv300a1b2c3``: all, hindsight, varied, 300 examples; the key covers the
seed), so a rerun with the same content reuses what is already trained, and a rerun after a content
change trains afresh.

"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import httpx

from . import recipes
from .data import load_logs

# Same settings as the design notebook.
TRAINING = recipes.TRAINING
LIVE_NAME = "live"  # published as shared/live (bankdesk.fixes.LIVE)
_CODE = {"all": "a", "successful": "s", "logged": "l", "hindsight": "h", "fixed": "f", "varied": "v"}


def _check(resp: httpx.Response, what: str) -> dict:
    if resp.status_code >= 400:
        raise SystemExit(f"{what} failed: HTTP {resp.status_code} {resp.text[:300]}")
    return resp.json()


def upload_bytes(rows: list[dict]) -> bytes:
    """The bytes the SDK uploads for these rows (``workshop._jsonl_bytes``), so the cache key matches."""
    from workshop import _jsonl_bytes

    return _jsonl_bytes(list(rows))


def expected_key(base_model: str, settings: dict, body: bytes) -> str:
    """The API's training-cache key for this upload (``workshop_api.jobs.training_key``)."""
    from workshop_api.jobs import training_key
    from workshop_api.recipes import normalize_recipe

    return training_key(base_model, normalize_recipe(settings), hashlib.sha256(body).hexdigest())


def organiser_user(design: str, size: int, key: str) -> str:
    """``00-`` + design code + size + 6 characters of the training key (a valid ``NN-name``)."""
    d = recipes.parse_design(design)
    return f"00-d{_CODE[d.keep]}{_CODE[d.labels]}{_CODE[d.rules]}{size}{key[:6]}"


def _obvious_runs(c: httpx.Client, admin: dict, token: str, base_model: str, logs: list[dict]) -> list[Run]:
    """Start the obvious fix of every failure type, continued from the live model.

    One organiser user per run; its name carries a hash of the examples, the settings and the live
    model's training key, so a rerun reuses what is already trained and a change trains afresh."""
    from . import fixes

    adapters = _check(c.get("/v1/adapters", headers={"Authorization": f"Bearer {token}"}), "list adapters")["data"]
    if not any(a["id"] == fixes.LIVE for a in adapters):
        raise SystemExit(f"{fixes.LIVE} does not exist yet: train it first (--live).")
    live = recipes.training_set(recipes.COPY_EVERYTHING, recipes.standard_size(base_model), logs,
                                settings=TRAINING, seed=0)
    start = expected_key(base_model, live.settings, upload_bytes(live.rows)).encode()
    settings = {**fixes.FIX_TRAINING, "init_adapter": fixes.LIVE}
    print(f"Training the obvious fix for {len(fixes.CATALOG)} failure types from {fixes.LIVE}", flush=True)
    runs = []
    for f in fixes.CATALOG.values():
        name = f"{fixes.OBVIOUS_PREFIX}{f.id}"
        body = upload_bytes(fixes.obvious_fix_data(f))
        key = hashlib.sha256(body + json.dumps(settings, sort_keys=True).encode() + start).hexdigest()
        code = "".join(word[0] for word in f.id.split("-"))
        runs.append(_start(c, admin, f"00-ob{code}{key[:6]}", name, body, settings, name))
    return runs


class Run:
    """One training run of the design space, as the organiser user who owns it."""

    def __init__(self, name: str, user: str, headers: dict, job: dict, promote_as: str) -> None:
        self.name, self.user, self.headers, self.job, self.promote_as = name, user, headers, job, promote_as


def _start(c: httpx.Client, admin: dict, user: str, name: str, body: bytes, settings: dict,
           promote_as: str) -> Run:
    token = _check(c.post("/admin/users", headers=admin, json={"username": user}), "create user")["token"]
    headers = {"Authorization": f"Bearer {token}"}
    mine = f"{user}/{name}"
    if any(a["id"] == mine for a in _check(c.get("/v1/adapters", headers=headers), "list adapters")["data"]):
        print(f"{name}: already trained as {mine}", flush=True)
        return Run(name, user, headers, {"status": "succeeded", "adapter": mine}, promote_as)
    file_id = _check(c.post("/v1/files", headers=headers,
                            files={"file": (f"{name}.jsonl", body, "application/jsonl")}), "upload")["id"]
    resp = c.post("/v1/training/jobs", headers=headers, json={"name": name, "file_id": file_id, "recipe": settings})
    if resp.status_code == 409 and (resp.json().get("error") or {}).get("code") == "job_already_active":
        job = resp.json()["job"]  # an earlier prepare left this run going: wait for it
    else:
        job = _check(resp, "start training")
    how = "ready at once (training cache)" if job.get("cached") else f"job {job['id']} {job['status']}"
    print(f"{name}: {how}", flush=True)
    return Run(name, user, headers, job, promote_as)


def _wait(c: httpx.Client, runs: list[Run], timeout_min: float, poll_s: float) -> None:
    deadline = time.monotonic() + timeout_min * 60
    pending = [r for r in runs if r.job["status"] != "succeeded"]
    while pending:
        if time.monotonic() > deadline:
            raise SystemExit(f"timed out; still training: {[r.name for r in pending]}")
        time.sleep(poll_s)
        for r in list(pending):
            r.job = _check(c.get(f"/v1/training/jobs/{r.job['id']}", headers=r.headers), "job status")
            if r.job["status"] == "succeeded":
                pending.remove(r)
                print(f"{r.name}: trained {r.job['adapter']}", flush=True)
            elif r.job["status"] in ("failed", "cancelled"):
                raise SystemExit(f"{r.name}: training {r.job['status']}: {r.job.get('error')}")


def _numbers(values: list[str] | None) -> list[int]:
    """``["150,300"]`` or ``["150", "300"]`` -> ``[150, 300]``."""
    return [int(x) for v in (values or []) for x in str(v).split(",") if x.strip()]


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default=os.environ.get("WORKSHOP_API_URL", "http://127.0.0.1:8090"))
    ap.add_argument("--sizes", nargs="+", default=None,
                    help="training-set sizes (default: the base model's standard size, recipes.STANDARD_SIZES; "
                         "commas also work)")
    ap.add_argument("--seeds", nargs="+", default=None,
                    help=f"training seeds (default {' '.join(map(str, recipes.SEEDS))}; commas also work)")
    ap.add_argument("--designs", nargs="+", default=None, help="designs to train (default: all eight)")
    ap.add_argument("--live", action="store_true",
                    help="only the live model: copy everything at the standard size, seed 0, as shared/live")
    ap.add_argument("--obvious", action="store_true",
                    help="only round 1 of notebook 02: the obvious fix for every failure type, from shared/live, "
                         "as shared/obvious-<failure>")
    ap.add_argument("--timeout-min", type=float, default=90.0)
    ap.add_argument("--poll-s", type=float, default=15.0)
    args = ap.parse_args(argv)
    admin_token = os.environ.get("ADMIN_TOKEN", "")
    if not admin_token:
        raise SystemExit("ADMIN_TOKEN is not set (on the hub: set -a; . /etc/workshop/hub.env; set +a)")

    admin = {"Authorization": f"Bearer {admin_token}"}
    logs = load_logs()
    runs: list[Run] = []
    with httpx.Client(base_url=args.api, timeout=120, transport=transport) as c:
        token = _check(c.post("/admin/users", headers=admin, json={"username": "00-organiser"}), "user")["token"]
        base_model = _check(c.get("/v1/status", headers={"Authorization": f"Bearer {token}"}), "status")["base_model"]
        if args.obvious:
            runs = _obvious_runs(c, admin, token, base_model, logs)
            sizes, seeds, designs = [], [], []
        elif args.live:
            sizes, seeds, designs = [recipes.standard_size(base_model)], [0], [recipes.COPY_EVERYTHING]
            print(f"Training the live model (copy everything, {sizes[0]} examples, seed 0) on {base_model}",
                  flush=True)
        else:
            sizes = _numbers(args.sizes) or list(recipes.sizes_for(base_model))
            seeds = _numbers(args.seeds) or list(recipes.SEEDS)
            designs = [recipes.parse_design(d).name for d in (args.designs or recipes.designs())]
            total = len(designs) * len(sizes) * len(seeds)
            print(f"Training {len(designs)} designs x {len(sizes)} sizes x {len(seeds)} seeds = {total} runs "
                  f"on {base_model}", flush=True)
        for size in sizes:
            for seed in seeds:
                for design in designs:
                    ts = recipes.training_set(design, size, logs, settings=TRAINING, seed=seed)
                    body = upload_bytes(ts.rows)
                    user = organiser_user(design, size, expected_key(base_model, ts.settings, body))
                    runs.append(_start(c, admin, user, ts.name, body, ts.settings,
                                       LIVE_NAME if args.live else ts.name))

        _wait(c, runs, args.timeout_min, args.poll_s)
        for r in runs:
            out = _check(c.post("/admin/adapters/promote", headers=admin,
                                json={"source": r.job["adapter"], "name": r.promote_as}), "promote")
            print(f"{r.name}: published as {out['id']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
