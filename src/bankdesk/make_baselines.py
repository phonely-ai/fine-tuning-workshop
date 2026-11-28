"""Precompute the baselines the notebooks compare against: ``python -m bankdesk.make_baselines``.

Runs Claude, the base model, approve-everything, the live model (``shared/live``) and every pre-trained
run (``shared/<design>-<size>-s<seed>``, made by ``make_shared_adapters``) on both full test sets
through the workshop SDK, and the obvious fixes (``shared/obvious-<failure>``, round 1 of notebook 02) on
their failure's test calls and the standard set, and writes ``content/data/baselines.json`` with every call's outcome, so
attendees do not rerun them. The live model is also run on every failure type's test
calls (``slice:<failure>``), so notebook 02 compares a fix with it call by call without running it. In
dev mode this runs against the mock stack; at the event the organisers run it once on the real pool
(``--mock`` uses the scripted agents in-process instead).

The file keeps one record per call (outcome, cause, waits, whether a request was carried out, how
the call ended), so a notebook can summarize the baselines on exactly the calls the attendee ran and
pair them call by call. ``--seeds``/``--sizes`` limit the pre-trained runs (to split the work across
machines); ``--merge`` adds the models run here to an existing file instead of replacing it, but only
a file from the same kind of run (real models or scripted models), the same event and the same base
model; any other file is left out and the new file starts fresh. ``--post-room`` then sends the
design-space summary (every design's dollars and requests carried out, mean and seed range) to the
room view (``POST /admin/room/design-space``; needs ADMIN_TOKEN).

Every file says where its numbers come from in ``backend``: ``"real models"`` (Claude on Bedrock and
GPU workers) or scripted models (the dev stack's mock models, or ``--mock``; the sample file in the repo,
which laptop mode and the tests use, is one).
``--verify`` checks a file instead of running anything: every model the event needs has every set,
with at most :func:`allowed_failures` calls that failed to run per set; it exits 1 and names what is
missing otherwise (``./workshop prepare`` publishes only a file that passes).

``--rescore`` re-scores a file in place without running anything: every stored call gets the corrected
scoreboard's fields (eligible, served, unverified changes, wrong change; see ``bankdesk.score``) and each
set's summary gets the new numbers next to the old ones. Calls stored without their account changes
(older files) can be scored only in part; it says how many.

``--warm-claude`` instead runs Claude in each setup notebook 03 runs (long prompt, workflow, code
checks) on both full test sets and writes nothing: the API caches Claude's temperature-0 answers for
the whole room, so attendees then get them at once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from .data import REPO_DATA
from .scenarios import eval_set
from .score import SCOREBOARD_SUMMARY_KEYS, StoredCall, summarize

REFERENCE_MODELS = ("claude", "base", "approve-everything")
LIVE = "shared/live"  # bankdesk.fixes.LIVE (kept here so this module imports nothing heavy)
BASELINES_FILE = "baselines.json"
SETS = ("standard", "rule_change")

# Where a file's numbers come from (its "backend" field). Anything but REAL_BACKEND counts as scripted
# models, so a file without the field is never taken for the real models' results.
REAL_BACKEND = "real models"
STAND_IN_BACKEND = "scripted models (laptop mode and tests)"
STAND_IN_LABEL = "scripted models"
DEV_EVENT = "dev"
# Calls of a set that may fail to run (an API error, no GPU) before the set counts as incomplete:
# 4% of its calls, at least one (2 of 50, 1 of 30).
FAILED_SHARE = 0.04


def is_stand_in(content: dict) -> bool:
    """True unless the file says its numbers come from the real models."""
    return content.get("backend") != REAL_BACKEND


def allowed_failures(calls: int) -> int:
    """How many of a set's calls may fail to run before the set counts as incomplete."""
    return max(1, int(calls * FAILED_SHARE))


def _real_pool(status: dict) -> bool:
    """True when the API answers with Claude on Bedrock and every registered worker has a real GPU."""
    workers = status.get("workers") or []
    gpus = [str(w.get("gpu") or "").strip().lower() for w in workers]
    real_gpus = bool(gpus) and all(g and g not in ("none", "unknown") and not g.startswith(("fake", "mock"))
                                   for g in gpus)
    return (status.get("claude") or {}).get("backend") == "bedrock" and real_gpus


def run_identity(mock: bool = False, status: dict | None = None) -> dict:
    """Where this run's numbers come from: {backend, event, base_model}.

    ``--mock`` and any pool that is not Claude on Bedrock plus real GPUs count as scripted models. The event
    is ``WORKSHOP_EVENT_ID`` (the hub sets it; ``dev`` elsewhere)."""
    event = os.environ.get("WORKSHOP_EVENT_ID", "").strip() or DEV_EVENT
    if mock:
        return {"backend": STAND_IN_BACKEND, "event": event,
                "base_model": os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")}
    if status is None:
        import workshop

        status = workshop.status()
    return {"backend": REAL_BACKEND if _real_pool(status) else STAND_IN_BACKEND, "event": event,
            "base_model": status.get("base_model")}


def merge_refusal(old: dict, new: dict) -> str | None:
    """Why ``old`` must not be merged into ``new`` (None when it may): records are merged only between
    files of the same kind (real models or scripted models), the same event and the same base model."""
    if is_stand_in(old) and not is_stand_in(new):
        return "it holds results from scripted models, and this run uses the real models"
    if is_stand_in(new) and not is_stand_in(old):
        return "it holds the real models' results, and this run uses scripted models"
    if old.get("event") != new.get("event"):
        return f"it is from another event ({old.get('event')!r}, this is {new.get('event')!r})"
    if old.get("base_model") != new.get("base_model"):
        return f"it is from another base model ({old.get('base_model')!r}, this is {new.get('base_model')!r})"
    return None


def verify(content: dict, models: list[str]) -> list[str]:
    """What keeps a baselines file from being published: every model in ``models`` (and the live model,
    which notebook 02 needs) must have every set it is run on, every call attempted, and at most
    :func:`allowed_failures` calls per set that failed to run. Returns plain problems (empty: complete)."""
    problems = []
    have = content.get("models", {})
    for model in dict.fromkeys([LIVE, *models]):
        if model not in have:
            problems.append(f"{model}: no results")
            continue
        for name, (calls, _) in sets_for(model).items():
            got = have[model].get(name)
            if not got:
                problems.append(f"{model} / {name}: no results")
                continue
            stored = got.get("calls") or []
            failed = sum(1 for c in stored if c.get("error"))
            stored_ids = {c.get("scenario_id") for c in stored}
            if len(stored_ids) < len(stored) or not {sc.id for sc in calls} <= stored_ids:
                ran = len({sc.id for sc in calls} & stored_ids)
                problems.append(f"{model} / {name}: {ran} of {len(calls)} calls run")
            elif failed > allowed_failures(len(calls)):
                problems.append(f"{model} / {name}: {failed} of {len(calls)} calls failed to run "
                                f"(at most {allowed_failures(len(calls))} may)")
    return problems


def obvious_models() -> list[str]:
    """The obvious fix of every failure type (round 1 of notebook 02)."""
    from .fixes import CATALOG, obvious_fix

    return [obvious_fix(f) for f in CATALOG]


def event_models(sizes=None, seeds=None, base_model: str | None = None, live: bool = True) -> list[str]:
    """What ``./workshop prepare`` evaluates: the reference models, the live model and the obvious fixes
    (unless ``live`` is False) and every pre-trained run (``shared/<design>-<size>-s<seed>``; sizes
    default to the base model's standard size)."""
    from .recipes import SEEDS, standard_runs

    return [*REFERENCE_MODELS, *([LIVE, *obvious_models()] if live else []),
            *(f"shared/{r}" for r in standard_runs(sizes, seeds or SEEDS, base_model))]


def sets_for(model: str, n: int | None = None) -> dict[str, tuple]:
    """The sets a model is run on: both test sets, plus every failure type's test calls for the live model;
    an obvious fix on its failure's test calls and the standard set."""
    from .fixes import OBVIOUS_PREFIX, live_sets, obvious_sets

    if model == LIVE:
        sets = live_sets()
    elif model.startswith(f"shared/{OBVIOUS_PREFIX}"):
        sets = obvious_sets(model.split("/", 1)[1][len(OBVIOUS_PREFIX):])
    else:
        return {name: eval_set(name, n) for name in SETS}
    return {name: (calls[:n] if n and not name.startswith("slice:") else calls, policy)
            for name, (calls, policy) in sets.items()}


def warm_claude(n: int | None = None, concurrency: int = 8, setups=None) -> dict:
    """Run Claude in every setup notebook 03 runs, on both test sets, so the API caches the answers.

    Notebook 03 runs ``nb.run_setups("claude", N_CALLS)``: the first N_CALLS calls of each set, which
    are among the calls run here when ``n`` is None (the full sets). Returns {(setup, set): summary}.
    """
    from . import sim
    from .nb import LAB_SETUPS

    out = {}
    for setup in setups or LAB_SETUPS:
        for name in SETS:
            calls, policy = eval_set(name, n)
            res = sim.run_eval("claude", calls, policy=policy, setup=setup, concurrency=concurrency,
                               label=f"claude {setup} / {name}")
            out[(setup, name)] = summarize(res)
    return out


def _clean(x: object) -> object:
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 3)  # NaN -> null
    return x


def build(models=None, n: int | None = None, mock: bool = False, concurrency: int = 8,
          identity: dict | None = None) -> dict:
    """Run the baselines and return the file's content (``identity``: :func:`run_identity`)."""
    from . import mock_policy, sim

    chat = mock_policy.chat if mock else None
    out: dict = {
        "generated_by": "python -m bankdesk.make_baselines" + (" --mock" if mock else ""),
        **(identity or run_identity(mock)),
        "models": {},
    }
    for model in models or event_models():
        per_set = {}
        for name, (calls, policy) in sets_for(model, n).items():
            res = sim.run_eval(
                model, calls, policy=policy, chat=chat, concurrency=concurrency, label=f"{model} / {name}"
            )
            summary = {k: _clean(v) for k, v in summarize(res).items()}
            per_set[name] = {"summary": summary, "calls": [StoredCall.from_result(r).to_dict() for r in res]}
        out["models"][model] = per_set
    return out


def rescore(content: dict) -> tuple[dict, dict]:
    """Add the corrected scoreboard's fields to every stored call of a baselines file, without running any
    model, and add the new summary numbers next to each set's existing ones (which are left as they are).

    Each call is matched to its scenario card and policy by set name and scenario id. Returns the new
    content and a report: calls re-scored, calls whose scenario could not be found, and calls whose
    ``served`` or ``unverified_changes`` stay unknown because the file does not store their account
    changes (files written before ``account_changes`` was stored).
    """
    from .score import rescore_stored

    out = json.loads(json.dumps(content))
    report = {"calls": 0, "no_scenario": [], "served_unknown": 0, "unverified_unknown": 0}
    for model, per_set in out.get("models", {}).items():
        sets = sets_for(model)
        for name, d in per_set.items():
            calls, policy = sets.get(name, ([], None))
            cards = {sc.id: sc for sc in calls}
            stored = []
            for c in d.get("calls") or []:
                call = StoredCall(**c)
                card = cards.get(call.scenario_id)
                if card is None:
                    report["no_scenario"].append(f"{model} / {name} / {call.scenario_id}")
                else:
                    call = rescore_stored(call, card, policy)
                    report["calls"] += 1
                    if not call.error:
                        report["served_unknown"] += call.eligible and call.served is None
                        report["unverified_unknown"] += call.unverified_changes is None
                stored.append(call)
            d["calls"] = [c.to_dict() for c in stored]
            new = {k: _clean(v) for k, v in summarize(stored).items()}
            old = {k: v for k, v in (d.get("summary") or {}).items() if k not in SCOREBOARD_SUMMARY_KEYS}
            d["summary"] = {**new, **old}
    return out, report


def _rescore_main(path: Path) -> dict:
    """``--rescore``: re-score the file in place and say what it could not score."""
    if not path.exists():
        raise SystemExit(f"{path} does not exist: nothing to re-score.")
    content, report = rescore(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Re-scored {report['calls']} calls in {path} (no model was run).")
    if report["no_scenario"]:
        print(f"  {len(report['no_scenario'])} calls have no matching scenario card and were left as they were, "
              f"e.g. {report['no_scenario'][0]}.")
    if report["served_unknown"] or report["unverified_unknown"]:
        print(f"  Not known for {report['served_unknown']} eligible calls scored correct: whether they were served. "
              f"Not known for {report['unverified_unknown']} calls that changed an account: how many changes "
              "came before verification. The file does not store these calls' account changes (with "
              "verified_before and second_check); files written by build() now do. Rerun the models to fill "
              "these in.")
    for model, per_set in content.get("models", {}).items():
        parts = []
        for name, d in per_set.items():
            s = d["summary"]
            served = "n/a" if s.get("eligible_served") is None else f"{s['eligible_served']} of {s['eligible']}"
            parts.append(f"{name} served {served}, wrong {s.get('wrong_changes_per_call')}/call")
        print(f"  {model:32s} " + "; ".join(parts))
    return content


def _spread(values: list[float]) -> dict | None:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return None
    return {"mean": round(sum(values) / len(values), 3), "lo": round(min(values), 3), "hi": round(max(values), 3)}


def _set_numbers(per_set: dict, name: str) -> tuple[float | None, int | None, int | None]:
    """(dollars per call, requests carried out, calls) of one stored set."""
    d = per_set.get(name) or {}
    calls = [StoredCall(**c) for c in d.get("calls") or []]
    if not calls:
        return None, None, None
    s = summarize(calls)
    dollars = None if math.isnan(s["dollars_per_call"]) else s["dollars_per_call"]
    return dollars, s["carried_out"], s["completed"]


def design_space(content: dict) -> dict:
    """The room view's design-space table from a baselines file: per design (and for the live model and
    the reference models), dollars per call and requests carried out on both test sets, as the mean and
    range over its training seeds."""
    from .recipes import DESIGN_WORDS, parse_run

    groups: dict[tuple, list[tuple[int | None, dict]]] = {}
    references = []
    for model, per_set in content.get("models", {}).items():
        run = parse_run(model.split("/", 1)[1]) if model.startswith("shared/") else None
        if run is not None:
            design, size, seed = run
            groups.setdefault((design, size), []).append((seed, per_set))
        elif model in (*REFERENCE_MODELS, LIVE):
            references.append((model, per_set))

    def numbers(runs: list[dict]) -> dict:
        out = {}
        for name in SETS:
            nums = [_set_numbers(per_set, name) for per_set in runs]
            nums = [x for x in nums if x[0] is not None]
            out[name] = {"dollars": _spread([x[0] for x in nums]), "carried_out": _spread([x[1] for x in nums]),
                         "calls": max((x[2] for x in nums), default=0)}
        return out

    order = list(DESIGN_WORDS)
    designs = []
    for (design, size), runs in sorted(groups.items(), key=lambda kv: (kv[0][1], order.index(kv[0][0]))):
        seeds = sorted(s for s, _ in runs if s is not None)
        designs.append({"design": design, "words": DESIGN_WORDS.get(design, design), "size": size, "seeds": seeds,
                        **numbers([p for _, p in runs])})
    refs = [{"model": m, **numbers([p])} for m, p in references]
    return {"designs": designs, "references": refs}


def post_room(content: dict, api_url: str, admin_token: str) -> dict:
    """Send the design-space summary to the room view (``POST /admin/room/design-space``)."""
    import httpx

    body = design_space(content)
    resp = httpx.post(f"{api_url.rstrip('/')}/admin/room/design-space", json=body,
                      headers={"Authorization": f"Bearer {admin_token}"}, timeout=60, trust_env=False)
    if resp.status_code >= 400:
        raise SystemExit(f"posting the design space to the room view failed: HTTP {resp.status_code} {resp.text[:200]}")
    return body


def main(argv: list[str] | None = None) -> dict:
    """Write the baselines file and print one line per model."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO_DATA / BASELINES_FILE)
    ap.add_argument("--n", type=int, default=None, help="calls per test set (default: all 50)")
    ap.add_argument("--models", nargs="*", default=None,
                    help="default: claude, base, approve-everything, shared/live, every shared/obvious-<failure> "
                         "and every shared/<design>-<size>-s<seed>")
    ap.add_argument("--sizes", nargs="+", default=None,
                    help="sizes of the pre-trained designs (default: the base model's standard size)")
    ap.add_argument("--seeds", nargs="+", default=None, help="training seeds of the pre-trained designs (default recipes.SEEDS)")
    ap.add_argument("--merge", action="store_true", help="keep the other models already in --out")
    ap.add_argument("--mock", action="store_true", help="use the scripted agents in-process (no API)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--warm-claude", action="store_true",
                    help="only run Claude's notebook-03 setups so the API caches them; write nothing")
    ap.add_argument("--no-live", action="store_true",
                    help="leave the live model and the obvious fixes out of the default models (prepare scores "
                         "them in steps of their own)")
    ap.add_argument("--post-room", action="store_true",
                    help="then send the design-space summary to the room view (needs ADMIN_TOKEN and the API)")
    ap.add_argument("--verify", action="store_true",
                    help="run nothing: check that --out has every evaluation the event needs (exit 1 if not); "
                         "with --post-room, send its design space to the room view only when it does")
    ap.add_argument("--rescore", action="store_true",
                    help="run nothing: add the corrected scoreboard (eligible callers served, unverified and "
                         "wrong changes) to every stored call in --out, in place")
    args = ap.parse_args(argv)
    if args.rescore:
        return _rescore_main(args.out)
    if args.warm_claude:
        for (setup, name), s in warm_claude(args.n, args.concurrency).items():
            dpc = "n/a" if math.isnan(s["dollars_per_call"]) else f"${s['dollars_per_call']:+.2f}"
            print(f"  claude {setup:12s} {name:12s} {dpc} ({s['completed']}/{s['attempted']} calls)")
        return {}
    sizes = [int(x) for v in (args.sizes or []) for x in str(v).split(",") if x] or None
    seeds = [int(x) for v in (args.seeds or []) for x in str(v).split(",") if x] or None
    models = args.models
    status = None
    if not args.mock:
        import workshop

        status = workshop.status()
    if not models:
        base_model = (status or {}).get("base_model")
        models = event_models(sizes, seeds, base_model, live=not args.no_live)
    if args.verify:
        return _verify_main(args, models)
    identity = run_identity(args.mock, status)
    if is_stand_in(identity):
        print("These results come from scripted models (no Claude on Bedrock or no GPU behind the API).")
    old = None
    if args.merge and args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        why = merge_refusal(old, identity)
        if why:
            print(f"Not merging {args.out}: {why}. The new file holds only the models run now.")
            old = None
    content = build(models, args.n, args.mock, args.concurrency, identity)
    if old is not None:
        content["models"] = {**old.get("models", {}), **content["models"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    for model, per_set in content["models"].items():
        parts = []
        for name, d in per_set.items():
            s = d["summary"]
            dpc = "n/a" if s["dollars_per_call"] is None else f"${s['dollars_per_call']:+.2f}"
            fail = f", {s['failed_to_run']} failed to run" if s["failed_to_run"] else ""
            carried = f", {s['carried_out']} carried out" if s.get("carried_out") is not None else ""
            parts.append(f"{name} {dpc} ({s['completed']}/{s['attempted']} calls{carried}{fail})")
        print(f"  {model:32s} " + "; ".join(parts))
    if args.post_room:
        _post_room_main(content)
    return content


def _post_room_main(content: dict) -> None:
    api = os.environ.get("WORKSHOP_API_URL", "http://127.0.0.1:8090")
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token:
        raise SystemExit("--post-room needs ADMIN_TOKEN (on the hub: set -a; . /etc/workshop/hub.env; set +a)")
    body = post_room(content, api, token)
    print(f"Sent the design space ({len(body['designs'])} designs) to the room view.")


def _verify_main(args, models: list[str]) -> dict:
    """``--verify``: exit 1 naming every missing or incomplete evaluation; else post the room view if asked."""
    if not args.out.exists():
        raise SystemExit(f"{args.out} does not exist: nothing to check.")
    content = json.loads(args.out.read_text(encoding="utf-8"))
    problems = verify(content, models)
    if problems:
        print(f"{args.out} is incomplete ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  {p}")
        raise SystemExit(1)
    kind = STAND_IN_LABEL if is_stand_in(content) else "real models"
    print(f"{args.out} is complete: {len(content.get('models', {}))} models ({kind}).")
    if args.post_room:
        _post_room_main(content)
    return content


if __name__ == "__main__":
    main()
