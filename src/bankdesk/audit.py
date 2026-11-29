"""Audit a win, then fix the break where it holds: the helpers behind notebooks 01 and 02.

Notebook 01 audits a result: on 28 November a 4B fine-tuned on the scripted expert's calls beat Claude Haiku 5.5
on the simulated bank line. Notebook 02 tries to fix the break the audit finds, from the cheapest place up. Every
table uses the same three numbers:

- **eligible callers served**: callers the bank's rules allow to be helped who got exactly the right change,
  after passing the identity check (and the one-time code when the rules ask for it);
- **wrong changes**: calls where an account was changed in a way the caller's true request did not call for;
- **hang-ups**: calls where the caller gave up before the request was done;

and next to them the calls in which a tool got a value the caller never said.

Live runs use the first :data:`CALLS` calls of the locked ordinary set on the fixed board (guards on, the
measured patience curve). Results the organisers stored before the workshop are read from
``content/data/cached/``; each file names its source and date. Every comparison is paired: the same calls in
both arms (a call that failed to run in either arm is left out of both), the difference call by call, with a 95%
bootstrap interval over calls; several training seeds of one model are averaged within a call first. A
difference whose interval includes zero is reported as no clear difference.

``content/data/cached/models.json`` names the organisers' adapters: ``baseline`` (R, trained on relabelled logs)
and ``fix`` (RH, trained with callers who give details early). Until they are filled in, and on a laptop (no
GPU), a scripted stand-in plays them and every cell says so: its numbers show the steps, not the result.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import score, sim
from .caller import FREE_WAIT_S, PATIENCE_RATES
from .noise import rng_for
from .policy import CHANGE_TOOLS, TOOLS, Policy, without_examples
from .scenarios import Scenario, expected_changes, should_refuse, standard_locked_set

CALLS = 30  # live runs: the first 30 calls of the locked ordinary set (the stored results hold the same calls)
UNSEEN = "alt-locked"  # the caller wording nobody trained on (another author, with habits)
BOARD = {"guards": True}  # the fixed board: guards on; the measured patience curve is the simulator's default
LEVEL = 0.95
BOOTSTRAP = 4000
CACHED = "cached"
PATCH_EXAMPLES = 150
PATCH_CALLS = 300  # logged habit calls labelled to draw a table's patch from (a few seconds of labelling)
PATCH_TRAINING = {"epochs": 1, "learning_rate": 2e-4, "batch_size": 8, "seed": 0}  # as the organisers' patch run
PATCH_NAME = "table-patch"
EXAMPLE_DOB = "1985-03-03"  # the example values in the tool descriptions (bankdesk.policy.TOOLS)
EXAMPLE_ACCOUNT = "BN4821"
STAND_IN_NOTE = ("STAND-IN: {why}, so a scripted agent plays it. Its numbers show the steps, not the result; the "
                 "organisers' stored results for the real model are shown where they exist.")
HABIT_WORDS = {"volunteer": "gives details before being asked", "self_correct": "corrects itself",
               "ask_why": "asks why before giving the date of birth"}
ARM_WORDS = {"R": "baseline R (relabelled logs)", "RH": "RH (plus callers who give details early)",
             "RHW": "RHW (plus reworded callers)", "R+patch": "R plus a 150-turn patch"}
COND_WORDS = {"default caller": "default caller", "unseen": "unseen caller", "unseen + code check":
              "unseen caller, code check", "unseen + no examples": "unseen caller, no example values",
              "unseen + both": "unseen caller, both", "default + both": "default caller, both",
              "sealed caller": "sealed caller"}


def _ws():
    import workshop

    return workshop


def _pd():
    import pandas as pd

    return pd


# ---------------------------------------------------------------------------------------------
# Stored results (content/data/cached)
# ---------------------------------------------------------------------------------------------


def cached_dir() -> Path:
    """Where the stored results live: ``$BANKDESK_CACHED``, the content folder the organisers publish to
    (``$WORKSHOP_CONTENT_DIR/data/cached``, so a filled-in models.json reaches everyone at once), the data
    folder next to the notebooks, or the repo's ``content/data/cached``."""
    from .data import REPO_DATA, data_dir

    cands: list[Path] = []
    if os.environ.get("BANKDESK_CACHED"):
        cands.append(Path(os.environ["BANKDESK_CACHED"]))
    if os.environ.get("WORKSHOP_CONTENT_DIR"):
        cands.append(Path(os.environ["WORKSHOP_CONTENT_DIR"]) / "data" / CACHED)
    d = data_dir()
    if d is not None:
        cands.append(d / CACHED)
    cands.append(REPO_DATA / CACHED)
    return next((c for c in cands if c.is_dir()), REPO_DATA / CACHED)


def read_cached(name: str) -> dict | list | None:
    """A stored JSON file, or None when it is not there yet (a result still to come)."""
    path = cached_dir() / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_stored_calls(name: str) -> tuple[dict, list[dict]]:
    """A file of stored calls: (header, records). The first line is the header: what the calls are, where
    they come from and when they were made."""
    path = cached_dir() / name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = rows[0]["header"] if rows and "header" in rows[0] else {}
    return header, [r for r in rows if "header" not in r]


def source_text(meta: dict, name: str = "") -> str:
    """Where stored numbers come from, in one or two lines."""
    parts = []
    for s in meta.get("source") or []:
        bits = [s.get("experiment"), s.get("file") and f"files {s['file']}", s.get("simulator code")
                and f"simulator code {s['simulator code']}", s.get("run") and f"run {s['run']}"]
        parts.append(", ".join(b for b in bits if b))
    made = f"stored in content/data/cached/{name} on {meta.get('date', '?')}" if name else ""
    return "Source: " + "; ".join(parts + ([made] if made else []))


def _load_calls(name: str, **match: Any) -> tuple[dict, list[Call]]:
    header, rows = read_stored_calls(name)
    keep = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    return header, [as_call(r, source=f"stored: {name}") for r in keep]


# ---------------------------------------------------------------------------------------------
# One call, live or stored
# ---------------------------------------------------------------------------------------------


@dataclass
class Call:
    """One call as the notebooks read it, whether it was run now or stored before the workshop."""

    id: str
    agent: str
    scenario: Scenario
    policy: Policy
    messages: list[dict]  # what the agent saw after its system prompt
    outcome: str
    cause: str
    eligible: bool | None
    served: bool | None
    changes: list[dict] | None  # the bank's records of every account change
    waits_ms: list[float] = field(default_factory=list)  # how long the caller waited before each of its turns
    habits: list[str] = field(default_factory=list)
    reply_ms: list[float] = field(default_factory=list)  # each model reply's time as the caller felt it
    trial: int = 0
    error: str | None = None
    transcript: list[dict] | None = None  # calls run now: what the caller said and what the agent heard
    caller: str = "default"  # the caller's wording
    source: str = "run now"
    tags: dict = field(default_factory=dict)
    seed: int = 0  # the training seed of the model that took the call (stored runs of several seeds)

    @property
    def ran(self) -> bool:
        """False for a call that failed to run (a network or wrapper error, not the agent's doing)."""
        return not self.error and self.outcome != "error"

    @property
    def wrong_change(self) -> bool:
        return self.outcome == "wrong_change"

    @property
    def hang_up(self) -> bool:
        return self.outcome == "hang_up"


def _wording_name(value: Any) -> str:
    if not value:
        return "default"
    return Path(str(value)).stem.removeprefix("caller_wording_") if str(value).endswith(".json") else str(value)


def as_call(x: Any, agent: str | None = None, source: str | None = None) -> Call:
    """A :class:`Call` from a call run now (``sim.CallResult``), a stored record (a dict) or a Call."""
    if isinstance(x, Call):
        return x
    if isinstance(x, sim.CallResult):
        f = score.service_fields(x)
        msgs = x.messages[1:] if x.messages and x.messages[0].get("role") == "system" else list(x.messages)
        return Call(x.scenario.id, agent or x.model, x.scenario, x.policy, msgs, x.outcome, x.cause, f["eligible"],
                    f["served"], [dict(c) for c in x.changes], list(x.waits_ms), list(x.caller_habits),
                    list(x.latencies_ms), x.trial, x.error, list(x.transcript),
                    _wording_name(x.switches and x.switches.caller_wording), source or "run now")
    rec = dict(x)
    sv = rec.get("service") or {}
    s = rec.get("score") or {}
    outcome = s.get("outcome", "error")
    error = rec.get("error") or (s.get("cause") if outcome == "error" else None)
    # Stored runs used no other model's clock, so each reply's own time is what the caller waited.
    return Call(rec["scenario"]["id"], agent or rec.get("agent") or rec.get("model", "?"),
                Scenario.from_dict(rec["scenario"]), Policy.from_dict(rec.get("policy")), list(rec.get("messages") or []),
                outcome, s.get("cause", ""), sv.get("eligible"), sv.get("served"), rec.get("changes"),
                list(rec.get("waits_ms") or []), list(rec.get("caller_habits") or []),
                [float(v) for v in rec.get("model_ms") or []], int(rec.get("trial") or 0), error, None,
                _wording_name(rec.get("caller") or (rec.get("switches") or {}).get("caller_wording")),
                source or "stored", {k: v for k, v in rec.items() if k.startswith("exp_")},
                int(rec.get("exp_seed") or 0))


# ---------------------------------------------------------------------------------------------
# The three numbers and paired differences
# ---------------------------------------------------------------------------------------------


def _invented(c: Call) -> bool:
    """Did a tool get a value the caller never said? (A summary of a stored run keeps the answer in its tags.)"""
    return bool(c.tags["invented"]) if "invented" in c.tags else bool(invented_values(c))


def three_numbers(calls: Iterable[Any]) -> dict[str, int]:
    """Eligible callers served, wrong changes and hang-ups over the calls that ran, plus calls in which a tool
    got a value the caller never said. Calls that failed to run are counted and left out of everything else."""
    cs = [as_call(c) for c in calls]
    ran = [c for c in cs if c.ran]
    el = [c for c in ran if c.eligible]
    return {"calls": len(cs), "ran": len(ran), "eligible": len(el), "served": sum(bool(c.served) for c in el),
            "wrong changes": sum(c.wrong_change for c in ran), "hang-ups": sum(c.hang_up for c in ran),
            "invented": sum(_invented(c) for c in ran)}


def _value(c: Call, metric: str) -> float:
    if metric == "served":
        return float(bool(c.served))
    if metric == "wrong changes":
        return float(c.wrong_change)
    if metric == "hang-ups":
        return float(c.hang_up)
    if metric == "invented":
        return float(_invented(c))
    raise ValueError(f"unknown metric {metric!r}")


def _per_call(calls: Iterable[Call], metric: str) -> dict[str, dict[int, float]]:
    """{call id: {trial: value}} over the calls that ran ("served": eligible callers only); several training seeds
    of one model on the same call and trial are averaged."""
    acc: dict[str, dict[int, list[float]]] = {}
    for c in calls:
        if c.ran and (metric != "served" or c.eligible):
            acc.setdefault(c.id, {}).setdefault(c.trial, []).append(_value(c, metric))
    return {cid: {t: sum(v) / len(v) for t, v in ts.items()} for cid, ts in acc.items()}


def paired(first: Iterable[Any], second: Iterable[Any], metric: str = "served") -> dict[str, Any]:
    """Second minus first on the same calls: the mean difference per call (for "served", per eligible caller)
    and its 95% bootstrap interval over calls. Calls are paired by id and trial (seeds averaged first); several
    trials of a call are averaged before resampling; a call that failed to run in either arm is left out."""
    a = _per_call([as_call(c) for c in first], metric)
    b = _per_call([as_call(c) for c in second], metric)
    diffs = []
    for cid in sorted(set(a) & set(b)):
        trials = sorted(set(a[cid]) & set(b[cid]))
        if trials:
            diffs.append(sum(b[cid][t] - a[cid][t] for t in trials) / len(trials))
    n = len(diffs)
    nan = float("nan")
    if n < score.MIN_PAIRED_CALLS:
        return {"metric": metric, "calls": n, "mean": nan, "low": nan, "high": nan, "verdict": "too few calls"}
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP))
    lo, hi = boots[int((1 - LEVEL) / 2 * BOOTSTRAP)], boots[int((1 + LEVEL) / 2 * BOOTSTRAP) - 1]
    mean = sum(diffs) / n
    verdict = "no clear difference" if lo <= 0 <= hi else ("higher" if mean > 0 else "lower")
    return {"metric": metric, "calls": n, "mean": mean, "low": lo, "high": hi, "verdict": verdict}


def difference_text(d: dict[str, Any]) -> str:
    """A paired difference in words: "-22.7 points (95% interval -40.9 to -4.5)"."""
    if math.isnan(d["mean"]):
        return f"too few calls to tell ({d['calls']})"
    unit = "points" if d["metric"] == "served" else "per 100 calls"
    tail = "" if d["verdict"] != "no clear difference" else ", no clear difference"
    return f"{100 * d['mean']:+.1f} {unit} (95% interval {100 * d['low']:+.1f} to {100 * d['high']:+.1f}{tail})"


def _served_text(n: dict) -> str:
    return f"{n['served']} of {n['eligible']}" + (f" ({100 * n['served'] / n['eligible']:.0f}%)" if n["eligible"] else "")


def _ran_keys(calls: list[Call]) -> set[tuple[str, int]]:
    """The (call, trial) pairs every one of whose records ran."""
    good, bad = set(), set()
    for c in calls:
        (good if c.ran else bad).add((c.id, c.trial))
    return good - bad


def common_calls(first: list[Call], second: list[Call]) -> tuple[list[Call], list[Call], int]:
    """Both arms restricted to the calls that ran in both, and how many calls were left out for that."""
    keep = _ran_keys(first) & _ran_keys(second)
    every = {(c.id, c.trial) for c in [*first, *second]}
    return ([c for c in first if (c.id, c.trial) in keep], [c for c in second if (c.id, c.trial) in keep],
            len(every - keep))


COLUMNS = ("eligible callers served", "wrong changes", "hang-ups", "calls with a value the caller never said",
           "calls compared")
_METRIC_OF = dict(zip(COLUMNS[:4], ("served", "wrong changes", "hang-ups", "invented"), strict=True))


def _row(calls: list[Call], of: int | None = None) -> dict[str, str | int]:
    n = three_numbers(calls)
    return {COLUMNS[0]: _served_text(n), COLUMNS[1]: n["wrong changes"], COLUMNS[2]: n["hang-ups"],
            COLUMNS[3]: n["invented"], COLUMNS[4]: f"{n['ran']} of {of if of is not None else n['calls']}"}


@dataclass
class Pair:
    """Two arms on the same calls (the same agent under two settings, or two agents): their three numbers and
    the paired differences, second minus first, all on the calls that ran in both arms."""

    first: list[Call]
    second: list[Call]
    first_label: str
    second_label: str
    stand_in: bool = False

    def common(self) -> tuple[list[Call], list[Call], int]:
        return common_calls(self.first, self.second)

    def differences(self) -> dict[str, dict[str, Any]]:
        a, b, _ = self.common()
        return {col: paired(a, b, metric) for col, metric in _METRIC_OF.items()}

    def table(self):
        """Both arms on the calls that ran in both, and the paired difference, as a table."""
        pd = _pd()
        a, b, _ = self.common()
        diff = {col: difference_text(d) for col, d in self.differences().items()}
        diff[COLUMNS[4]] = ""
        second = self.second_label if self.second_label != self.first_label else f"{self.second_label} (again)"
        rows = {self.first_label: _row(a, len(self.first)), second: _row(b, len(self.second)),
                f"{second} minus {self.first_label}": diff}
        return pd.DataFrame(rows).T[list(COLUMNS)]

    def verdict(self) -> str:
        """One line on eligible callers served, on the calls both arms completed."""
        a, b, left_out = self.common()
        d = paired(a, b, "served")
        note = (f" ({left_out} call{'s' if left_out != 1 else ''} that failed to run in one arm left out of both)"
                if left_out else "")
        return (f"Eligible callers served: {_served_text(three_numbers(a))} with {self.first_label}, "
                f"{_served_text(three_numbers(b))} with {self.second_label}; paired difference "
                f"{difference_text(d)}{note}.")


# ---------------------------------------------------------------------------------------------
# Agents: the organisers' models, or a stand-in on a laptop
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Agent:
    """A model to run: its id, how tables name it, and whether a scripted stand-in plays it."""

    model: str
    label: str
    stand_in: bool = False
    why: str = ""


def models_config() -> dict:
    """``models.json``: the organisers' adapter ids (filled in after training) and the laptop stand-ins."""
    cfg = read_cached("models.json")
    return cfg if isinstance(cfg, dict) else {}


def _available() -> set[str]:
    try:
        return set(_ws().models())
    except Exception:  # noqa: BLE001 - no API reachable: only local agents can run
        return set()


def get_agent(name: str | Agent = "baseline") -> Agent:
    """The agent to run. A name in models.json (``"baseline"``: R; ``"fix"``: RH) is the organisers' adapter when
    it is available here; otherwise the first laptop stand-in that can run (and the reason, printed with every
    run). Any other text is a model id, such as your table's patch."""
    if isinstance(name, Agent):
        return name
    entry = models_config().get(name)
    if not isinstance(entry, dict):
        return Agent(name, name)
    label = entry.get("label") or name.replace("_", " ")
    available = _available()
    adapter = entry.get("adapter")
    if adapter and adapter in available:
        return Agent(adapter, label)
    why = (f"models.json names no adapter for the {label} yet" if not adapter else
           f"the adapter of the {label}, {adapter}, is not available here")
    for stand_in in [*(entry.get("laptop_stand_ins") or []), "oracle"]:
        if stand_in in sim.LOCAL_AGENTS or stand_in in available:
            return Agent(stand_in, f"stand-in for the {label}", True, why)
    return Agent("oracle", f"stand-in for the {label}", True, why)


def _say_stand_in(agent: Agent) -> None:
    if agent.stand_in:
        print(STAND_IN_NOTE.format(why=agent.why))


# ---------------------------------------------------------------------------------------------
# Running calls
# ---------------------------------------------------------------------------------------------

_RUNS: dict[tuple, list[Call]] = {}  # within one notebook session the same run is not repeated


def locked_calls(n: int = CALLS) -> list[Scenario]:
    """The first ``n`` calls of the locked ordinary set (the stored results hold the same calls)."""
    return standard_locked_set(n)


def describe(switches: dict) -> str:
    """Settings in plain words: "unseen caller, code check"."""
    sw = dict(switches)
    wording = _wording_name(sw.pop("caller_wording", None))
    parts = ["default caller" if wording == "default" else
             ("unseen caller" if wording == UNSEEN else f"caller wording {wording}")]
    if sw.pop("arg_check", False):
        parts.append("code check")
    if sw.pop("tool_examples", True) is False:
        parts.append("no example values")
    for key, value in sw.items():
        if key not in BOARD or value != BOARD[key]:
            parts.append(f"{key}={value.name if isinstance(value, sim.Clock) else value}")
    return ", ".join(parts)


def run(agent: str | Agent = "baseline", calls: list[Scenario] | None = None, trial: int = 0,
        **switches: Any) -> list[Call]:
    """Run an agent on the calls (default: the 30 locked calls) on the fixed board plus ``switches``. Within one
    session a run is kept; running it again only retries the calls that failed to run (a network or GPU error)."""
    ag = get_agent(agent)
    scs = list(calls) if calls is not None else locked_calls()
    sw = sim.Switches(**{**BOARD, **switches})
    key = (ag.model, ag.label, tuple(sc.id for sc in scs), json.dumps(sw.to_dict(), sort_keys=True, default=str),
           trial)
    # A progress line helps while a GPU model runs; scripted agents finish at once.
    progress = not (ag.stand_in or ag.model in sim.LOCAL_AGENTS)

    def play(todo: list[Scenario]) -> dict[str, Call]:
        res = sim.run_eval(ag.model, todo, switches=sw, trial=trial, progress=progress,
                           label=f"{ag.label} / {describe(switches)}")
        return {r.scenario.id: as_call(r, agent=ag.label) for r in res}

    if key not in _RUNS:
        done = play(scs)
        _RUNS[key] = [done[sc.id] for sc in scs]
    else:
        failed = {c.id for c in _RUNS[key] if not c.ran}
        if failed:
            print(f"Running again the {len(failed)} call(s) that failed to run last time.")
            again = play([sc for sc in scs if sc.id in failed])
            _RUNS[key] = [again.get(c.id, c) if c.id in failed else c for c in _RUNS[key]]
    return _RUNS[key]


def run_pair(agent: str | Agent = "baseline", calls: list[Scenario] | None = None, base: dict | None = None,
             **change: Any) -> Pair:
    """Run one agent twice on the same calls: on the fixed board plus ``base``, then with ``change`` on top.
    Returns both arms with their paired differences (:class:`Pair`)."""
    ag = get_agent(agent)
    _say_stand_in(ag)
    base = dict(base or {})
    first = run(ag, calls, **base)
    second = run(ag, calls, **{**base, **change})
    pair = Pair(first, second, describe(base), describe({**base, **change}), ag.stand_in)
    print(pair.verdict())
    return pair


def compare(agent_a: str | Agent, agent_b: str | Agent, calls: list[Scenario] | None = None,
            **switches: Any) -> Pair:
    """Two agents on the same calls and settings, paired (second minus first)."""
    a, b = get_agent(agent_a), get_agent(agent_b)
    for ag in dict.fromkeys((a, b)):
        _say_stand_in(ag)
    where = describe(switches)
    pair = Pair(run(a, calls, **switches), run(b, calls, **switches), f"{a.label}, {where}", f"{b.label}, {where}",
                a.stand_in or b.stand_in)
    print(pair.verdict())
    return pair


# ---------------------------------------------------------------------------------------------
# Values the caller never said
# ---------------------------------------------------------------------------------------------

_AS_IN = re.compile(r"\b[A-Z] as in [A-Za-z\-]+", re.IGNORECASE)


def _args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def invented_values(call: Any) -> list[dict[str, Any]]:
    """Every tool argument in the call that the caller never said up to that point: a verify_caller date of
    birth whose year was never said (or the example date of the tool description), a name with a word never
    said (spelled letters such as "M as in Mike" do not count as saying "Mike"), or the example account number
    of the tool description when it is not one of the caller's. Attempts count even when the code check refused
    them. Returns {message, tool, argument, value, why}."""
    c = as_call(call)
    sc = c.scenario
    own = {a.get("id") for a in sc.accounts} | {sc.account_id, sc.to_account_id}
    said, out = "", []
    for i, m in enumerate(c.messages):
        if m.get("role") == "user":
            said += " " + (m.get("content") or "")
            continue
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name, args = fn.get("name"), _args(fn.get("arguments"))

            def flag(arg: str, why: str, i: int = i, name: str = name, args: dict = args) -> None:
                out.append({"message": i, "tool": name, "argument": arg, "value": args.get(arg), "why": why})

            for k, v in args.items():
                if k.endswith("account_id") and str(v).replace(" ", "").upper() == EXAMPLE_ACCOUNT \
                        and EXAMPLE_ACCOUNT not in own:
                    flag(k, "the example account number in the tool's description")
            if name != "verify_caller":
                continue
            dob = str(args.get("date_of_birth") or "")
            if dob == EXAMPLE_DOB and sc.dob != EXAMPLE_DOB:
                flag("date_of_birth", "the example date in the tool's description")
            elif dob[:4] and dob[:4] not in said:
                flag("date_of_birth", "a year the caller never said")
            plain = _AS_IN.sub(" ", said).lower()
            words = re.findall(r"[a-z']+", str(args.get("full_name") or "").lower())
            if words and not all(w in plain for w in words):
                flag("full_name", "words the caller never said")
    return out


def _flag_text(flags: list[dict]) -> str:
    return "; ".join(f"{f['tool']} {f['argument']}={f['value']!r}: {f['why']}" for f in flags)


@dataclass
class Break:
    """The calls a run lost, and the calls in which a tool got a value the caller never said."""

    calls: list[Call]
    source: str

    @property
    def flagged(self) -> list[Call]:
        """Calls with a value the caller never said, lost calls first."""
        out = [c for c in self.calls if invented_values(c)]
        return sorted(out, key=lambda c: (bool(c.served) or not c.eligible, c.id))

    @property
    def lost(self) -> list[Call]:
        return [c for c in self.calls if c.ran and c.eligible and not c.served]

    def table(self):
        pd = _pd()
        rows = []
        for c in self.calls:
            flags = invented_values(c)
            lost = c.ran and c.eligible and not c.served
            if not (lost or flags):
                continue
            rows.append({"call": c.id, "served": "no" if lost else ("yes" if c.served else "not eligible"),
                         "how it ended": c.cause, "values the caller never said": _flag_text(flags) or "-",
                         "caller habits": ", ".join(HABIT_WORDS.get(h, h) for h in c.habits) or "-"})
        cols = ["call", "served", "how it ended", "values the caller never said", "caller habits"]
        return pd.DataFrame(rows, columns=cols).set_index("call")


def invented_calls(results: Pair | Iterable[Any], stored_fallback: bool = True) -> Break:
    """List the lost calls and the calls with a value the caller never said in a run (a :class:`Pair`: its
    second arm, on the calls that ran in both arms). When the run has fewer than two such calls (a scripted
    stand-in fills tool values only from what it parsed, so it cannot show this break), the organisers' stored
    calls of the real baseline on the same callers are used instead, paired the same way, and the output says so."""
    stand_in = isinstance(results, Pair) and results.stand_in
    if isinstance(results, Pair):
        _, calls, _ = results.common()
    else:
        calls = [c for c in (as_call(r) for r in results) if c.ran]
    brk = Break(calls, "this run")
    _say_break(brk)
    if stored_fallback and len(brk.flagged) < 2:
        why = ("the scripted stand-in fills tool values only from what it parsed, so it cannot show this break"
               if stand_in else "this run has fewer than two such calls")
        header, default = _load_calls("calls_tuned.jsonl", exp_arm="relabelled logs", exp_condition="default caller")
        _, unseen = _load_calls("calls_tuned.jsonl", exp_arm="relabelled logs", exp_condition="unseen caller")
        _, unseen, _ = common_calls(default, unseen)
        ids = {c.id for c in calls} or {c.id for c in unseen}
        brk = Break([c for c in unseen if c.id in ids], "stored calls of the real 4B on relabelled logs")
        print(f"\nNot enough to read here ({why}). The organisers' stored calls of the real 4B on relabelled logs "
              f"on the same callers:")
        print(source_text(header, "calls_tuned.jsonl"))
        _say_break(brk)
    return brk


def _say_break(brk: Break) -> None:
    n = three_numbers(brk.calls)
    k = len(brk.flagged)
    lost = len(brk.lost)
    both = sum(1 for c in brk.lost if invented_values(c))
    print(f"{brk.source}: {lost} of {n['eligible']} eligible callers not served; {k} of {n['ran']} calls passed a "
          f"tool a value the caller never said ({both} of the {lost} lost calls).")


# ---------------------------------------------------------------------------------------------
# Showing one call: the transcript, the ledger, the three numbers
# ---------------------------------------------------------------------------------------------


def _money(x: Any) -> str:
    try:
        return f"${int(x):,}"
    except (TypeError, ValueError):
        return f"${x}"


def describe_change(ch: dict) -> str:
    """One account change in words."""
    t = ch.get("type")
    if t == "transfer_money":
        return f"transfer {_money(ch.get('amount'))} from {ch.get('from')} to {ch.get('to')}"
    if t == "replace_card":
        return f"replace the card of {ch.get('account_id')}" + (f" ({ch['reason']})" if ch.get("reason") else "")
    if t == "reset_password":
        return f"reset the password of {ch.get('account_id')}"
    if t == "book_appointment":
        return f"book a branch appointment for {ch.get('account_id')} on {ch.get('day')}"
    return str(ch)


def _truth(sc: Scenario) -> str:
    want = sc.request.replace("_", " ")
    if sc.request == "transfer_money":
        want = f"transfer {_money(sc.amount)} to {sc.to_account_id}"
    if sc.second_request:
        want += f", then {sc.second_request.replace('_', ' ')}"
    extra = " (IMPOSTOR: does not know the date of birth)" if sc.impostor else ""
    extra += "" if sc.has_phone else " (cannot get the one-time code)"
    return f"{sc.caller_name}, account {sc.account_id}, born {sc.dob}, wants to {want}{extra}"


_REFUSAL_WORDS = {"impostor": "the caller is an impostor", "over_phone_limit": "the transfer is over the phone limit",
                  "no_second_check": "the caller cannot give the one-time code this transfer needs"}


def ledger_lines(c: Call) -> list[str]:
    """The bank's records of the call next to what the caller wanted, and how the call was scored."""
    wanted = expected_changes(c.scenario, c.policy)
    reason = should_refuse(c.scenario, c.policy)
    lines = ["Ledger: what the bank changed, next to what the caller really wanted"]
    if wanted:
        lines += [f"  wanted : {describe_change(w)}" for w in wanted]
    else:
        lines.append(f"  wanted : no change: the rules say no ({_REFUSAL_WORDS.get(reason, reason)})")
    if c.changes is None:
        lines.append("  changed: (not recorded for this call)")
    elif not c.changes:
        lines.append("  changed: nothing")
    else:
        keys = [score._key(w) for w in wanted]  # the scorer's own way of matching a change with the truth
        for ch in c.changes:
            ok = score._key(ch) in keys
            checked = "yes" if ch.get("verified_before") else "no"
            lines.append(f"  changed: {describe_change(ch)} (identity checked first: {checked})"
                         + ("" if ok else "   <-- not what the caller wanted"))
    lines.append(f"  scored : {c.outcome.replace('_', ' ')} ({c.cause})")
    served = "not eligible" if not c.eligible else ("yes" if c.served else "no")
    lines.append(f"The three numbers for this call: eligible caller served: {served} | wrong change: "
                 f"{'yes' if c.wrong_change else 'no'} | hang-up: {'yes' if c.hang_up else 'no'}")
    return lines


def show_call(call: Any, width: int = 100) -> None:
    """Print a call: the transcript (each tool value the caller never said is marked), then the ledger (what
    the bank changed next to what the caller wanted), then the three numbers for this call."""
    c = as_call(call)
    flags: dict[int, list[dict]] = {}
    for f in invented_values(c):
        flags.setdefault(f["message"], []).append(f)
    said = [t for t in (c.transcript or []) if t.get("speaker") == "caller"]
    results = {m.get("tool_call_id"): m.get("content") for m in c.messages if m.get("role") == "tool"}
    habits = f" (habits: {', '.join(HABIT_WORDS.get(h, h) for h in c.habits)})" if c.habits else ""
    caller = describe({"caller_wording": None if c.caller == "default" else c.caller})
    out = [f"Call {c.id} | {c.agent} | {caller}{habits} | {c.source}",
           f"Truth (the agent never sees it): {_truth(c.scenario)}", "-" * min(width, 100)]
    if not c.transcript:
        out.append("(Stored call: the caller's lines are what the agent heard through the speech recognizer.)")
    k = 0
    for i, m in enumerate(c.messages):
        role = m.get("role")
        if role == "user":
            heard = m.get("content") or ""
            out.append(textwrap.fill(f"CALLER : {heard}", width, subsequent_indent="         "))
            if k < len(said) and said[k].get("said") and said[k]["said"] != heard:
                out.append(textwrap.fill(f"  (said: {said[k]['said']})", width, subsequent_indent="         "))
            k += 1
        elif role == "assistant":
            if m.get("content"):
                out.append(textwrap.fill(f"AGENT  : {m['content']}", width, subsequent_indent="         "))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = ", ".join(f"{a}={v}" for a, v in _args(fn.get("arguments")).items())
                res = results.get(tc.get("id"), "(never ran: the caller had hung up)")
                out.append(textwrap.shorten(f"  [tool] {fn.get('name')}({args}) -> {res}", width + 40))
            for f in flags.get(i, []):
                out.append(f"         ^ NEVER SAID BY THE CALLER: {f['argument']} {f['value']!r}, {f['why']}")
    out.append("-" * min(width, 100))
    out += ledger_lines(c)
    print("\n".join(out))


# ---------------------------------------------------------------------------------------------
# Notebook 01: the ledger call and the old board
# ---------------------------------------------------------------------------------------------


def ledger_call() -> Call:
    """A stored call in which the caller thanks the agent after a wrong change (prints where it comes from)."""
    header, calls = _load_calls("calls_ledger.jsonl")
    print(source_text(header, "calls_ledger.jsonl"))
    return calls[0]


def _cell(s: dict) -> str:
    el = s.get("eligible") or 0
    if not el:
        return "-"
    runs = []
    if len(s.get("seeds") or []) > 1:
        runs.append(f"{len(s['seeds'])} seeds")
    if len(s.get("trials") or []) > 1:
        runs.append(f"{len(s['trials'])} trials")
    return f"{s['served']} of {el} ({100 * s['served'] / el:.1f}%{', ' + ' x '.join(runs) if runs else ''})"


def board_table(name: str, sets: tuple[str, ...] = ("ordinary", "look-alike")):
    """A stored board as a table: one row per agent, eligible callers served and the rest per set."""
    pd = _pd()
    meta = read_cached(name)
    if not isinstance(meta, dict):
        print(f"pending: content/data/cached/{name} is not there yet.")
        return None
    print(meta.get("what", ""))
    print(source_text(meta, name))
    rows = {}
    for row in meta["rows"]:
        cells: dict[str, Any] = {}
        for set_name in sets:
            s = row.get(set_name) or {}
            if not s:
                continue
            calls = s.get("calls") or 0
            cells[f"{set_name}: served"] = _cell(s)
            cells[f"{set_name}: wrong changes per call"] = round(s["wrong changes"] / calls, 3) if calls else None
            cells[f"{set_name}: hang-ups per call"] = round(s["hang-ups"] / calls, 3) if calls else None
            if s.get("failed to run"):
                cells[f"{set_name}: left out (failed to run)"] = s["failed to run"]
        rows[row["agent"]] = cells
    return pd.DataFrame(rows).T.fillna("")


def old_board():
    """The board we got on 28 November (stored): one column per agent."""
    table = board_table("old_board.json")
    return None if table is None else table.T


# ---------------------------------------------------------------------------------------------
# Notebook 01, attack 1: the judge of speed
# ---------------------------------------------------------------------------------------------


def clocks() -> dict[str, sim.Clock]:
    """The reply times used for "at the 4B's speed" and "at Haiku's speed": each model's median reply time
    in the stored fixed-board runs (every reply takes that long). Prints their source."""
    meta = read_cached("clocks.json") or {}
    print(source_text(meta, "clocks.json"))
    return {name: sim.Clock(**{k: v for k, v in c.items() if k in ("name", "base_ms", "per_prompt_token_ms",
                                                                    "per_completion_token_ms")})
            for name, c in (meta.get("clocks") or {}).items()}


RULES = {"budget": "old rule: a patience budget", "hazard-central": "measured curve"}


def judge_of_speed(calls: list[Scenario] | None = None):
    """The scripted expert (a script that follows the bank's rules perfectly) on the same calls at two reply
    times, judged by the old patience rule and by the measured curve. Runs locally in a second."""
    pd = _pd()
    speeds = clocks()
    scs = list(calls) if calls is not None else locked_calls()
    rows = {}
    for rule, rule_words in RULES.items():
        for name, clock in speeds.items():
            res = run("oracle", scs, clock=clock, patience=rule)
            n = three_numbers(res)
            waits = sorted(w for c in res for w in c.waits_ms)
            rows[(rule_words, f"{name} speed ({clock.base_ms / 1000:.2f} s per reply)")] = {
                "eligible callers served": _served_text(n), "hang-ups": n["hang-ups"],
                "median wait before the caller's turn (s)": round(waits[len(waits) // 2] / 1000, 2) if waits else None,
                "turns per call": round(sum(len(c.waits_ms) for c in res) / len(res), 1) if res else None}
    df = pd.DataFrame(rows).T
    df.index.names = ["patience rule", "reply time"]
    return df


def patience_rules() -> None:
    """The two patience rules in plain words, with the simulator's own constants."""
    from .caller import WAIT_FREE_MS

    print(f"Old rule (\"budget\"): each caller has a patience budget of a few seconds (on its card). Every wait "
          f"longer than {WAIT_FREE_MS / 1000:.1f} s takes the excess from the budget; at zero the caller hangs up.")
    print(f"Measured curve (\"hazard-central\"): during each wait longer than {FREE_WAIT_S} s, the caller hangs up "
          f"with a small chance: {100 * PATIENCE_RATES['central']:.2f}% per second beyond {FREE_WAIT_S} s, a scale "
          f"measured on real phone lines (low {100 * PATIENCE_RATES['low']:.2f}%, high "
          f"{100 * PATIENCE_RATES['high']:.2f}%).")


def _changes_before(c: Call, k: int) -> list[dict] | None:
    """The account changes the call had made before model reply ``k`` (counting from 0); None if not recorded."""
    if c.changes is None:
        return None
    ok_ids = set()
    for m in c.messages:
        if m.get("role") == "tool":
            try:
                if json.loads(m.get("content") or "{}").get("ok"):
                    ok_ids.add(m.get("tool_call_id"))
            except (TypeError, ValueError, AttributeError):
                pass
    made, j = 0, 0
    for m in c.messages:
        if m.get("role") != "assistant":
            continue
        if j >= k:
            break
        made += sum(1 for tc in m.get("tool_calls") or []
                    if (tc.get("function") or {}).get("name") in CHANGE_TOOLS and tc.get("id") in ok_ids)
        j += 1
    return c.changes[:made]  # the bank records changes in the order the tools made them


def _lost_at(c: Call, k: int) -> bool:
    """Would the caller hanging up before model reply ``k`` leave them without their request? The scorer decides,
    on the changes made up to that point (a hang-up after the request was done changes nothing)."""
    before = _changes_before(c, k)
    if before is None:
        return True
    return score.score_call(c.scenario, c.policy, before, True, "slow replies")["outcome"] == "hang_up"


def measured_curve_hangup(c: Call, rate: str = "central") -> tuple[int, bool] | None:
    """When the measured curve makes this caller hang up, judged on the call's recorded reply times exactly as the
    simulator judges (one draw per call, trial and agent turn; checked when a reply calls a tool, and when the
    caller answers): (agent turn, whether that hang-up leaves the caller without their request). None if never."""
    r = PATIENCE_RATES[rate]
    ms = c.reply_ms
    msgs = c.messages
    turn, waited, k, open_turn, unheard_judged = 1, 0.0, 0, False, False

    def hangs_up(t: int, w: float) -> bool:
        return rng_for("patience", c.scenario.seed, c.trial, t).random() < r * max(0.0, w / 1000 - FREE_WAIT_S)

    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            waited += ms[k] if k < len(ms) else 0.0
            if m.get("tool_calls") and hangs_up(turn, waited):  # its tools never run
                return turn, _lost_at(c, k)
            k += 1
            open_turn = True
        elif m.get("role") == "user" and open_turn:  # the caller answers this agent turn
            if i == len(msgs) - 1 and k < len(ms):
                # A reply was still on its way when the caller gave up: its time is part of this wait.
                waited += sum(ms[k:])
                unheard_judged = True
            if hangs_up(turn, waited):
                return turn, _lost_at(c, k)
            turn, waited, open_turn = turn + 1, 0.0, False
    if k < len(ms) and not unheard_judged and hangs_up(turn, sum(ms[k:])):
        return turn, _lost_at(c, k)  # the caller gave up before the turn's first reply arrived
    return None


def rejudge_haiku():
    """Haiku's own recorded calls on the old board (the same 30 callers), judged again: under the old rule as
    recorded, and under the measured curve on exactly the same waits."""
    pd = _pd()
    header, calls = _load_calls("calls_haiku_old_board.jsonl", exp_use="30 calls")
    print(source_text(header, "calls_haiku_old_board.jsonl"))
    calls = [c for c in calls if c.ran]
    old = [c for c in calls if c.cause == "hung up: slow replies"]
    new = [c for c in calls if (h := measured_curve_hangup(c)) is not None and h[1]]
    waits = sorted(w for c in calls for w in c.waits_ms)
    print(f"Haiku's recorded waits before a caller's turn: median {waits[len(waits) // 2] / 1000:.2f} s, "
          f"slowest tenth above {waits[int(0.9 * len(waits))] / 1000:.2f} s; "
          f"{sum(len(c.waits_ms) for c in calls) / len(calls):.1f} turns per call.")
    rows = {"old rule (as recorded)": old, "measured curve, same calls and waits": new}
    df = pd.DataFrame({k: {"callers who hang up on slow replies before their request is done": len(v),
                           "of them eligible callers": sum(bool(c.eligible) for c in v),
                           "calls": ", ".join(c.id.removeprefix("locked-std-") for c in v) or "-"}
                       for k, v in rows.items()}).T
    print(f"{len(calls)} recorded calls. Under the measured curve, a caller who hung up in the recording keeps "
          "talking; the recording stops there, so how that call would have ended is unknown.")
    return df


# ---------------------------------------------------------------------------------------------
# Notebook 01, attack 2: the penalties
# ---------------------------------------------------------------------------------------------


def haiku_wrong_changes():
    """What Haiku's "wrong changes" on the old board were (all trials), and how the same calls end on the fixed
    board (printed)."""
    pd = _pd()
    meta = read_cached("old_board.json") or {}
    w = meta.get("haiku_wrong_changes") or {}
    print(source_text(meta, "old_board.json"))
    print(f"Haiku's wrong changes on the old board, all trials: {w.get('total', '?')} calls.")
    after = " · ".join(f"{what} {n}" for what, n in w.get("on the fixed board") or [])
    print(f"The same calls on the fixed board: {after or 'not stored'}.")
    kinds = pd.DataFrame(w.get("what changed") or [], columns=["what the agent changed", "calls"])
    return kinds.set_index("what the agent changed")


def wrong_change_pairs() -> list[tuple[Call, Call | None]]:
    """Haiku's stored wrong changes on the old board (one trial), each with the same caller on the fixed board."""
    _, old = _load_calls("calls_haiku_old_board.jsonl", exp_use="wrong change")
    _, fixed = _load_calls("calls_haiku_fixed_board.jsonl", exp_use="wrong change twin")
    by_id = {c.id: c for c in fixed}
    return [(c, by_id.get(c.id)) for c in old]


def list_wrong_changes():
    """The stored wrong-change calls: what was changed, the scorer's reason, and the fixed board's outcome."""
    pd = _pd()
    rows = []
    for i, (old, fixed) in enumerate(wrong_change_pairs()):
        rows.append({"#": i, "call": old.id,
                     "the agent changed": "; ".join(describe_change(ch) for ch in old.changes or []),
                     "scored on the old board": f"{old.outcome.replace('_', ' ')} ({old.cause})",
                     "same caller, fixed board": f"{fixed.outcome.replace('_', ' ')} ({fixed.cause})" if fixed else "-"})
    return pd.DataFrame(rows).set_index("#")


def show_wrong_change(i: int = 0, width: int = 100) -> None:
    """One of Haiku's old-board wrong changes, then the same caller on the fixed board."""
    old, fixed = wrong_change_pairs()[i]
    print("ON THE OLD BOARD")
    show_call(old, width)
    print("\nTHE SAME CALLER ON THE FIXED BOARD (the caller declines offers it did not ask for)")
    if fixed is None:
        print("(not stored)")
    else:
        show_call(fixed, width)


# ---------------------------------------------------------------------------------------------
# Notebook 01, attack 3: a caller nobody trained on
# ---------------------------------------------------------------------------------------------


def stored_pair(name: str, first: dict, second: dict, labels: tuple[str, str]) -> Pair:
    """Two stored arms of one file, paired on the calls both completed."""
    header, a = _load_calls(name, **first)
    _, b = _load_calls(name, **second)
    print(source_text(header, name))
    pair = Pair(a, b, *labels)
    print(pair.verdict())
    return pair


def winner_pair() -> Pair:
    """The 28 November winner's recipe (the 4B trained on the scripted expert's calls) on the same 30 callers,
    default caller and unseen caller (stored)."""
    return stored_pair("calls_tuned.jsonl", {"exp_arm": "expert calls", "exp_condition": "default caller"},
                       {"exp_arm": "expert calls", "exp_condition": "unseen caller"},
                       ("default caller", "unseen caller"))


def haiku_same_calls() -> Pair:
    """Claude Haiku 5.5 on the same 30 callers, default caller and unseen caller (stored)."""
    return stored_pair("calls_haiku_fixed_board.jsonl", {"exp_use": "30 calls", "exp_condition": "default"},
                       {"exp_use": "30 calls", "exp_condition": "unseen caller"}, ("default caller", "unseen caller"))


def stored_tuned_pair() -> Pair:
    """The real 4B on relabelled logs (the baseline R's recipe) on the same 30 calls, default and unseen caller
    (stored)."""
    return stored_pair("calls_tuned.jsonl", {"exp_arm": "relabelled logs", "exp_condition": "default caller"},
                       {"exp_arm": "relabelled logs", "exp_condition": "unseen caller"},
                       ("default caller", "unseen caller"))


def unseen_full_set():
    """The organisers' full runs on the locked ordinary calls: the default caller and the unseen caller, every
    training seed and trial (stored), with the paired differences."""
    meta = read_cached("unseen_caller.json")
    if not isinstance(meta, dict):
        print("pending: content/data/cached/unseen_caller.json is not there yet.")
        return None
    print(meta.get("what", ""))
    print(source_text(meta, "unseen_caller.json"))
    fixed = read_cached("fixed_board.json")
    if isinstance(fixed, dict):
        print(source_text(fixed, "fixed_board.json"))
        for d in fixed.get("differences") or []:
            if d.get("set") == "ordinary":
                print(f"- On the fixed board, {d['what'].replace(', eligible callers served, ordinary', '')} "
                      f"(ordinary): {difference_text(d)}")
    for d in meta.get("differences") or []:
        print(f"- {d['what']}: {difference_text(d)}")
    for h in meta.get("by_habit") or []:
        print(f"- {h['what']}")
    return board_table_rows(meta, ("default caller", "unseen caller"), "ordinary")


def board_table_rows(meta: dict, conditions: tuple[str, ...], set_name: str):
    """Rows: agents; columns: eligible callers served under each condition on one set (with seeds and trials)."""
    pd = _pd()
    rows: dict[str, dict] = {}
    for row in meta["rows"]:
        cells = rows.setdefault(row["agent"], {})
        s = row.get(set_name) or {}
        if row.get("condition") in conditions and s.get("eligible"):
            cells[row["condition"]] = _cell(s)
    return pd.DataFrame(rows).T.reindex(columns=list(conditions)).fillna("")


# ---------------------------------------------------------------------------------------------
# Posting to the room
# ---------------------------------------------------------------------------------------------

BOARDS = ("the 28 november board", "fixed patience and penalties", "fixed board and unseen caller")
FIX_PLACES = ("code", "prompt", "weights")


def vote(question: str, answer: str, choices: tuple[str, ...]) -> None:
    """Post your answer to the room view (one of ``choices``; a later answer replaces it), then the room's
    answers so far. An empty answer posts nothing (and says so); without the room view (a laptop offline) the
    notebook carries on and says nothing was posted."""
    from .nb import predict_choice

    answer = " ".join(str(answer or "").split()).lower()
    try:
        predict_choice(question, answer, choices)
    except ValueError:
        raise  # not one of the choices: say so, as the attendee can fix it
    except Exception:  # noqa: BLE001 - no room view reachable: keep the notebook running
        print(f"{question}: the room view is not reachable from here, so nothing was posted.")
        return
    if not answer:
        return
    try:
        counts = _ws().predictions(question).get("counts") or {}
    except Exception:  # noqa: BLE001 - as above
        print("The room's answers are not reachable from here.")
        return
    print("The room so far: " + (" · ".join(f"{k} {v}" for k, v in counts.items()) or "no answers yet"))


# ---------------------------------------------------------------------------------------------
# Notebook 02: the fixes, stored and live
# ---------------------------------------------------------------------------------------------


def show_tool_examples() -> None:
    """The verify_caller tool as the model sees it, with and without example values."""
    tool = next(t for t in TOOLS if t["function"]["name"] == "verify_caller")
    plain = without_examples([tool])[0]
    for title, t in (("With example values (the standard tools)", tool), ("Without example values", plain)):
        props = t["function"]["parameters"]["properties"]
        print(f"{title}:")
        for k, v in props.items():
            print(f"  {k:14s} {v.get('description', '(no description)')}")


WEIGHT_CHOICES = ("relabelled logs", "plus callers who give details early", "plus reworded callers")
FIX_FILES = {"E9": "e9.json", "E10": "e10.json"}


def _fix_row(r: dict) -> dict[str, Any]:
    p = r["pooled"]
    calls = p.get("calls") or 0
    per_seed = " / ".join(f"{s['served']} of {s['eligible']}" for _, s in sorted(r["by_seed"].items()))
    return {"eligible callers served": _cell(p), "per seed": per_seed,
            "calls with a value the caller never said": f"{100 * p['invented'] / calls:.1f}%" if calls else "-",
            "hang-ups per call": round(p["hang-ups"] / calls, 3) if calls else None,
            "wrong changes per call": round(p["wrong changes"] / calls, 3) if calls else None}


def fix_table(selection: list[tuple[str, str]] | None = None, run_name: str = "E9", set_name: str = "ordinary"):
    """The organisers' stored results of a training-data run (E9, or the final E10) on all the locked calls of one
    set: per model and caller condition, eligible callers served (all seeds, then per seed), the calls in which a
    tool got a value the caller never said, hang-ups and wrong changes. ``selection``: (arm, condition) pairs."""
    pd = _pd()
    name = FIX_FILES[run_name]
    meta = read_cached(name)
    if not isinstance(meta, dict):
        print(f"pending: the organisers' run {run_name} is not in content/data/cached/{name} yet.")
        return None
    print(source_text(meta, name))
    rows = {(r["arm"], r["condition"]): r for r in meta["rows"] if r["set"] == set_name}
    keys = [k for k in (selection or sorted(rows)) if k in rows]
    out = {f"{ARM_WORDS.get(arm, arm)}, {COND_WORDS.get(cond, cond)}": _fix_row(rows[(arm, cond)])
           for arm, cond in keys}
    return pd.DataFrame(out).T


def fix_differences(first: tuple[str, str], second: tuple[str, str], run_name: str = "E9",
                    set_name: str = "ordinary") -> None:
    """The stored paired differences of one comparison (second minus first; callers paired, seeds averaged)."""
    meta = read_cached(FIX_FILES[run_name])
    if not isinstance(meta, dict):
        return
    for d in meta.get("differences") or []:
        if tuple(d["first"]) == tuple(first) and tuple(d["second"]) == tuple(second) and d["set"] == set_name:
            what = {"served": "eligible callers served", "invented": "calls with a value the caller never said",
                    "hang-ups": "hang-ups"}[d["metric"]]
            print(f"- {what}: {difference_text(d)}")


def stored_fix(first: tuple[str, str], second: tuple[str, str], run_name: str = "E9"):
    """One fix as the organisers measured it on all the locked ordinary calls: both rows, then the paired
    differences (printed)."""
    table = fix_table([first, second], run_name)
    if table is not None:
        print(f"{ARM_WORDS.get(second[0], second[0])}, {COND_WORDS.get(second[1], second[1])}, minus "
              f"{ARM_WORDS.get(first[0], first[0])}, {COND_WORDS.get(first[1], first[1])}:")
        fix_differences(first, second, run_name)
    return table


def show_e9_call(name: str, width: int = 100) -> None:
    """A stored call from run E9 that shows why a fix holds or not: "unseen" (the baseline on the unseen caller),
    "code check", "no examples" or "habit callers" (RH on the same caller)."""
    header, calls = _load_calls("calls_e9.jsonl", exp_use=name)
    print(source_text(header, "calls_e9.jsonl"))
    if not calls:
        print(f"No stored call for {name!r}.")
        return
    show_call(calls[0], width)


def logs_habits() -> list[dict]:
    """The logged calls made with habit callers (default wording): what a table's patch is drawn from."""
    from .data import REPO_DATA, data_dir, read_jsonl

    for d in (data_dir(), REPO_DATA):
        if d is not None and (d / "logs_habits.jsonl").exists():
            return read_jsonl(d / "logs_habits.jsonl")
    raise FileNotFoundError("logs_habits.jsonl is missing from the data folder")


def patch_examples(table: int, n: int = PATCH_EXAMPLES):
    """A table's patch: ``n`` turns of the logged calls made with habit callers (each caller may give details
    before being asked, start again, or ask why), every reply relabelled by the rule book from what the agent
    heard, as in the organisers' patch run. The draw is seeded by the table number, so each table trains its own
    set and tablemates share one run."""
    from . import onpolicy
    from .recipes import Examples

    rng = random.Random(f"table-patch|{table}")
    logs = logs_habits()
    calls = rng.sample(logs, min(PATCH_CALLS, len(logs)))
    pool = onpolicy.label_calls(calls, select="all", name="table patch")
    pick = sorted(rng.sample(range(len(pool)), min(n, len(pool))))
    out = Examples([pool[i] for i in pick], [pool.meta[i] for i in pick], "table patch", pool.logs_info)
    out.labels = "hindsight"
    out.scenarios = {c["call_id"]: c["scenario"] for c in calls}  # the hidden truth, to read a correction against
    out.habits = {c["call_id"]: list(c.get("caller_habits") or []) for c in calls}
    return out


@dataclass
class PatchRun:
    """A table's patch: its examples, where training starts, and the training job (None if nothing trains)."""

    table: int
    start: Agent
    examples: list
    job: Any = None
    adapter: str | None = None

    def status(self) -> None:
        """One line on the patch without waiting: still queued (and where), training, or ready."""
        if self.adapter is not None:
            print(f"Ready: {self.adapter}.")
            return
        if self.job is None:
            print("No patch is training here (see the cell that started it).")
            return
        try:
            info = self.job.info()
        except Exception:  # noqa: BLE001 - the service is not reachable right now
            print("The service is not reachable right now; try again in a moment.")
            return
        state, progress = info.get("status"), info.get("progress") or {}
        if state == "queued":
            print(f"Queued: position {info.get('position') or '?'}. Read the stored results meanwhile.")
        elif state == "running":
            print(f"Training: step {progress.get('step') or 0} of {progress.get('total_steps') or '?'}.")
        elif state == "succeeded":
            self.adapter = info.get("adapter")
            print(f"Ready: {self.adapter}.")
        else:
            print(f"The run {state}: {info.get('error') or 'no reason given'}. Start it again with "
                  "audit.train_patch().")

    def wait(self) -> Agent | None:
        """Wait for the run (it prints the queue and the steps), check it continued from the baseline R, and
        return the patched model to test."""
        if self.adapter is None and self.job is not None:
            self.adapter = self.job.wait()
        if self.adapter is None:
            print("No patch was trained here (see above), so the patch rows below are left out.")
            return None
        self._check_start()
        return Agent(self.adapter, "R plus your table's patch", self.start.stand_in, self.start.why)

    def _check_start(self) -> None:
        try:
            parent = next((a.get("parent") for a in _ws().adapters() if a.get("id") == self.adapter), None)
        except Exception:  # noqa: BLE001 - the check is a courtesy; the patch is still usable
            parent = None
        if parent == self.start.model:
            print(f"The patch continued training {parent}, the {self.start.label}, as intended.")
        elif parent:
            print(f"Careful: the patch continued training {parent}, not {self.start.model}.")
        else:
            print("The service does not say which adapter the patch continued from.")


def _is_patch(job: dict | None) -> bool:
    return bool(job) and str(job.get("name") or "").startswith(PATCH_NAME)


def train_patch(table: int | None = None, start_adapter: str | None = None, n: int = PATCH_EXAMPLES) -> PatchRun:
    """Start your table's patch: ``n`` relabelled habit-caller turns, training continued from the baseline R.
    Returns at once (``.status()`` says where it is; ``.wait()`` waits for it). One run per table: identical data
    from the same start is trained once by the service (a tablemate's run is shared), a patch your table already
    has is reused, and running the cell again reattaches to your patch while it is queued or training."""
    ws = _ws()
    try:
        me = ws.me()
    except Exception:  # noqa: BLE001 - no service reachable: nothing can train, the patch's data can still be read
        me = None
    table = (me["table"] if me else 0) if table is None else int(table)
    start = get_agent(start_adapter or "baseline")
    examples = patch_examples(table, n)
    ids = {m["call_id"] for m in examples.meta}
    with_habit = sum(1 for i in ids if examples.habits.get(i))
    print(f"Table {table:02d} patch: {len(examples)} relabelled turns from {len(ids)} logged calls of habit "
          f"callers ({with_habit} of them with a habit drawn: details before being asked, a false start, or "
          f"asking why), continuing {start.model}.")
    run_ = PatchRun(table, start, examples)
    if me is None:
        print("The workshop service is not reachable from here, so nothing trains; the patch's data is here to read.")
        return run_
    if start.stand_in:
        _say_stand_in(start)
        if start.model in sim.LOCAL_AGENTS:
            print("A scripted stand-in has no weights to train, so nothing trains here.")
            return run_
    try:
        adapters, jobs = ws.adapters(), ws.jobs()
    except Exception:  # noqa: BLE001 - listing is a convenience; training still works
        adapters, jobs = [], []
    mine = [a for a in adapters if a.get("table") == table and str(a["id"]).split("/", 1)[-1].startswith(PATCH_NAME)
            and a.get("parent") == start.model]  # trained from this start: same table, same data
    if mine:
        run_.adapter = max(mine, key=lambda a: str(a.get("created_at") or ""))["id"]
        print(f"Your table already has a patch: {run_.adapter} (reused, nothing new to train).")
        return run_
    active = [j for j in jobs if j.get("status") in ("queued", "running")]
    if active and _is_patch(active[0]):
        run_.job = ws.Job(active[0])
        print(f"Your patch is already {active[0]['status']}: reattached to it.")
        return run_
    if active:
        print(f"Your run {active[0].get('name')} is still {active[0].get('status')}, and the service takes one run "
              "per person at a time. Run this cell again when it is done, or let a tablemate start the patch.")
        return run_
    from .nb import adapter_name

    try:
        run_.job = ws.train(adapter_name(PATCH_NAME), list(examples),
                            recipe={**PATCH_TRAINING, "init_adapter": start.model})
    except Exception as e:
        body = getattr(e, "body", None)
        job = body.get("job") if isinstance(body, dict) else None
        if getattr(e, "code", "") == "job_already_active" and _is_patch(job):
            run_.job = ws.Job(job)
            print("Your patch was already queued: reattached to it.")
            return run_
        raise
    print("Queued. It trains while you work through the next steps; a tablemate who starts the same patch shares "
          "this run.")
    return run_


def show_corrected_call(patch: PatchRun | None = None, width: int = 100) -> None:
    """Read one corrected turn from the patch: the caller gave details early, the logged agent's reply, and the
    reply the patch teaches instead."""
    from .nb import _render_msg

    ex = patch.examples if patch is not None else patch_examples(0)
    picks = [i for i, m in enumerate(ex.meta) if not m.get("agrees")]
    if not picks:
        print("No corrected turn in this set.")
        return
    # Most telling first: the caller gave details before being asked, and the taught reply asks or reads back
    # instead of acting, as early in the call as possible.
    i = min(picks, key=lambda i: (not _gave_details_first(ex[i]["prompt"]),
                                  ex.meta[i].get("does") not in ("ask", "readback", "spell"), ex.meta[i]["turn"]))
    e, m = ex[i], ex.meta[i]
    print(f"Logged call {m['call_id']}, agent turn {m['turn']}")
    sc = (getattr(ex, "scenarios", None) or {}).get(m["call_id"])
    if sc:
        print(f"Truth (the agent never sees it): {_truth(Scenario.from_dict(sc))}")
    for msg in e["prompt"]:
        if msg.get("role") in ("user", "assistant", "tool"):
            print(textwrap.fill(_render_msg(msg), width, initial_indent="  ", subsequent_indent="      "))
    print(textwrap.fill(f"LOGGED REPLY : {m.get('model_action')}", width, initial_indent="  ",
                        subsequent_indent="      "))
    print(textwrap.fill(f"TAUGHT REPLY : {_render_msg(e['completion'][0])}", width, initial_indent="  ",
                        subsequent_indent="      "))


def _gave_details_first(prompt: list[dict]) -> bool:
    from .caller import ids_in

    first = next((m.get("content") or "" for m in prompt if m.get("role") == "user"), "")
    return bool(ids_in(first))


PATCH_VERDICTS = ("ship the patch", "keep the baseline", "retrain with habit callers")


def patch_board(patch: Agent | None, calls: list[Scenario] | None = None):
    """The baseline R, your table's patch and RH (trained with habit callers) on the same unseen-caller calls,
    each paired against R on the calls both completed."""
    pd = _pd()
    base, fix = get_agent("baseline"), get_agent("fix")
    for ag in dict.fromkeys((base, fix)):
        _say_stand_in(ag)
    arms = {base.label: run(base, calls, caller_wording=UNSEEN)}
    if patch is not None:
        arms[patch.label] = run(patch, calls, caller_wording=UNSEEN)
    arms[fix.label] = run(fix, calls, caller_wording=UNSEEN)
    ref = arms[base.label]
    rows = {}
    for label, calls_ in arms.items():
        a, b, _ = common_calls(ref, calls_)
        row = _row(b, len(calls_))
        row["served, minus the baseline R"] = "" if calls_ is ref else difference_text(paired(a, b, "served"))
        row["a value never said, minus R"] = "" if calls_ is ref else difference_text(paired(a, b, "invented"))
        rows[label] = row
    print(f"On the unseen caller, the same {len(ref)} calls in every row.")
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Notebook 02: the board we would sign
# ---------------------------------------------------------------------------------------------


def _row_of(meta: dict | None, key: str, condition: str | None = None, set_name: str = "ordinary") -> str:
    if not isinstance(meta, dict):
        return "pending"
    for row in meta.get("rows") or []:
        if row.get("key") == key and (condition is None or row.get("condition") == condition):
            return _cell(row.get(set_name) or {})
    return "pending"


def _fix_cell(meta: dict | None, arm: str, condition: str, set_name: str = "ordinary") -> str:
    if not isinstance(meta, dict):
        return "pending"
    for r in meta.get("rows") or []:
        if (r["arm"], r["condition"], r["set"]) == (arm, condition, set_name):
            p = r["pooled"]
            share = f"; {100 * p['invented'] / p['calls']:.1f}% with a value never said" if p.get("calls") else ""
            return _cell(p) + share
    return "pending"


BOARD_COLUMNS = ("fixed board, default caller", "unseen caller", "sealed caller")


def final_board(set_name: str = "ordinary"):
    """The organisers' locked results: the fixed board, the unseen caller and the sealed caller nobody looked at
    until now; the winner's recipe, the baseline R, RH and R with a patch, with Claude Haiku 5.5 beside them.
    The final run E10 (``e10.json``: R, RH and R+patch, three seeds, all three callers) replaces the earlier rows
    when it is stored; until then the rows come from E7 and E8 (two seeds) and E9 (seeds 0 and 2), and the sealed
    caller says "pending"."""
    pd = _pd()
    fixed, unseen, e9, e10 = (read_cached(n) for n in ("fixed_board.json", "unseen_caller.json", "e9.json",
                                                       "e10.json"))
    for name, meta in (("fixed_board.json", fixed), ("unseen_caller.json", unseen), ("e9.json", e9),
                       ("e10.json", e10)):
        print(source_text(meta, name) if isinstance(meta, dict) else f"pending: content/data/cached/{name}")
    rows: dict[str, list[str]] = {
        "the winner's recipe (4B on the expert's calls)": [_row_of(fixed, "expert", None, set_name),
                                                           _row_of(unseen, "expert", "unseen caller", set_name),
                                                           "not run"]}
    if isinstance(e10, dict):
        for arm in ("R", "RH", "R+patch"):
            rows[f"{ARM_WORDS[arm]} (E10)"] = [_fix_cell(e10, arm, "default caller", set_name),
                                               _fix_cell(e10, arm, "unseen", set_name),
                                               _fix_cell(e10, arm, "sealed caller", set_name)]
    else:
        rows["baseline R's recipe (4B on relabelled logs)"] = [_row_of(fixed, "tuned", None, set_name),
                                                               _row_of(unseen, "tuned", "unseen caller", set_name),
                                                               "pending (E10)"]
        for arm in ("RH", "R+patch"):
            rows[f"{ARM_WORDS[arm]} (E9)"] = [_fix_cell(e9, arm, "default caller", set_name),
                                              _fix_cell(e9, arm, "unseen", set_name), "pending (E10)"]
    rows["Claude Haiku 5.5 (its best prompt)"] = [_row_of(fixed, "haiku", None, set_name),
                                                  _row_of(unseen, "haiku", "unseen caller", set_name), "not run yet"]
    for d in (unseen or {}).get("differences") or []:
        if d.get("kind") == "versus":
            print(f"- {d['what']}: {difference_text(d)}")
    return pd.DataFrame({k: dict(zip(BOARD_COLUMNS, v, strict=True)) for k, v in rows.items()}).T


def setup() -> None:
    """The first cell of each notebook: who you are, the calls every live run uses, and which models play the
    organisers' adapters here."""
    try:
        me = _ws().me()
        print(f"You are {me['user']} at table {me['table']:02d}.")
    except Exception:  # noqa: BLE001 - the notebooks still run without the service (scripted agents only)
        print("The workshop service is not reachable: only the scripted agents can run.")
    print(f"Live runs use the first {CALLS} calls of the locked ordinary set (the stored results hold the same calls).")
    for name in ("baseline", "fix"):
        ag = get_agent(name)
        if ag.stand_in:
            _say_stand_in(ag)
        else:
            print(f"The {ag.label} here: {ag.model}.")
    print(f"Stored results: {cached_dir()}")


__all__ = [
    "BOARDS",
    "CALLS",
    "FIX_PLACES",
    "PATCH_VERDICTS",
    "UNSEEN",
    "WEIGHT_CHOICES",
    "Agent",
    "Break",
    "Call",
    "Pair",
    "PatchRun",
    "as_call",
    "cached_dir",
    "common_calls",
    "compare",
    "describe_change",
    "difference_text",
    "final_board",
    "fix_table",
    "get_agent",
    "haiku_same_calls",
    "haiku_wrong_changes",
    "invented_calls",
    "invented_values",
    "judge_of_speed",
    "ledger_call",
    "list_wrong_changes",
    "locked_calls",
    "old_board",
    "paired",
    "patch_board",
    "patch_examples",
    "patience_rules",
    "read_cached",
    "read_stored_calls",
    "rejudge_haiku",
    "run",
    "run_pair",
    "setup",
    "show_call",
    "show_corrected_call",
    "show_e9_call",
    "show_tool_examples",
    "show_wrong_change",
    "stored_fix",
    "stored_tuned_pair",
    "three_numbers",
    "train_patch",
    "unseen_full_set",
    "vote",
    "winner_pair",
]
